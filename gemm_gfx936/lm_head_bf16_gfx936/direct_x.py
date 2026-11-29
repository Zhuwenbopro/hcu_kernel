"""Qwen3.8 TP2 BF16 LM Head using one physical KN weight and original X."""
from functools import lru_cache
import json
from pathlib import Path

import torch

from . import direct_triton
from .lm_head import K, N, _check_buffer
from .native import _INT, _PTR, _entry, launch_gemv, launch_indexed

MAX_DIRECT_M = 20480
ROC_SEGMENT_ROUTES = tuple(f"roc_segments_{parts}" for parts in range(2, 8))

ROC_FIXED_WIDTHS = {f"roc_fixed_w{width}": width for width in (20480, 57344, 60928, 61312, 61440, 64512, 65536)}
# This solution table belongs to the tested gfx936 DTK release.
# The public rocBLAS index is one greater than the Tensile solution index.
# The first item is a column layout, the next two are main and tail solution indices.
ROC_INDEXED_COLUMNS = {
    'roc_tile_tailwide_w65536_i3227_all': ('roc_fixed_w65536', 3227, 3227),
    "roc_tile_w57344_i3227": ("roc_fixed_w57344", 3227, 0),
    "roc_tile_w57344_i3227_all": ("roc_fixed_w57344", 3227, 3227),
    "roc_tile_w57344_i3050": ("roc_fixed_w57344", 3050, 0),
    "roc_tile_w61440_i3227": ("roc_fixed_w61440", 3227, 0),
    "roc_tile_w20480_i3047": ("roc_fixed_w20480", 3047, 0),
    "roc_tile_n2_i3227": ("roc_segments_2", 3227, 3227),
    "roc_tile_wfull_i3227": (None, 3227, 3227),
    "roc_tile_wfull_i3050": (None, 3050, 3050),
}
ROC_COLUMN_ROUTES = (*ROC_SEGMENT_ROUTES, *ROC_FIXED_WIDTHS)


def roc_indexed_columns(name):
    layout, main, tail = ROC_INDEXED_COLUMNS[name]
    if layout is None:
        return ((0, N, main),)
    bands = roc_column_ranges(layout)
    if layout in ROC_FIXED_WIDTHS and bands[-1][1] - bands[-1][0] < ROC_FIXED_WIDTHS[layout]:
        return (*((start, stop, main) for start, stop in bands[:-1]), (*bands[-1], tail))
    return tuple((start, stop, main) for start, stop in bands)


@lru_cache(maxsize=len(ROC_COLUMN_ROUTES))
def roc_column_ranges(name):
    if name in ROC_FIXED_WIDTHS:
        width = ROC_FIXED_WIDTHS[name]
        return tuple((start, min(start + width, N)) for start in range(0, N, width))

    parts = int(name.rsplit("_", 1)[1])
    tiles = N // 256
    cuts = tuple(256 * (part * tiles // parts) for part in range(parts + 1))
    return tuple(zip(cuts, cuts[1:]))


@lru_cache(maxsize=1)
def _default_policy():
    path = Path(__file__).with_name("direct-x-policy.json")
    if not path.is_file():
        return {}
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (spec["k"], spec["n"]) != (K, N):
        raise ValueError(f"Unexpected shape in {path}")
    routes = {int(m): name for m, name in spec["routes"].items()}
    if set(routes) != set(range(1, MAX_DIRECT_M + 1)):
        raise ValueError(f"Incomplete 1..{MAX_DIRECT_M} policy in {path}")
    return routes


class DirectXLMHead:
    """Compute BF16 logits from unchanged X[M,K] and offline-prepared W[K,N]."""

    def __init__(self, weight_kn, *, policy=None):
        _check_buffer(weight_kn, (K, N), weight_kn.device, "W")
        if not weight_kn.is_cuda:
            raise ValueError("Expected gfx936 GPU W")
        props = torch.cuda.get_device_properties(weight_kn.device)
        if not getattr(props, "gcnArchName", "").startswith("gfx936"):
            raise ValueError("Expected a gfx936 device")
        self.weight = weight_kn
        self.policy = _default_policy() if policy is None else dict(policy)
        self._rolling_devices = set()

    @classmethod
    def from_nk(cls, weight_nk, **kwargs):
        _check_buffer(weight_nk, (N, K), weight_nk.device, "checkpoint W")
        return cls(weight_nk.detach().T.contiguous(), **kwargs)

    def _prepare_rolling(self, device):
        from . import direct_rolling

        if device not in self._rolling_devices:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up the LM-head route on the capture stream before capturing")
            direct_rolling.preload(device)
            self._rolling_devices.add(device)
        return direct_rolling

    @staticmethod
    def _check_rows(m):
        if not 1 <= m <= MAX_DIRECT_M:
            raise ValueError(f"Expected 1 <= M <= {MAX_DIRECT_M}")

    def raw_routes(self, m):
        self._check_rows(m)
        if m > 4096:
            return (self.route(m),)
        routes = ["torch_kn"]
        if m <= 2:
            routes.append("gemv")
        if m == 1:
            routes.append('gemv_mone_0')
        if m <= 4:
            routes.extend(("gemv_single_4", "gemv_single_5", "gemv_scalar_4", "gemv_scalar_5"))
        if m >= 2:
            try:
                from .direct_rolling import routes as rolling_routes
            except ModuleNotFoundError as exc:
                if exc.name != f"{__package__}.direct_rolling":
                    raise
            else:
                routes.extend(rolling_routes(m))
        if 65 <= m <= 96:
            from .direct_small_triton import routes as small_tile_routes

            routes.extend(small_tile_routes(m))
        routes.extend(direct_triton.TILES)
        if m >= 129:
            from .direct_rolling_2d import routes as rolling_2d_routes

            routes.extend(rolling_2d_routes(m))
        if m >= 129:
            routes.extend(ROC_SEGMENT_ROUTES)
        if 257 <= m <= 512:
            routes.extend(ROC_FIXED_WIDTHS)
        if 219 <= m <= 640:
            routes.extend(ROC_INDEXED_COLUMNS)
        return tuple(routes)

    def route(self, m):
        self._check_rows(m)
        return self.policy.get(m, "torch_kn")

    def _buffers(self, x, out):
        if x.ndim != 2:
            raise ValueError(f"Expected X[M,{K}]")
        m = x.size(0)
        self._check_rows(m)
        _check_buffer(x, (m, K), self.weight.device, "X")
        if out is None:
            out = x.new_empty((m, N))
        _check_buffer(out, (m, N), x.device, "out")
        storage = out.untyped_storage().data_ptr()
        if storage in (x.untyped_storage().data_ptr(), self.weight.untyped_storage().data_ptr()):
            raise ValueError("Logits output must have disjoint storage")
        return out

    @torch.inference_mode()
    def run_raw(self, name, x, out=None):
        out = self._buffers(x, out)
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device)
            if name == "torch_kn":
                torch.mm(x, self.weight, out=out)
            elif name == "gemv" and x.size(0) <= 2:
                launch_gemv(x, self.weight, out, stream.cuda_stream)
            elif name in direct_triton.TILES:
                direct_triton.launch(name, x, self.weight, out)
            elif name.startswith("small_twin_"):
                from .direct_small_triton import launch

                launch(name, x, self.weight, out)
            elif name.startswith("gemv_") and x.size(0) <= 4:
                _, implementation, config = name.split("_")
                fn = _entry(implementation, "run", (_PTR, _PTR, _PTR, _PTR, _INT, _INT, _PTR))
                status = fn(x.data_ptr(), self.weight.data_ptr(), out.data_ptr(), None,
                            x.size(0), int(config), stream.cuda_stream)
                if status:
                    raise RuntimeError(f"{name} returned HIP status {status}")
            elif name.startswith("rolling_"):
                rolling = self._prepare_rolling(x.device.index)
                rolling.launch(x.size(0), x, self.weight, out, name, stream.cuda_stream)
            elif name.startswith("rolling2d_"):
                from . import direct_rolling_2d

                direct_rolling_2d.preload(x.device.index)
                direct_rolling_2d.launch(x.size(0), x, self.weight, out, name, stream.cuda_stream)
            elif name.startswith("roc_index_"):
                launch_indexed(int(name.rsplit("_", 1)[1]), x, self.weight, out, stream.cuda_stream)
            elif name in ROC_COLUMN_ROUTES:
                self._launch_roc_columns(name, x, out, stream.cuda_stream)
            elif name in ROC_INDEXED_COLUMNS:
                self._launch_roc_indexed_columns(name, x, out, stream.cuda_stream)
            else:
                raise ValueError(f"Unsupported direct-X LM-head route: {name}")
            for tensor in (x, self.weight, out):
                tensor.record_stream(stream)
        return out

    def _launch_roc_columns(self, name, x, out, stream):
        fn = _entry("indexed", "head_direct_x_part", (_INT, _INT, _INT, _PTR, _PTR, _PTR, _PTR))
        m, device, item_size = x.size(0), x.device.index, x.element_size()
        x_ptr, w_ptr, out_ptr = x.data_ptr(), self.weight.data_ptr(), out.data_ptr()
        for start, stop in roc_column_ranges(name):
            offset = start * item_size
            status = fn(m, stop - start, device, stream, x_ptr, w_ptr + offset, out_ptr + offset)
            if status:
                raise RuntimeError(f"{name} columns [{start}, {stop}) returned rocBLAS status {status}")

    def _launch_roc_indexed_columns(self, name, x, out, stream):
        fn = _entry("indexed", "head_direct_x_indexed_part",
                    (_INT, _INT, _INT, _INT, _PTR, _PTR, _PTR, _PTR))
        m, device, item_size = x.size(0), x.device.index, x.element_size()
        x_ptr, w_ptr, out_ptr = x.data_ptr(), self.weight.data_ptr(), out.data_ptr()
        for start, stop, index in roc_indexed_columns(name):
            offset = start * item_size
            status = fn(index, m, stop - start, device, stream, x_ptr, w_ptr + offset, out_ptr + offset)
            if status:
                raise RuntimeError(f"{name} columns [{start}, {stop}) returned rocBLAS status {status}")

    @torch.inference_mode()
    def memory_probe(self, name, x, out=None):
        """Launch the Triton layout probe with the same load and store geometry."""
        out = self._buffers(x, out)
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream(x.device)
            if name in direct_triton.TILES:
                direct_triton.launch(name, x, self.weight, out, only_memory=True)
            elif name.startswith("rolling_"):
                from . import direct_rolling

                direct_rolling.preload(x.device.index, memory_probe=True)
                direct_rolling.launch(x.size(0), x, self.weight, out, name, stream.cuda_stream,
                                      memory_probe=True)
            else:
                raise ValueError(f"Missing memory-only route for {name}")
            for tensor in (x, self.weight, out):
                tensor.record_stream(stream)
        return out

    def prepare(self, x, out=None):
        """Warm the chosen route on the caller's current stream before capture."""
        return self(x, out=out)

    def __call__(self, x, out=None):
        if x.ndim != 2:
            raise ValueError(f"Expected X[M,{K}]")
        return self.run_raw(self.route(x.size(0)), x, out=out)
