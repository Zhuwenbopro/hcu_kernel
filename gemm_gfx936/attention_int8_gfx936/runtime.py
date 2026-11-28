"""Execute the frozen gfx936 INT8 attention policy on the current HIP stream."""
import ctypes as C
from functools import lru_cache
import hashlib
from threading import Lock

import torch

from ..gate_up_gemm_gfx936.int8 import _pack_into
from ..gate_up_gemm_gfx936.runtime import (
    AssemblyKernel, INT, PTR, check_hip, check_tensor, hip, record_stream,
)
from .policy import BUILD, K, MAX_M, PAYLOAD, WIDTHS, catalog, leaves, resolve, selected_route


def _code_path(n, rec):
    if rec["kind"] == "knasm":
        path = PAYLOAD / rec["file"]
    else:
        path = BUILD / f"attention_{n}" / rec["file"]
    if not path.is_file():
        raise RuntimeError("Build the packaged kernels with python -m gemm_gfx936.attention_int8_gfx936.build")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != rec["sha256"]:
        raise RuntimeError(f"Code object digest mismatch for {path}")
    return path


class _PhysicalKNKernel:
    """Native code produced from the Triton KN ABI with a fixed LDS schedule."""

    def __init__(self, path, symbol, dynamic_lds):
        self.module, self.function = PTR(), PTR()
        self.dynamic_lds = dynamic_lds
        api = hip()
        check_hip(api.hipModuleLoad(C.byref(self.module), bytes(path)))
        try:
            check_hip(api.hipModuleGetFunction(C.byref(self.function), self.module, symbol.encode()))
        except RuntimeError:
            api.hipModuleUnload(self.module)
            raise

    def launch(self, grid, threads, args, stream):
        pointers = (PTR * len(args))(*(C.addressof(arg) for arg in args))
        check_hip(hip().hipModuleLaunchKernel(
            self.function, *grid, threads, 1, 1, self.dynamic_lds, stream, pointers, None,
        ))


@lru_cache(maxsize=None)
def _open_kernel(n, device, family):
    rec = catalog()[str(n)][family]
    path = _code_path(n, rec)
    with torch.cuda.device(device):
        if rec["kind"] == "knasm":
            return _PhysicalKNKernel(path, rec["symbol"], rec["dynamic_lds"])
        return AssemblyKernel(path, rec["symbol"], rec["lds"], rec["vgprs"])


def _weight_layout(rec):
    if rec["kind"] in ("knasm", "triton"):
        return ("kn", None)
    if rec["w_layout"] == "tile":
        return ("tile", rec["bn"])
    if rec["w_layout"] == "stage":
        return ("stage", None)
    raise ValueError(f"Unsupported W layout {rec['w_layout']!r}")


class AttentionInt8:
    """Single-rank W8A8 linear projection with an immutable W and row-major X."""

    def __init__(self, weight_nk, scale_w):
        if weight_nk.ndim != 2 or weight_nk.shape[0] not in WIDTHS:
            raise ValueError(f"Expected INT8 W[N,{K}], N in {WIDTHS}")
        self.n, self.device = weight_nk.shape[0], weight_nk.device
        if self.device.type != "cuda":
            raise ValueError("AttentionInt8 requires gfx936")
        props = torch.cuda.get_device_properties(self.device)
        if (not getattr(props, "gcnArchName", "").startswith("gfx936") or props.multi_processor_count != 80):
            raise ValueError("AttentionInt8 requires an 80-CU gfx936")
        check_tensor(weight_nk, (self.n, K), torch.int8, self.device, 1, "W")
        if scale_w.ndim == 1:
            scale_w = scale_w.unsqueeze(1)
        check_tensor(scale_w, (self.n, 1), torch.float32, self.device, 4, "scale_w")
        self.weight_nk, self.scale_w = weight_nk, scale_w
        self._packed = {}
        self._kernels = {}
        self._lock = Lock()
        with torch.cuda.device(self.device):
            self._source_stream = torch.cuda.current_stream(self.device)
            self._source_ready = self._source_stream.record_event()

    def route(self, m):
        return selected_route(self.n, m)

    def _get_weight(self, layout, stream):
        cached = self._packed.get(layout)
        if cached is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up this route before HIP Graph capture")
            kind, width = layout
            source = None
            if kind == "tile":
                source = self._get_weight(("stage", None), stream)
            with self._lock:
                cached = self._packed.get(layout)
                if cached is None:
                    if stream != self._source_stream and not self._source_ready.query():
                        stream.wait_event(self._source_ready)
                    if kind == "kn":
                        packed = self.weight_nk.T.contiguous()
                        self.weight_nk.record_stream(stream)
                    elif kind == "stage":
                        packed = self.weight_nk.new_empty(self.n * K)
                        _pack_into(self.weight_nk, packed, self.n, weight=True)
                        self.weight_nk.record_stream(stream)
                    else:
                        packed = (source.view(K//64, self.n//width, width*64)
                                  .permute(1, 0, 2).contiguous().view(-1))
                        source.record_stream(stream)
                    cached = packed, stream, stream.record_event()
                    self._packed[layout] = cached
        packed, owner, ready = cached
        if stream != owner and not ready.query():
            stream.wait_event(ready)
        return packed

    def _kernel(self, family):
        kernel = self._kernels.get(family)
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up this route before HIP Graph capture")
            kernel = _open_kernel(self.n, self.device, family)
            self._kernels[family] = kernel
        return kernel

    def _launch_leaf(self, launch_plan, x, sx, out, stream):
        m = x.size(0)
        family, rec, grid, argument = launch_plan
        weight = self._get_weight(_weight_layout(rec), stream)
        if rec["kind"] == "triton":
            from .triton_kn import launch

            launch(family, x, weight, sx, self.scale_w, out)
        else:
            kernel = self._kernel(family)
            if rec["kind"] == "knasm":
                args = (PTR(x.data_ptr()), PTR(weight.data_ptr()), PTR(sx.data_ptr()),
                        PTR(self.scale_w.data_ptr()), PTR(out.data_ptr()), INT(m), PTR(), PTR())
            else:
                args = (PTR(x.data_ptr()), PTR(weight.data_ptr()), PTR(out.data_ptr()), INT(m),
                        INT(self.n), INT(K), INT(argument), PTR(sx.data_ptr()), PTR(self.scale_w.data_ptr()))
            kernel.launch(grid, rec["waves"] * 64, args, stream.cuda_stream)
        record_stream(stream, x, weight, sx, self.scale_w, out)

    @torch.inference_mode()
    def launch(self, route, x, scale_x, out):
        """Run a shipped route explicitly and write the supplied BF16 buffer."""
        m = x.size(0) if x.ndim == 2 else 0
        if not 1 <= m <= MAX_M:
            raise ValueError(f"Expected M=1..{MAX_M}, got {m}")
        if scale_x.ndim == 1:
            scale_x = scale_x.unsqueeze(1)
        check_tensor(x, (m, K), torch.int8, self.device, 16, "X")
        check_tensor(scale_x, (m, 1), torch.float32, self.device, 4, "scale_x")
        check_tensor(out, (m, self.n), torch.bfloat16, self.device, 8, "Y")
        out_storage = out.untyped_storage().data_ptr()
        if any(out_storage == t.untyped_storage().data_ptr()
               for t in (x, scale_x, self.weight_nk, self.scale_w)):
            raise ValueError("Y requires its own storage")
        plan = tuple((rows, resolve(self.n, rows, name))
                     for rows, name in leaves(self.n, m, route))
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            if stream != self._source_stream and not self._source_ready.query():
                stream.wait_event(self._source_ready)
            if len(plan) == 1:
                self._launch_leaf(plan[0][1], x, scale_x, out, stream)
            else:
                start = 0
                for rows, launch_plan in plan:
                    stop = start + rows
                    self._launch_leaf(launch_plan, x[start:stop], scale_x[start:stop], out[start:stop], stream)
                    start = stop
        return out

    @torch.inference_mode()
    def __call__(self, x, scale_x, *, out=None):
        m = x.size(0) if x.ndim == 2 else 0
        name = self.route(m)
        if out is None:
            out = x.new_empty((m, self.n), dtype=torch.bfloat16)
        return self.launch(name, x, scale_x, out)
