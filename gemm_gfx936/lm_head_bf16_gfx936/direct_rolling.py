"""Raw row-major X rolling BF16 LM-head kernels for gfx936."""

import ctypes as C
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock

import torch

from .kernels.rolling_asm import Config, K, N
from .rolling import _check, _runtime, policy as published_policy


_BUILD = Path(__file__).resolve().parent / "build" / "direct_rolling"
_MODULES = {}
_LOCK = Lock()
_PTR = C.c_void_p
_UINT = C.c_uint32


@dataclass(frozen=True)
class Route:
    config: Config
    parts: int

    @property
    def name(self):
        return f"rolling_{self.config.name}_np{self.parts}"

    @property
    def stem(self):
        return f"{self.config.name}-raw"


@lru_cache(maxsize=1)
def catalog():
    candidates = [
        Route(replace(kernel.config, xt=0), kernel.parts)
        for kernel in published_policy()[0]
    ]
    additions = (
        (16, 128, 2, 1, 16, 3),
        (32, 128, 2, 1, 16, 3),
        (32, 256, 4, 1, 16, 2),
        (48, 256, 4, 1, 16, 2),
        (64, 256, 4, 2, 16, 2),
        (96, 256, 8, 2, 16, 3),
        (128, 256, 8, 2, 16, 3),
        (128, 256, 8, 4, 16, 3),
    )
    for bm, bn, nw, wm, bk, parts in additions:
        candidates.append(Route(Config(bm, bn, nw, wm, 2, cache=0, bk=bk, xt=0), parts))

    # Keep one M tile for the 65..80 and 65..96 intervals. Wider N
    # segments and LDS padding can change throughput without packing X.
    small_tail_configs = (
        Config(80, 128, 2, 1, 2, cache=0, bk=16, xt=0),
        Config(80, 128, 2, 1, 2, cache=0, bk=16, xt=0, wpad=64),
        Config(80, 256, 4, 1, 2, cache=0, bk=16, xt=0, wpad=64),
        Config(96, 128, 2, 1, 2, cache=0, bk=16, xt=0, wpad=64),
        Config(96, 128, 2, 2, 2, cache=0, bk=16, xt=0),
        Config(96, 128, 2, 2, 2, cache=0, bk=16, xt=0, wpad=64),
        Config(96, 256, 4, 2, 2, cache=0, bk=16, xt=0),
        Config(96, 256, 4, 2, 2, cache=0, bk=16, xt=0, wpad=64),
    )
    for config in small_tail_configs:
        candidates.append(Route(config, 3))
    reference = Config(96, 256, 8, 2, 2, cache=0, bk=16, xt=0)
    for parts in (1, 2, 4):
        candidates.append(Route(reference, parts))
    for config in (small_tail_configs[1], small_tail_configs[5], small_tail_configs[7]):
        for parts in (1, 2):
            candidates.append(Route(config, parts))

    result = {}
    for candidate in candidates:
        q = candidate.config
        if (
            q.xt != 0
            or N % q.bn
            or K % q.bk
            or q.bm % (16 * q.wm)
            or q.bn % (32 * q.wn)
            or not 1 <= candidate.parts <= N // q.bn
            or q.vgprs > 256
            or q.lds > 65536
        ):
            raise ValueError(f"Invalid raw rolling route {candidate.name}")
        if candidate.name in result:
            raise ValueError(f"Duplicate raw rolling route {candidate.name}")
        result[candidate.name] = candidate
    return result


@lru_cache(maxsize=None)
def routes(m):
    if not 1 <= m <= 192:
        return ()
    order = sorted(catalog().values(), key=lambda route: (route.config.bm, route.name))
    return tuple(candidate.name for candidate in order if m <= candidate.config.bm)


def metadata(name):
    return catalog()[name]


def preload(device_index, *, memory_probe=False):
    """Verify code-object hashes and load modules outside HIP Graph capture."""
    key = device_index, memory_probe
    with _LOCK:
        if key in _MODULES:
            return
        manifest_path = _BUILD / "audit.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Run python -m {__package__}.build_direct_rolling")
        manifest = json.loads(manifest_path.read_text())
        objects = manifest["memory_probe" if memory_probe else "compute"]
        if not objects:
            raise RuntimeError("Build raw rolling memory probes with --memory-probe")
        suffix = "-memory" if memory_probe else ""
        hip = _runtime()
        modules = {}
        loaded = []
        with torch.cuda.device(device_index):
            try:
                for candidate in catalog().values():
                    if candidate.stem in modules:
                        continue
                    path = _BUILD / f"{candidate.stem}{suffix}.hsaco"
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest != objects[candidate.stem]["code_object_sha256"]:
                        raise RuntimeError(f"Code object digest mismatch: {path.name}")
                    module, function = _PTR(), _PTR()
                    _check(hip, hip.hipModuleLoad(C.byref(module), bytes(path)), path.name)
                    loaded.append(module)
                    _check(
                        hip,
                        hip.hipModuleGetFunction(C.byref(function), module, b"rolling_mmac"),
                        f"{path.name} symbol lookup",
                    )
                    modules[candidate.stem] = module, function
            except Exception:
                for module in loaded:
                    hip.hipModuleUnload(module)
                raise
        _MODULES[key] = modules


def launch(m, x, w, out, name, stream, *, memory_probe=False):
    """Launch the selected raw-X route and write the supplied BF16 output."""
    candidate = metadata(name)
    q = candidate.config
    if not 1 <= m <= q.bm:
        raise ValueError(f"{candidate.name} requires M in 1..{q.bm}")
    for tensor, expected in ((x, (m, K)), (w, (K, N)), (out, (m, N))):
        if (
            tensor.shape != expected
            or tensor.dtype != torch.bfloat16
            or tensor.device != x.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError("Raw rolling requires distinct aligned contiguous BF16 X/W/Y")
    if out.untyped_storage().data_ptr() in (
        x.untyped_storage().data_ptr(), w.untyped_storage().data_ptr(),
    ):
        raise ValueError("Raw rolling output cannot alias X or W")
    modules = _MODULES.get((x.device.index, memory_probe))
    if modules is None:
        raise RuntimeError("Preload raw rolling modules before launch and graph capture")
    _, function = modules[candidate.stem]
    hip = _runtime()
    tiles = N // q.bn
    threads = q.nw * 64
    for part in range(candidate.parts):
        first = part * tiles // candidate.parts
        last = (part + 1) * tiles // candidate.parts
        offset = q.bn * first * w.element_size()
        args = (
            _PTR(x.data_ptr()), _PTR(w.data_ptr() + offset), _PTR(out.data_ptr() + offset),
            _UINT(m), _UINT(0), _UINT(K // q.bk), _UINT(0),
        )
        params = (_PTR * len(args))(*(C.cast(C.byref(arg), _PTR) for arg in args))
        _check(
            hip,
            hip.hipExtModuleLaunchKernel(
                function, (last - first) * threads, 1, 1, threads, 1, 1,
                0, stream, params, None, None, None, 0,
            ),
            f"raw rolling M={m} segment {part + 1}/{candidate.parts}",
        )
    return out
