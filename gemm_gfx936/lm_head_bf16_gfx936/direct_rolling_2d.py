"""Grouped native rolling BF16 LM head with raw X and independent M tiles."""

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock

import torch

from .kernels.rolling_asm import Config, K, N, ROW_W, ROW_X, render
from .lm_head import _check_buffer
from .rolling import _check, _runtime


MAX_M = 4096
_BUILD = Path(__file__).resolve().parent / "build" / "direct_rolling_2d"
_GROUPS = (1, 2, 4, 8, 16, None)
_MODULES = {}
_LOCK = Lock()
_PTR = C.c_void_p
_UINT = C.c_uint32


@dataclass(frozen=True)
class Route:
    config: Config
    group_m: int | None

    @property
    def name(self):
        group = "all" if self.group_m is None else str(self.group_m)
        return f"rolling2d_{self.config.name}_g{group}"

    @property
    def stem(self):
        return f"{self.config.name}-raw-2d"


@lru_cache(maxsize=1)
def catalog():
    tiles = (
        (128, 128, 4, 2), (128, 256, 8, 2),
        (192, 128, 4, 2), (192, 256, 8, 2),
        (256, 128, 4, 4), (256, 256, 8, 4),
    )
    result = {}
    for bm, bn, nw, wm in tiles:
        q = Config(bm, bn, nw, wm, 2, cache=0, bk=16, xt=0)
        if (
            N % q.bn or K % q.bk or q.bm % (16 * q.wm) or q.bn * q.bk % (q.nw * 512)
            or not q.wloads
            or q.bn % (32 * q.wn) or q.vgprs > 256 or q.lds > 65536
        ):
            raise ValueError(f"Invalid grouped raw rolling geometry {q}")
        for group in _GROUPS:
            route = Route(q, group)
            result[route.name] = route
    return result


def metadata(name):
    return catalog()[name]


@lru_cache(maxsize=None)
def routes(m):
    if not 1 <= m <= MAX_M:
        return ()
    return tuple(
        r.name for r in catalog().values()
        if r.group_m is None or r.group_m < (m + r.config.bm - 1) // r.config.bm
    )


def geometry(m, name):
    if not 1 <= m <= MAX_M:
        raise ValueError(f"Grouped raw rolling requires M in 1..{MAX_M}")
    route = metadata(name)
    q = route.config
    m_tiles = (m + q.bm - 1) // q.bm
    m_band = m_tiles if route.group_m is None else min(route.group_m, m_tiles)
    return (m_band, N // q.bn, (m_tiles + m_band - 1) // m_band), q.nw * 64


def _replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected rolling assembly anchor: {old}")
    return source.replace(old, new)


def render_tiled(config):
    """Keep the xt=0 body and derive tile-local X/Y pointers and M bounds."""
    if config.xt != 0:
        raise ValueError("Grouped raw rolling requires xt=0")
    source = render(config)
    source = _replace_one(
        source,
        "s_load_dwordx4 s[8:11], s[4:5], 0",
        "s_mov_b32 s42, s8\ns_load_dwordx4 s[8:11], s[4:5], 0",
    )
    anchor = "s_mov_b64 s[16:17], s[10:11]"
    prologue = (
        "s_mul_i32 s42, s42, s15",
        "s_add_u32 s42, s42, s6",
        f"s_mul_i32 s42, s42, {config.bm}",
        "s_cmp_lt_u32 s42, s14",
        "s_cbranch_scc1 .Lm_tile_in_bounds",
        "s_endpgm",
        ".Lm_tile_in_bounds:",
        "s_sub_u32 s14, s14, s42",
        f"s_min_u32 s14, s14, {config.bm}",
        f"s_mul_i32 s15, s42, {ROW_W}",
        f"s_mul_i32 s42, s42, {ROW_X}",
        "s_add_u32 s8, s8, s42",
        "s_addc_u32 s9, s9, 0",
        "s_add_u32 s12, s12, s15",
        "s_addc_u32 s13, s13, 0",
        "s_mov_b32 s15, 0",
        "s_mov_b32 s6, s7",
        anchor,
    )
    source = _replace_one(source, anchor, "\n".join(prologue))
    header = ".amdhsa_system_sgpr_workgroup_id_x 1"
    return _replace_one(
        source, header,
        header + "\n  .amdhsa_system_sgpr_workgroup_id_y 1\n  .amdhsa_system_sgpr_workgroup_id_z 1",
    )


def preload(device_index, *, memory_probe=False):
    """Load verified code objects before serving or HIP Graph capture."""
    key = device_index, memory_probe
    with _LOCK:
        if key in _MODULES:
            return
        manifest = _BUILD / "audit.json"
        if not manifest.is_file():
            raise RuntimeError(f"Run python -m {__package__}.build_direct_rolling_2d")
        objects = json.loads(manifest.read_text())["memory_probe" if memory_probe else "compute"]
        if not objects:
            raise RuntimeError("Build grouped rolling memory probes with --memory-probe")
        suffix = "-memory" if memory_probe else ""
        hip = _runtime()
        modules = {}
        loaded = []
        with torch.cuda.device(device_index):
            try:
                for route in catalog().values():
                    if route.stem in modules:
                        continue
                    path = _BUILD / f"{route.stem}{suffix}.hsaco"
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest != objects[route.stem]["code_object_sha256"]:
                        raise RuntimeError(f"Code object digest mismatch: {path.name}")
                    module, function = _PTR(), _PTR()
                    _check(hip, hip.hipModuleLoad(C.byref(module), bytes(path)), path.name)
                    loaded.append(module)
                    _check(
                        hip,
                        hip.hipModuleGetFunction(C.byref(function), module, b"rolling_mmac"),
                        f"{path.name} symbol lookup",
                    )
                    modules[route.stem] = module, function
            except Exception:
                for module in loaded:
                    hip.hipModuleUnload(module)
                raise
        _MODULES[key] = modules


def launch(m, x, w, out, name, stream, *, memory_probe=False):
    """Launch disjoint M/N tiles using original contiguous BF16 X and W."""
    route = metadata(name)
    (m_band, n_tiles, m_groups), threads = geometry(m, name)
    _check_buffer(x, (m, K), x.device, "X")
    _check_buffer(w, (K, N), x.device, "W")
    _check_buffer(out, (m, N), x.device, "out")
    if out.untyped_storage().data_ptr() in (
        x.untyped_storage().data_ptr(), w.untyped_storage().data_ptr(),
    ):
        raise ValueError("Grouped raw rolling output cannot alias X or W")
    modules = _MODULES.get((x.device.index, memory_probe))
    if modules is None:
        raise RuntimeError("Preload grouped raw rolling before launch and graph capture")
    _, function = modules[route.stem]
    hip = _runtime()
    args = (
        _PTR(x.data_ptr()), _PTR(w.data_ptr()), _PTR(out.data_ptr()),
        _UINT(m), _UINT(m_band), _UINT(K // route.config.bk), _UINT(0),
    )
    params = (_PTR * len(args))(*(C.cast(C.byref(arg), _PTR) for arg in args))
    _check(
        hip,
        hip.hipExtModuleLaunchKernel(
            function, m_band * threads, n_tiles, m_groups, threads, 1, 1,
            0, stream, params, None, None, None, 0,
        ),
        f"grouped raw rolling M={m} grid={(m_band, n_tiles, m_groups)}",
    )
    return out
