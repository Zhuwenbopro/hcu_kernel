"""BF16 LM-head kernels that read the caller's row-major X directly."""
from dataclasses import dataclass

import triton
import triton.language as tl

K = 5120
N = 124160


@dataclass(frozen=True)
class Tile:
    rows: int
    cols: int
    inner: int
    waves: int
    group_rows: int = 0
    stages: int = 2


TILES = {
    "triton_32x128x64": Tile(32, 128, 64, 4),
    "triton_64x128x32": Tile(64, 128, 32, 4),
    "triton_64x256x32": Tile(64, 256, 32, 4),
    "triton_64x256x64": Tile(64, 256, 64, 4),
    "triton_128x128x32": Tile(128, 128, 32, 4),
    "triton_128x256x32": Tile(128, 256, 32, 8),
    "triton_128x256x64": Tile(128, 256, 64, 8),
    "triton_128x256x32_g4": Tile(128, 256, 32, 8, 4),
    "triton_256x128x32": Tile(256, 128, 32, 8),
    "triton_256x256x32": Tile(256, 256, 32, 8),
}


@triton.jit(do_not_specialize=["rows", "m_tiles"])
def _head_direct_x(
    x, w, out, rows, m_tiles,
    width: tl.constexpr, inner: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
    group_rows: tl.constexpr, only_memory: tl.constexpr,
):
    program = tl.program_id(0)
    if group_rows == 0:
        tile_n = program // m_tiles
        tile_m = program % m_tiles
    else:
        n_tiles: tl.constexpr = width // bn
        group_span: tl.constexpr = n_tiles * group_rows
        group_start = (program // group_span) * group_rows
        local_span = tl.minimum(m_tiles - group_start, group_rows)
        offset = program % group_span
        tile_m = group_start + offset % local_span
        tile_n = offset // local_span

    mi = tile_m * bm + tl.arange(0, bm)
    ni = tile_n * bn + tl.arange(0, bn)
    ki = tl.arange(0, bk)
    xp = x + mi[:, None] * inner + ki[None, :]
    wp = w + ki[:, None] * width + ni[None, :]
    acc = tl.full((bm, bn), 0, tl.float32)
    for _ in range(inner // bk):
        if only_memory:
            tl.load(xp, mask=mi[:, None] < rows, other=0, volatile=True)
            tl.load(wp, volatile=True)
        else:
            xv = tl.load(xp, mask=mi[:, None] < rows, other=0)
            wv = tl.load(wp)
            acc = tl.dot(xv, wv, acc)
        xp += bk
        wp += bk * width
    tl.store(out + mi[:, None] * width + ni[None, :], acc, mask=mi[:, None] < rows)


def launch(name, x, w, out, *, only_memory=False):
    tile = TILES[name]
    m_tiles = triton.cdiv(x.size(0), tile.rows)
    assert N % tile.cols == 0 and K % tile.inner == 0
    if only_memory:
        if tile.group_rows:
            raise ValueError("Checksum probe expects the ungrouped Triton route")
        return _head_direct_probe[(m_tiles * (N // tile.cols),)](
            x, w, out, x.size(0), m_tiles, N, K, tile.rows, tile.cols, tile.inner,
            num_warps=tile.waves, num_stages=tile.stages,
        )
    return _head_direct_x[(m_tiles * (N // tile.cols),)](
        x, w, out, x.size(0), m_tiles, N, K, tile.rows, tile.cols,
        tile.inner, tile.group_rows, only_memory,
        num_warps=tile.waves, num_stages=tile.stages, matrix_instr_nonkdim=16,
    )


@triton.jit(do_not_specialize=["rows", "m_tiles"])
def _head_direct_probe(
    x, w, out, rows, m_tiles,
    width: tl.constexpr, inner: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    program = tl.program_id(0)
    tile_n = program // m_tiles
    tile_m = program % m_tiles
    mi = tile_m * bm + tl.arange(0, bm)
    ni = tile_n * bn + tl.arange(0, bn)
    ki = tl.arange(0, bk)
    xp = x + mi[:, None] * inner + ki[None, :]
    wp = w + ki[:, None] * width + ni[None, :]
    x_sum = tl.full((bm, bk), 0, tl.float32)
    w_sum = tl.full((bk, bn), 0, tl.float32)
    for _ in range(inner // bk):
        x_sum += tl.load(xp, mask=mi[:, None] < rows, other=0).to(tl.float32)
        w_sum += tl.load(wp).to(tl.float32)
        xp += bk
        wp += bk * width
    check = tl.sum(x_sum, 1)[:, None] + tl.sum(w_sum, 0)[None, :]
    tl.store(out + mi[:, None] * width + ni[None, :], check, mask=mi[:, None] < rows)
