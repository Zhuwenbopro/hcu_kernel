"""INT8 attention GEMM with raw row-major X and genuinely contiguous W[K,N]."""
from typing import NamedTuple

import torch
import triton
import triton.language as tl

K = 5120
NS = (7168, 8192)


class Tile(NamedTuple):
    m: int
    n: int
    k: int
    warps: int
    stages: int
    group_m: int = 1


TILES = {
    "kn16x32x64_w2": Tile(16, 32, 64, 2, 2),
    "kn16x64x64_w2": Tile(16, 64, 64, 2, 2),
    "kn16x64x128_w2": Tile(16, 64, 128, 2, 2),
    "kn16x64x256_w4": Tile(16, 64, 256, 4, 2),
    "kn16x128x128_w4": Tile(16, 128, 128, 4, 2),
    "kn32x64x128_w2": Tile(32, 64, 128, 2, 2),
    "kn32x128x64_w4": Tile(32, 128, 64, 4, 2),
    "kn32x128x128_w4": Tile(32, 128, 128, 4, 2),
    "kn64x64x128_w4": Tile(64, 64, 128, 4, 2),
    "kn64x128x64_w4": Tile(64, 128, 64, 4, 2),
    "kn64x128x128_w4_g4": Tile(64, 128, 128, 4, 2, 4),
    "kn64x256x64_w4_g4": Tile(64, 256, 64, 4, 2, 4),
    "kn128x128x64_w4_g8": Tile(128, 128, 64, 4, 2, 8),
    "kn128x128x128_w4_g8": Tile(128, 128, 128, 4, 2, 8),
    "kn128x256x64_w8_g8": Tile(128, 256, 64, 8, 2, 8),
}



# Additional neighbor configurations for the decode-sized physical KN path.
DECODE_TILES = {
    "kn16x64x64_w4": Tile(16, 64, 64, 4, 2),
    "kn16x64x128_w4": Tile(16, 64, 128, 4, 2),
    "kn16x64x256_w2": Tile(16, 64, 256, 2, 2),
    "kn16x128x64_w4": Tile(16, 128, 64, 4, 2),
    "kn16x128x128_w2": Tile(16, 128, 128, 2, 2),
    "kn16x128x128_w4_s1": Tile(16, 128, 128, 4, 1),
    "kn16x128x128_w4_s3": Tile(16, 128, 128, 4, 3),
    "kn16x128x256_w4": Tile(16, 128, 256, 4, 2),
    "kn16x256x64_w4": Tile(16, 256, 64, 4, 2),
    "kn16x256x128_w4": Tile(16, 256, 128, 4, 2),
    "kn32x64x128_w4": Tile(32, 64, 128, 4, 2),
    "kn32x128x64_w2": Tile(32, 128, 64, 2, 2),
    "kn32x128x128_w2": Tile(32, 128, 128, 2, 2),
    "kn32x128x128_w4_s1": Tile(32, 128, 128, 4, 1),
    "kn32x128x128_w4_s3": Tile(32, 128, 128, 4, 3),
    "kn32x128x256_w4": Tile(32, 128, 256, 4, 2),
    "kn32x256x128_w4": Tile(32, 256, 128, 4, 2),
    "kn64x64x128_w2": Tile(64, 64, 128, 2, 2),
    "kn64x128x128_w4": Tile(64, 128, 128, 4, 2),
    "kn64x128x128_w4_s1": Tile(64, 128, 128, 4, 1),
}
TILES.update(DECODE_TILES)

@triton.jit
def _gemm_kn(
    X, W, SX, SW, Y, M,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    n_m = tl.cdiv(M, BM)
    n_n = N // BN
    if GROUP_M == 1:
        tile_m = pid // n_n
        tile_n = pid % n_n
    else:
        group_span = GROUP_M * n_n
        m_first = (pid // group_span) * GROUP_M
        m_in_group = tl.minimum(n_m - m_first, GROUP_M)
        group_pid = pid % group_span
        tile_m = m_first + group_pid % m_in_group
        tile_n = group_pid // m_in_group

    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    xp = X + rows[:, None] * K + inner[None, :]
    wp = W + inner[:, None] * N + cols[None, :]
    acc = tl.full((BM, BN), 0, tl.int32)
    for step in range(K // BK):
        x = tl.load(xp + step * BK, mask=rows[:, None] < M, other=0)
        w = tl.load(wp + step * (BK * N))
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)

    sx = tl.load(SX + rows, mask=rows < M, other=0.0)
    sw = tl.load(SW + cols)
    scales = sx[:, None] * sw[None, :]
    out = (acc.to(tl.float32) * scales).to(tl.bfloat16)
    tl.store(Y + rows[:, None] * N + cols[None, :], out, mask=rows[:, None] < M)


def pack_weight(weight_nk):
    """Transpose once to physical row-major W[K,N], retaining logical N order."""
    if weight_nk.shape not in {(n, K) for n in NS} or weight_nk.dtype != torch.int8:
        raise ValueError("expected INT8 W[N,5120] with N=7168 or 8192")
    return weight_nk.T.contiguous()


def configs(m):
    """Return candidate tile names for a decode or prefill row count."""
    if not 1 <= m <= 8192:
        raise ValueError("M must be in 1..8192")
    if m <= 16:
        return [
            "kn16x32x64_w2", "kn16x64x64_w2", "kn16x64x128_w2",
            "kn16x64x256_w4", "kn16x128x128_w4",
        ]
    if m <= 64:
        return [
            "kn16x64x128_w2", "kn16x128x128_w4", "kn32x64x128_w2",
            "kn32x128x64_w4", "kn32x128x128_w4", "kn64x64x128_w4",
        ]
    if m <= 256:
        return [
            "kn32x128x64_w4", "kn32x128x128_w4", "kn64x64x128_w4",
            "kn64x128x64_w4", "kn64x128x128_w4_g4", "kn64x256x64_w4_g4",
        ]
    return [
        "kn64x128x64_w4", "kn64x128x128_w4_g4", "kn64x256x64_w4_g4",
        "kn128x128x64_w4_g8", "kn128x128x128_w4_g8", "kn128x256x64_w8_g8",
    ]


def launch(name, x, w_kn, sx, sw, out):
    """Run one HIP kernel, reading X and the supplied physical KN allocation."""
    m, k = x.shape
    wk, n = w_kn.shape
    if k != K or wk != K or n not in NS or not 1 <= m <= 8192:
        raise ValueError("expected X[M,5120], W[5120,N], N=7168 or 8192, M=1..8192")
    if x.dtype != torch.int8 or w_kn.dtype != torch.int8:
        raise ValueError("expected INT8 X and W")
    if w_kn.stride() != (n, 1) or x.stride() != (K, 1):
        raise ValueError("X and W require contiguous row-major MK and KN storage")
    if sx.dtype != torch.float32 or sx.shape not in ((m,), (m, 1)) or not sx.is_contiguous():
        raise ValueError("expected contiguous FP32 per-token scales")
    if sw.dtype != torch.float32 or sw.shape not in ((n,), (n, 1)) or not sw.is_contiguous():
        raise ValueError("expected contiguous FP32 per-channel scales")
    if out.shape != (m, n) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("expected contiguous BF16 out[M,N]")
    if not x.is_cuda or any(t.device != x.device for t in (w_kn, sx, sw, out)):
        raise ValueError("all operands must be on the same GPU")

    tile = TILES[name]
    grid = (triton.cdiv(m, tile.m) * (n // tile.n),)
    _gemm_kn[grid](
        x, w_kn, sx, sw, out, m,
        n, K, tile.m, tile.n, tile.k, tile.group_m,
        num_warps=tile.warps, num_stages=tile.stages, matrix_instr_nonkdim=16,
    )
    return out
