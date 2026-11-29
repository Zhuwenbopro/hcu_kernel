"""Direct BF16 LM head with a shared weight tile for a body and a tail."""

import triton
import triton.language as tl

from .lm_head import K, N

TILES = {
    "small_twin_b80_n128_k32_w4": (16, 128, 32, 4),
    "small_twin_b96_n128_k64_w4": (32, 128, 64, 4),
    "small_twin_b96_n256_k32_w8": (32, 256, 32, 8),
}


@triton.jit(do_not_specialize=["m"])
def head_twin_dot(
    x, w, y, m, tail: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
    inner: tl.constexpr, width: tl.constexpr,
):
    columns = tl.program_id(0) * bn + tl.arange(0, bn)
    body_rows = tl.arange(0, 64)
    tail_rows = 64 + tl.arange(0, tail)
    depth = tl.arange(0, bk)
    body_x = x + body_rows[:, None] * inner + depth[None, :]
    tail_x = x + tail_rows[:, None] * inner + depth[None, :]
    weight = w + depth[:, None] * width + columns[None, :]
    body_acc = tl.full((64, bn), 0, tl.float32)
    tail_acc = tl.full((tail, bn), 0, tl.float32)
    for _ in range(inner // bk):
        weight_tile = tl.load(weight)
        body_x_tile = tl.load(body_x)
        tail_x_tile = tl.load(tail_x, mask=tail_rows[:, None] < m, other=0)
        body_acc = tl.dot(body_x_tile, weight_tile, body_acc)
        tail_acc = tl.dot(tail_x_tile, weight_tile, tail_acc)
        body_x += bk
        tail_x += bk
        weight += bk * width
    tl.store(y + body_rows[:, None] * width + columns[None, :], body_acc)
    tl.store(y + tail_rows[:, None] * width + columns[None, :],
             tail_acc, mask=tail_rows[:, None] < m)


def launch(route, x, w, y):
    tail, bn, bk, waves = TILES[route]
    m = x.size(0)
    if not 65 <= m <= 64 + tail:
        raise ValueError(f"Unsupported M={m} for {route}")
    return head_twin_dot[(N // bn,)](
        x, w, y, m, tail, bn, bk, K, N,
        num_warps=waves, num_stages=2, matrix_instr_nonkdim=16,
    )


def routes(m):
    return tuple(name for name, tile in TILES.items() if 65 <= m <= 64 + tile[0])
