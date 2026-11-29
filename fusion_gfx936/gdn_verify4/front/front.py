"""Experimental Qwen TP2 VERIFY4 front end. The producer writes dense Q/K/V."""
import os

import torch
import triton
import triton.language as tl


STEPS = 4
HEAD = 128
Q_HEADS = 8
V_HEADS = 24
QWIDTH = Q_HEADS * HEAD
VWIDTH = V_HEADS * HEAD
WIDTH = 2 * QWIDTH + VWIDTH

# Read once before graph capture. Non-norm variants keep their original two waves.
NORM_WARPS = int(os.environ.get("VERIFY4_FRONT_NORM_WARPS", "2"))
if NORM_WARPS not in (1, 2):
    raise ValueError("VERIFY4_FRONT_NORM_WARPS must be 1 or 2")


@triton.jit
def _reference_norm(v):
    # AITER's aligned BF16 load gives two adjacent channels per wave64 lane.
    # gfx936 reduces a wave with DPP row_shr 8/4/2/1, then combines 16-lane rows.
    sq = v * v
    pairs = tl.sum(tl.reshape(sq, (64, 2)), axis=1)
    sums8 = tl.sum(tl.reshape(pairs, (4, 2, 8)), axis=1)
    sums4 = tl.sum(tl.reshape(sums8, (4, 2, 4)), axis=1)
    sums2 = tl.sum(tl.reshape(sums4, (4, 2, 2)), axis=1)
    rows = tl.sum(tl.reshape(sums2, (4, 2)), axis=1)
    halves = tl.sum(tl.reshape(rows, (2, 2)), axis=1)
    total = tl.sum(halves, axis=0)
    return tl.rsqrt(total + 1e-6)


@triton.jit
def _front(
    qkvz, ba, state, windows, weight, slots, window_slots, dst, z, b, a,
    inv_q, inv_k, beta_out,
    qkvz_s0: tl.constexpr, ba_s0: tl.constexpr,
    s0: tl.constexpr, s1: tl.constexpr, s2: tl.constexpr,
    m0: tl.constexpr, m1: tl.constexpr, m2: tl.constexpr, m3: tl.constexpr,
    ROWS: tl.constexpr, Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, TILE: tl.constexpr, WITH_NORM: tl.constexpr,
    WITH_BETA: tl.constexpr,
):
    request = tl.program_id(0)
    tile = tl.program_id(1)
    channel_start = tile * TILE
    lanes = tl.arange(0, TILE)
    c = channel_start + lanes
    first_row = request * 4

    if channel_start < V:
        for step in tl.static_range(4):
            row = first_row + step
            proj_z = tl.load(qkvz + row * qkvz_s0 + D + c)
            tl.store(z + row * V + c, proj_z)
    if channel_start == 0:
        for step in tl.static_range(4):
            row = first_row + step
            gate_b = tl.load(ba + row * ba_s0 + lanes, lanes < H, other=0)
            gate_a = tl.load(ba + row * ba_s0 + H + lanes, lanes < H, other=0)
            tl.store(b + row * H + lanes, gate_b, lanes < H)
            tl.store(a + row * H + lanes, gate_a, lanes < H)
            if WITH_BETA:
                beta = 1.0 / (1.0 + tl.exp(-gate_b.to(tl.float32)))
                tl.store(beta_out + row * H + lanes, beta, lanes < H)

    slot = tl.load(slots + request).to(tl.int64)
    if slot < 0:
        # Legacy conv outputs are unspecified for a padded request.
        return
    snapshot = tl.load(window_slots + request).to(tl.int64)
    s = state + slot * s0 + c * s1
    m = windows + snapshot * m0 + c * m2
    h0 = tl.load(s)
    h1 = tl.load(s + s2)
    h2 = tl.load(s + 2 * s2)
    w = weight + c * 4
    w0 = tl.load(w)
    w1 = tl.load(w + 1)
    w2 = tl.load(w + 2)
    w3 = tl.load(w + 3)

    offset = tl.where(channel_start < Q, 0, tl.where(channel_start < 2 * Q, Q, 2 * Q))
    pitch = tl.where(channel_start < 2 * Q, Q, V)
    out = dst + offset * ROWS + c - offset
    for step in tl.static_range(4):
        row = first_row + step
        current = tl.load(qkvz + row * qkvz_s0 + c)
        acc = tl.zeros((TILE,), dtype=tl.float32)
        acc += h0 * w0
        acc += h1 * w1
        acc += h2 * w2
        acc += current * w3
        # Rounding here matches the baseline's conv store followed by a BF16 Q/K load.
        value = (acc / (1 + tl.exp(-acc))).to(tl.bfloat16)
        tl.store(out + row * pitch, value)
        if WITH_NORM:
            if channel_start < 2 * Q:
                fv = value.to(tl.float32)
                inv = _reference_norm(fv)
                if channel_start < Q:
                    tl.store(inv_q + row * (Q // TILE) + tile, inv)
                else:
                    tl.store(inv_k + row * (Q // TILE) + tile - Q // TILE, inv)
        # Scratch and live histories use independent slot maps.
        if snapshot >= 0:
            tl.store(m + step * m1, h1)
            tl.store(m + step * m1 + m3, h2)
            tl.store(m + step * m1 + 2 * m3, current)
        h0, h1, h2 = h1, h2, current

    tl.store(s, h0)
    tl.store(s + s2, h1)
    tl.store(s + 2 * s2, h2)


def launch(qkvz, ba, state, windows, weight, slots, window_slots, *, with_norm=False, with_beta=False):
    """Match verify4_kernel.launch's first six outputs; append inv_q, inv_k and beta.

    Missing optional outputs are None. Inverse norms are [rows, 8] FP32, beta is
    [rows, 24] FP32. Supports independent per-request live and snapshot slots.
    The caller supplies dense snapshot storage, without overlapping step/window
    strides. Each valid row has four positions and no draft-tree branching.
    """
    rows = qkvz.shape[0]
    assert qkvz.shape == (rows, WIDTH + VWIDTH) and rows == STEPS * slots.numel()
    assert ba.shape == (rows, 2 * V_HEADS) and window_slots.shape == slots.shape
    assert state.shape[1:] == (WIDTH, 3) and windows.shape[1:] == (STEPS, WIDTH, 3)
    assert windows.stride(1) != windows.stride(3)
    assert weight.shape == (WIDTH, 4) and weight.is_contiguous()
    assert qkvz.stride(-1) == ba.stride(-1) == 1
    assert slots.is_contiguous() and window_slots.is_contiguous()
    assert qkvz.dtype == ba.dtype == state.dtype == windows.dtype == weight.dtype == torch.bfloat16

    values = qkvz.new_empty(rows * WIDTH)
    z = qkvz.new_empty((rows, V_HEADS, HEAD))
    b = ba.new_empty((rows, V_HEADS))
    a = ba.new_empty((rows, V_HEADS))
    inv_q = qkvz.new_empty((rows, Q_HEADS), dtype=torch.float32) if with_norm else None
    inv_k = qkvz.new_empty((rows, Q_HEADS), dtype=torch.float32) if with_norm else None
    beta = ba.new_empty((rows, V_HEADS), dtype=torch.float32) if with_beta else None

    _front[(rows // STEPS, WIDTH // HEAD)](
        qkvz, ba, state, windows, weight, slots, window_slots, values, z, b, a,
        inv_q, inv_k, beta, qkvz.stride(0), ba.stride(0), *state.stride(), *windows.stride(),
        rows, QWIDTH, VWIDTH, V_HEADS, WIDTH, HEAD, with_norm, with_beta,
        num_warps=(NORM_WARPS if with_norm else 2), num_stages=2,
    )
    q, k, v = values.split((rows * QWIDTH, rows * QWIDTH, rows * VWIDTH))
    return (q.view(1, rows, Q_HEADS, HEAD), k.view(1, rows, Q_HEADS, HEAD),
            v.view(1, rows, V_HEADS, HEAD), z, b, a, inv_q, inv_k, beta)
