"""Independent gfx936 experiment for the Qwen TP2 GDN linear VERIFY4 path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(
    Q, K, V, A, B, LOG_A, DT_BIAS, STATE, STATE_ROWS, SCRATCH, SCRATCH_ROWS,
    CU, OUT, INV_Q, INV_K, BETA,
    q_stride, k_stride, v_stride, a_stride, b_stride,
    scale, softplus_beta, softplus_threshold, beta_scale,
    V_HEADS: tl.constexpr, Q_HEADS: tl.constexpr, DIM: tl.constexpr,
    TILE_VALUE: tl.constexpr, STEPS: tl.constexpr,
    USE_INV: tl.constexpr, USE_BETA: tl.constexpr,
):
    # Each program keeps one value fragment of one head's recurrent matrix live.
    req_head = tl.program_id(2)
    request = req_head // V_HEADS
    hv = req_head % V_HEADS
    h = hv // (V_HEADS // Q_HEADS)
    col = tl.arange(0, DIM)
    row = tl.program_id(1) * TILE_VALUE + tl.arange(0, TILE_VALUE)
    state_offset = hv * DIM * DIM + row[None, :] * DIM + col[:, None]
    matrix = tl.full((DIM, TILE_VALUE), 0, tl.float32)
    slot = tl.load(STATE_ROWS + request)
    if slot >= 0:
        matrix += tl.load(STATE + slot.to(tl.int64) * (V_HEADS * DIM * DIM) + state_offset)
    scratch_slot = tl.load(SCRATCH_ROWS + request)
    first = tl.load(CU + request).to(tl.int64)
    end = tl.load(CU + request + 1).to(tl.int64)
    amplitude = tl.exp(tl.load(LOG_A + hv).to(tl.float32))
    dt = tl.load(DT_BIAS + hv).to(tl.float32)
    for step in range(end - first):
        token = first + step
        gate_in = tl.load(A + token * a_stride + hv).to(tl.float32) + dt
        scaled_gate_in = softplus_beta * gate_in
        softplus = tl.where(
            scaled_gate_in <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(scaled_gate_in)),
            gate_in,
        )
        decay = tl.exp(-amplitude * softplus)
        if USE_BETA:
            beta = tl.load(BETA + token * V_HEADS + hv)
        else:
            b_in = tl.load(B + token * b_stride + hv).to(tl.float32)
            beta = beta_scale * (1.0 / (1.0 + tl.exp(-b_in)))
        raw_k = tl.load(K + token * k_stride + h * DIM + col).to(tl.float32)
        if USE_INV:
            ik = tl.load(INV_K + token * Q_HEADS + h)
        else:
            ik = tl.rsqrt(tl.sum(raw_k * raw_k) + 1.0e-6)
        key = raw_k * ik
        value = tl.load(V + token * v_stride + hv * DIM + row).to(tl.float32)
        matrix *= decay
        error = (value - tl.sum(matrix * key[:, None], 0)) * beta
        matrix += key[:, None] * error[None, :]
        raw_q = tl.load(Q + token * q_stride + h * DIM + col).to(tl.float32)
        if USE_INV:
            iq = tl.load(INV_Q + token * Q_HEADS + h)
        else:
            iq = tl.rsqrt(tl.sum(raw_q * raw_q) + 1.0e-6)
        query = raw_q * iq
        query *= scale
        result = tl.sum(matrix * query[:, None], 0)
        tl.store(OUT + token * (V_HEADS * DIM) + hv * DIM + row, result)
        if scratch_slot >= 0:
            entry = scratch_slot.to(tl.int64) * STEPS + step
            tl.store(SCRATCH + entry * (V_HEADS * DIM * DIM) + state_offset, matrix)


def update(
    *, A_log, a, dt_bias, softplus_beta, softplus_threshold, q, k, v, b,
    initial_state_source, initial_state_indices, cu_seqlens,
    intermediate_states_buffer, intermediate_state_indices,
    use_qk_l2norm_in_kernel, disable_state_update, cache_steps,
    scale=None, beta_scale=1.0, is_kda=False, lower_bound=None,
    retrieve_parent_token=None, inv_q=None, inv_k=None, beta=None,
):
    """Packed four-token, top-k=1; no write-back into the live SSM state.

    Each non-padding row covers at most four tokens in cu_seqlens. The two
    independent index tensors address the live SSM and candidate SSM pools.
    Their negative entries use zero initial state or suppress snapshot writes,
    respectively, matching Triton's semantics. All four real candidates are
    materialized. beta, if supplied, is the final scaled sigmoid in FP32.
    """
    if is_kda or retrieve_parent_token is not None or lower_bound is not None:
        raise ValueError("VERIFY4 prototype supports linear GDN sequences")
    if not use_qk_l2norm_in_kernel or not disable_state_update or cache_steps != 4:
        raise ValueError("VERIFY4 requires Q/K L2 norm, four steps and deferred commit")
    batch, tokens, heads, dim = q.shape
    value_heads = v.shape[-2]
    if ((batch, heads, value_heads, dim) != (1, 8, 24, 128)
            or k.shape != q.shape or v.shape != (1, tokens, 24, 128)):
        raise ValueError("expected local Qwen TP2 head shapes [8,128]/[24,128]")
    if any(t.dtype != torch.bfloat16 or t.stride(-1) != 1 or t.stride(-2) != dim
           for t in (q, k, v)):
        raise ValueError("expected BF16 vectors with packed head dimensions")
    for tensor in (a, b):
        if tensor.shape not in ((tokens, value_heads), (1, tokens, value_heads)) or tensor.stride(-1) != 1:
            raise ValueError("expected one contiguous gate vector per token")
    state, scratch = initial_state_source, intermediate_states_buffer
    if (state.shape[1:] != (value_heads, dim, dim)
            or scratch.shape[1:] != (4, value_heads, dim, dim)
            or not all(t.is_contiguous() and t.dtype == torch.float32 for t in (state, scratch))):
        raise ValueError("expected contiguous float32 SSM state and candidate snapshots")
    if (A_log.shape != (value_heads,) or dt_bias.shape != (value_heads,)
            or A_log.stride(0) != 1 or dt_bias.stride(0) != 1):
        raise ValueError("expected per-value-head contiguous decay parameters")
    nreq = cu_seqlens.numel() - 1
    if (initial_state_indices.shape != (nreq,) or intermediate_state_indices.shape != (nreq,)
            or any(t.ndim != 1 or not t.is_contiguous() or t.dtype not in (torch.int32, torch.int64)
                   for t in (initial_state_indices, intermediate_state_indices, cu_seqlens))):
        raise ValueError("expected contiguous, packed-sequence metadata")
    if (inv_q is None) != (inv_k is None):
        raise ValueError("inv_q and inv_k must be supplied together")
    for tensor, width in ((inv_q, heads), (inv_k, heads), (beta, value_heads)):
        if tensor is not None and (tensor.shape != (tokens, width) or tensor.dtype != torch.float32
                                   or not tensor.is_contiguous()):
            raise ValueError("expected contiguous FP32 per-token/per-head values")
    output = q.new_empty(v.shape)
    if nreq:
        _update[(1, dim // 32, nreq * value_heads)](
            q, k, v, a, b, A_log, dt_bias, state, initial_state_indices,
            scratch, intermediate_state_indices, cu_seqlens, output, inv_q, inv_k, beta,
            q.stride(1), k.stride(1), v.stride(1), a.stride(-2), b.stride(-2),
            dim ** -0.5 if scale is None else scale,
            softplus_beta, softplus_threshold, beta_scale,
            value_heads, heads, dim, 32, 4, inv_q is not None, beta is not None,
            num_warps=1, num_stages=3,
        )
    return output


