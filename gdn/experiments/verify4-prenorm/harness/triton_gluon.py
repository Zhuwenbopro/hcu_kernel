"""Explicit wave64 layouts for exact GDN VERIFY4 reductions."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def _sum_xor(groups):
    result, addr, shuffled, other = gl.inline_asm_elementwise(
        """
        v_mov_b32_e32 $0, $4
        v_mbcnt_lo_u32_b32 $1, -1, 0
        v_mbcnt_hi_u32_b32 $1, -1, $1
        v_lshlrev_b32_e32 $1, 2, $1
        v_xor_b32_e32 $2, 64, $1
        ds_bpermute_b32 $3, $2, $0
        s_waitcnt lgkmcnt(0)
        v_add_f32_e32 $0, $0, $3
        v_xor_b32_e32 $2, 32, $1
        ds_bpermute_b32 $3, $2, $0
        s_waitcnt lgkmcnt(0)
        v_add_f32_e32 $0, $0, $3
        v_xor_b32_e32 $2, 16, $1
        ds_bpermute_b32 $3, $2, $0
        s_waitcnt lgkmcnt(0)
        v_add_f32_e32 $0, $0, $3
        v_xor_b32_e32 $2, 8, $1
        ds_bpermute_b32 $3, $2, $0
        s_waitcnt lgkmcnt(0)
        v_add_f32_e32 $0, $0, $3
        v_xor_b32_e32 $2, 4, $1
        ds_bpermute_b32 $3, $2, $0
        s_waitcnt lgkmcnt(0)
        v_add_f32_e32 $0, $0, $3
        """, "=&v,=&v,=&v,=&v,v", [groups],
        dtype=(gl.float32, gl.int32, gl.int32, gl.float32), is_pure=True, pack=1,
    )
    return result

@gluon.jit
def _dot(state, vector, ROWS: gl.constexpr, WAVES: gl.constexpr, EXACT: gl.constexpr):
    registers = gl.reshape(state * vector[None, :], (ROWS, 32, 2, 2))
    even, odd = gl.split(registers)
    a, c = gl.split(even)
    b, d = gl.split(odd)
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [WAVES, 1], [1, 0])
    partials = gl.convert_layout(((a+b)+c)+d, pair_layout)
    if EXACT:
        summed = _sum_xor(partials)
        index = gl.full((ROWS, 1), 0, gl.int32, pair_layout)
        return gl.reshape(gl.gather(summed, index, 1), (ROWS,))
    return gl.sum(partials, 1)

@gluon.jit
def verify(Q, K, V, Beta, Gamma, Live, Slots, Deltas, Output,
           CAP: gl.constexpr, ROWS: gl.constexpr, WAVES: gl.constexpr,
           EXACT: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [WAVES, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, layout)
    req = gl.program_id(2)
    head = gl.program_id(1)
    khead = head // 3
    slot = gl.load(Slots + req).to(gl.int64)
    if slot < 0 or slot >= CAP:
        return
    r = gl.program_id(0) * ROWS + gl.arange(0, ROWS, layout=row_layout)
    c = gl.arange(0, 128, layout=col_layout)
    idx = head * 128 * 128 + r[:, None] * 128 + c[None, :]
    state = gl.load(Live + slot * (24 * 128 * 128) + idx)
    for step in range(4):
        t = req * 4 + step
        gamma = gl.load(Gamma + t * 24 + head)
        beta = gl.load(Beta + t * 24 + head)
        qk_addr = (t * 8 + khead) * 128 + c
        k = gl.load(K + qk_addr)
        q = gl.load(Q + qk_addr)
        vaddr = (t * 24 + head) * 128 + r
        v = gl.load(V + vaddr).to(gl.float32)
        state = state * gamma
        pred = gl.convert_layout(_dot(state, k, ROWS, WAVES, EXACT), row_layout)
        delta = (v - pred) * beta
        state = gl.fma(k[None, :], delta[:, None], state)
        gl.store(Deltas + vaddr, delta)
        out = gl.convert_layout(_dot(state, q, ROWS, WAVES, EXACT), row_layout)
        gl.store(Output + vaddr, out)
