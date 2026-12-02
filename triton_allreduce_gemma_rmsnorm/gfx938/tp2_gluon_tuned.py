"""Shape-tuned exact TP2 AllReduce + Gemma RMSNorm + INT8 for gfx936."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from tp2_ar import fused_grid
from tp2_gluon import (
    GluonOneShotAllreduce, _fused_int8, _ftz, _onepack_sum, _save_partial, _dpp_wave_sum,
    _broadcast15, _dpp_row16_sum, _read_partials, _over_columns, _dpp_wave_max, _dpp_row16_max,
)


@gluon.jit
def _publish_wait(dst, src, generation, thread, WAVES: gl.constexpr):
    # Only CTA lane zero publishes. Its bounded acquire loop returns one on timeout.
    status, saved_exec, counter = gl.inline_asm_elementwise(
        """
        v_mov_b32 $0, 0
        v_cmp_eq_u32_e32 vcc, 0, $6
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 4f
        s_waitcnt vmcnt(0) lgkmcnt(0)
        global_store_dword $3, $5, off
        s_mov_b32 $2, 262144
    1:
        global_load_dword $0, $4, off glc
        s_waitcnt vmcnt(0)
        buffer_wbinvl1_vol
        v_cmp_eq_u32_e32 vcc, $5, $0
        s_cbranch_vccnz 2f
        s_sub_u32 $2, $2, 1
        s_cmp_lg_u32 $2, 0
        s_cbranch_scc1 1b
        v_mov_b32 $0, 1
        s_branch 4f
    2:
        v_mov_b32 $0, 0
    4:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,=&s,v,v,v,v,~{vcc},~{scc},~{memory}",
        [dst, src, generation, thread], (gl.uint32, gl.uint64, gl.uint32), is_pure=False, pack=1)
    matrix = gl.reshape(status, (WAVES, 64))
    lane_zero = gl.full((WAVES, 1), 0, gl.int32, matrix.type.layout)
    first = gl.reshape(gl.gather(matrix, lane_zero, axis=1), (WAVES,))
    only = gl.gather(first, gl.full((1,), 0, gl.int32, first.type.layout), axis=0)
    return gl.sum(only, axis=0)


@gluon.jit
def _add_ftz(x, y):
    # gfx936 flushes denormals for the AR add. Restore the JIT FP mode for RMSNorm.
    return gl.inline_asm_elementwise(
        """
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0
        s_nop 1
        v_add_f32 $0, $8, $16
        v_add_f32 $1, $9, $17
        v_add_f32 $2, $10, $18
        v_add_f32 $3, $11, $19
        v_add_f32 $4, $12, $20
        v_add_f32 $5, $13, $21
        v_add_f32 $6, $14, $22
        v_add_f32 $7, $15, $23
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3
        s_nop 1
        """,
        "=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v",
        [x, y], gl.float32, is_pure=True, pack=8)


@gluon.jit
def _finish_row(row, local, residual_ptr, remote, weight_ptr, q_ptr, scales_ptr, residual_out,
                epsilon, elements, packs, sums, maxima, WAVES: gl.constexpr, HW_FTZ: gl.constexpr):
    WIDTH: gl.constexpr = 5120
    matrix_layout: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [WAVES, 1], [1, 0])
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    lane = packs & 63
    use = elements < WIDTH
    index = row * WIDTH + elements
    local = local.to(gl.float32)
    peer = gl.load(remote + index, use, 0).to(gl.float32)
    old = gl.load(residual_ptr + index, use, 0).to(gl.float32)
    if HW_FTZ:
        ar = _add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    else:
        ar = _ftz(_ftz(local) + _ftz(peer)).to(gl.bfloat16).to(gl.float32)
    added = ar + old
    updated = added.to(gl.bfloat16)
    gl.store(residual_out + index, updated, use)
    squares = _onepack_sum(added * added, pack_layout)
    # Keep wave sums and maxima in separate LDS regions until all readers finish.
    _save_partial(_dpp_wave_sum(squares), sums)
    gl.barrier()
    ss = _broadcast15(_dpp_row16_sum(_read_partials(lane, sums)))
    rstd_pack = gl.div_rn(1.0, gl.sqrt(gl.div_rn(ss, WIDTH * 1.0) + epsilon))
    rstd = _over_columns(rstd_pack, matrix_layout, data_layout)
    w = gl.load(weight_ptr + elements, use, 0).to(gl.float32)
    norm = ((updated.to(gl.float32) * rstd) * (1.0 + w)).to(gl.bfloat16).to(gl.float32)
    abs_norm = gl.where(norm == norm, gl.abs(norm), 0.0)
    norms = gl.convert_layout(gl.reshape(abs_norm, (1024, 8)), matrix_layout, assert_trivial=True)
    localmax = gl.convert_layout(gl.max(norms, axis=1), pack_layout, assert_trivial=True)
    _save_partial(_dpp_wave_max(localmax), maxima)
    gl.barrier()
    top = gl.maximum(_broadcast15(_dpp_row16_max(_read_partials(lane, maxima))), 1e-10)
    gl.store(scales_ptr + row + gl.full((1024,), 0, gl.int32, pack_layout), gl.div_rn(top, 127.0), packs == 0)
    scaled = norm * _over_columns(gl.div_rn(127.0, top), matrix_layout, data_layout)
    q = gl.inline_asm_elementwise("v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32, is_pure=True, pack=1).to(gl.int8)
    gl.store(q_ptr + index, q, use)


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _fused_small(input_ptr, residual_ptr, weight_ptr, q_ptr, scales_ptr, residual_out,
                failed_ptr, stage_self, stage_peer, signal_self, signal_peer, rows, epsilon,
                SLOT_ELEMENTS: gl.constexpr, WAVES: gl.constexpr, SINGLE: gl.constexpr, HW_FTZ: gl.constexpr):
    WIDTH: gl.constexpr = 5120
    EPOCH_WIDTH: gl.constexpr = 128
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    packs = gl.arange(0, 1024, layout=pack_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sums = gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    maxima = gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    start_self = gl.cast(signal_self, gl.pointer_type(gl.uint32))
    start_peer = gl.cast(signal_peer, gl.pointer_type(gl.uint32))
    own_epoch = start_self + 512 + pid
    generation = gl.load(own_epoch, volatile=True) + 1
    slot = generation & 1
    staging = gl.cast(stage_self, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    staging = gl.multiple_of(staging, 16)
    remote = gl.cast(stage_peer, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    remote = gl.multiple_of(remote, 16)
    stage_columns = gl.arange(0, 8192, layout=data_layout)
    use = stage_columns < WIDTH
    if SINGLE:
        index = pid * WIDTH + stage_columns
        local = gl.load(input_ptr + index, use, 0)
        gl.store(staging + index, local, use)
    else:
        for row in range(pid, rows, grid):
            index = row * WIDTH + stage_columns
            value = gl.load(input_ptr + index, use, 0)
            gl.store(staging + index, value, use)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Match the gfx936 HIP system fence before publishing any CTA readiness.
    threads = gl.arange(0, 64 * WAVES, layout=pack_layout)
    gl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_wbinvl1_vol\n\tv_mov_b32 $0, $1",
        "=v,v,~{memory}", [threads], gl.int32, is_pure=False, pack=1)
    gl.barrier()
    failed = _publish_wait(start_peer + 2 * pid + slot, start_self + 2 * pid + slot,
                           generation, threads, WAVES)
    if failed == 0:
        gl.barrier()
        gl.store(own_epoch, generation)
        if SINGLE:
            _finish_row(pid, local, residual_ptr, remote, weight_ptr, q_ptr, scales_ptr,
                        residual_out, epsilon, stage_columns, packs, sums, maxima, WAVES, HW_FTZ)
        else:
            for row in range(pid, rows, grid):
                index = row * WIDTH + stage_columns
                local = gl.load(input_ptr + index, use, 0)
                _finish_row(row, local, residual_ptr, remote, weight_ptr, q_ptr, scales_ptr,
                            residual_out, epsilon, stage_columns, packs, sums, maxima, WAVES, HW_FTZ)
                if row + grid < rows:
                    gl.barrier()
    else:
        gl.store(failed_ptr + pid, 1)


def _route(rows):
    """Return grid size, waves, and whether to use the original JIT kernel."""
    if rows <= 80:
        return rows, 16 if rows <= 8 else 8, False
    if 129 <= rows <= 160:
        return 80, 8, False
    if rows > 2048:
        return min(rows, fused_grid(rows)), 16, True
    # Spread the rows evenly within the measured CTA cap.
    cap = 80 if 161 <= rows <= 256 else 64
    visits = (rows + cap - 1) // cap
    grid = (rows + visits - 1) // visits
    return grid, 16, False


class TunedGluonInt8(GluonOneShotAllreduce):
    """Exact gfx936 TP2 INT8 fusion with shape-dependent grid and wave count."""

    _int8_backend = "gluon_tuned"
    # One representative of each reachable JIT specialization, including the large-M kernel.
    _warmup_rows = (1, 9, 81, 129, 641, 2049)

    @staticmethod
    def _launch_config(rows):
        grid, waves, original = _route(rows)
        if original:
            return _fused_int8, grid, 16, ()
        return _fused_small, grid, waves, (waves, rows == grid, rows <= 640)
