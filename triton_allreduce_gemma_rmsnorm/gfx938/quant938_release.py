"""Fused two-rank BF16 AllReduce, Gemma RMSNorm, and per-row INT8/E4M3FN for gfx938."""

import ctypes
import torch

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from tp2_gluon import (
    GluonOneShotAllreduce, _onepack_sum, _save_partial, _dpp_wave_sum,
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
    # gfx938 flushes denormals for the AR add. Restore the JIT FP mode for RMSNorm.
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
def _e4m3x4(x):
    return gl.inline_asm_elementwise(
        "v_cvt_pk_fp8_f32 $0, $1, $2, 0\n\tv_cvt_pk_fp8_f32 $0, $3, $4, $0 op_sel:[0,0,0,1]",
        "=&v,v,v,v,v", [x], gl.uint8, is_pure=True, pack=4)


@gluon.jit
def _bf16_canonical(value):
    bits = value.to(gl.bfloat16).to(gl.uint16, bitcast=True)
    return gl.where(value == value, bits, 0x7fff).to(gl.uint16).to(gl.bfloat16, bitcast=True)


@gluon.jit
def _pack_fp32_pairs(value):
    even, odd = gl.split(gl.reshape(value.to(gl.uint32, bitcast=True), (4096, 2)))
    return even.to(gl.uint64) | (odd.to(gl.uint64) << 32)


@gluon.jit
def _packed_add_ftz(x, y):
    a = _pack_fp32_pairs(x)
    b = _pack_fp32_pairs(y)
    z = gl.inline_asm_elementwise(
        """
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0
        s_nop 1
        v_pk_add_f32 $0, $4, $8
        v_pk_add_f32 $1, $5, $9
        v_pk_add_f32 $2, $6, $10
        v_pk_add_f32 $3, $7, $11
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3
        s_nop 1
        """, "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v", [a,b], gl.uint64, is_pure=True, pack=4)
    lo = z.to(gl.uint32).to(gl.float32,bitcast=True)
    hi = (z >> 32).to(gl.uint32).to(gl.float32,bitcast=True)
    return gl.convert_layout(gl.reshape(gl.join(lo,hi),(8192,)),x.type.layout,assert_trivial=True)


@gluon.jit
def _finish_row(row, local, residual_ptr, remote, weight_ptr, cached_weight, q_ptr, scales_ptr, residual_out,
                epsilon, elements, packs, sums, maxima, WAVES: gl.constexpr, FP8: gl.constexpr, CACHE_W: gl.constexpr, PACKED: gl.constexpr, DIRECT_MAX: gl.constexpr):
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
    if PACKED:
        ar = _packed_add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    else:
        ar = _add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    added = ar + old
    updated = _bf16_canonical(added)
    gl.store(residual_out + index, updated, use)
    squares = _onepack_sum(added * added, pack_layout)
    # Keep wave sums and maxima in separate LDS regions until all readers finish.
    _save_partial(_dpp_wave_sum(squares), sums)
    gl.barrier()
    ss = _broadcast15(_dpp_row16_sum(_read_partials(lane, sums)))
    rstd_pack = gl.div_rn(1.0, gl.sqrt(gl.div_rn(ss, WIDTH * 1.0) + epsilon))
    rstd = _over_columns(rstd_pack, matrix_layout, data_layout)
    if CACHE_W:
        w = cached_weight.to(gl.float32)
    else:
        w = gl.load(weight_ptr + elements, use, 0).to(gl.float32)
    value = (updated.to(gl.float32) * rstd) * (1.0 + w)
    if FP8:
        norm = _bf16_canonical(value).to(gl.float32)
    else:
        norm = value.to(gl.bfloat16).to(gl.float32)
    abs_norm = gl.where(norm == norm, gl.abs(norm), 0.0)
    if DIRECT_MAX:
        peak = gl.max(abs_norm, axis=0)
        if FP8:
            scale = gl.div_rn(peak, 448.0)
            inv = gl.where(peak == 0.0, 0.0, gl.div_rn(448.0, peak))
            q = _e4m3x4(norm * inv)
        else:
            top = gl.maximum(peak, 1e-10)
            scale = gl.div_rn(top, 127.0)
            scaled = norm * gl.div_rn(127.0, top)
            q = gl.inline_asm_elementwise("v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32,
                                          is_pure=True, pack=1).to(gl.int8)
        gl.store(scales_ptr + row, scale)
    else:
        norms = gl.convert_layout(gl.reshape(abs_norm, (1024, 8)), matrix_layout, assert_trivial=True)
        localmax = gl.convert_layout(gl.max(norms, axis=1), pack_layout, assert_trivial=True)
        _save_partial(_dpp_wave_max(localmax), maxima)
        gl.barrier()
        peak = _broadcast15(_dpp_row16_max(_read_partials(lane, maxima)))
        if FP8:
            scale = gl.div_rn(peak, 448.0)
            inv = gl.where(peak == 0.0, 0.0, gl.div_rn(448.0, peak))
            q = _e4m3x4(norm * _over_columns(inv, matrix_layout, data_layout))
        else:
            top = gl.maximum(peak, 1e-10)
            scale = gl.div_rn(top, 127.0)
            scaled = norm * _over_columns(gl.div_rn(127.0, top), matrix_layout, data_layout)
            q = gl.inline_asm_elementwise("v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32,
                                          is_pure=True, pack=1).to(gl.int8)
        gl.store(scales_ptr + row + gl.full((1024,), 0, gl.int32, pack_layout), scale, packs == 0)
    gl.store(q_ptr + index, q, use)


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _fused_gfx938(input_ptr, residual_ptr, weight_ptr, q_ptr, scales_ptr, residual_out,
                failed_ptr, stage_self, stage_peer, signal_self, signal_peer, rows, epsilon,
                SLOT_ELEMENTS: gl.constexpr, WAVES: gl.constexpr, SINGLE: gl.constexpr, FP8: gl.constexpr, CACHE_W: gl.constexpr, FIRST: gl.constexpr, PACKED: gl.constexpr, DIRECT_MAX: gl.constexpr):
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
    if SINGLE or FIRST:
        index = pid * WIDTH + stage_columns
        local = gl.load(input_ptr + index, use, 0)
        gl.store(staging + index, local, use)
    if not SINGLE:
        start = (pid + grid) if FIRST else pid
        for row in range(start, rows, grid):
            index = row * WIDTH + stage_columns
            value = gl.load(input_ptr + index, use, 0)
            gl.store(staging + index, value, use)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Match the gfx938 HIP system fence before publishing any CTA readiness.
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
        if CACHE_W:
            cached_weight = gl.load(weight_ptr + stage_columns, use, 0)
        else:
            cached_weight = gl.full((8192,), 0, gl.bfloat16, data_layout)
        if SINGLE:
            _finish_row(pid, local, residual_ptr, remote, weight_ptr, cached_weight, q_ptr, scales_ptr,
                        residual_out, epsilon, stage_columns, packs, sums, maxima, WAVES, FP8, CACHE_W, PACKED, DIRECT_MAX)
        else:
            for row in range(pid, rows, grid):
                index = row * WIDTH + stage_columns
                if FIRST:
                    if row == pid:
                        value = local
                    else:
                        value = gl.load(input_ptr + index, use, 0)
                else:
                    value = gl.load(input_ptr + index, use, 0)
                _finish_row(row, value, residual_ptr, remote, weight_ptr, cached_weight, q_ptr, scales_ptr,
                            residual_out, epsilon, stage_columns, packs, sums, maxima, WAVES, FP8, CACHE_W, PACKED, DIRECT_MAX)
                if row + grid < rows:
                    gl.barrier()
    else:
        gl.store(failed_ptr + pid, 1)




def configuration(rows, fp8):
    """Grid, wave64 count, packed add, cached weight, retained first row, native max reduction."""
    if rows <= 8:
        return rows, 16, True, True, True, False
    if rows <= 80 or 129 <= rows <= 144:
        return min(rows, 80), 8, True, True, True, True
    visits = (rows + 63) // 64
    grid = (rows + visits - 1) // visits
    if rows <= 1024:
        return grid, 16, True, True, True, False
    if fp8 and rows > 2048:
        return grid, 16, False, False, False, False
    return grid, 16, True, True, True, True



def occupancy(compiled, device, waves):
    compiled._init_handles()
    fn = ctypes.CDLL("libamdhip64.so").hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
    fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    blocks = ctypes.c_int()
    status = fn(ctypes.byref(blocks), ctypes.c_void_p(compiled.function), waves * 64, compiled.metadata.shared)
    if status or blocks.value < 1:
        raise RuntimeError(f"gfx938 occupancy query failed with status {status}")
    return blocks.value * torch.cuda.get_device_properties(device).multi_processor_count


class Gfx938QuantAllreduce(GluonOneShotAllreduce):
    """TP2 gfx938. All ranks call the same mode and shape on one ordered stream."""
    _int8_backend = "gfx938_quant"

    def _device_limits(self):
        x = torch.empty((1, 5120), device=self.device, dtype=torch.bfloat16)
        scale = torch.empty((1, 1), device=self.device, dtype=torch.float32)
        limits = {}
        for dtype in (torch.bfloat16, torch.float32):
            w = torch.empty(5120, device=self.device, dtype=dtype)
            caps = []
            for fp8 in (False, True):
                q = torch.empty_like(x, dtype=torch.uint8 if fp8 else torch.int8)
                args = self._arguments(x, x, w, 1e-6, (q, scale, x))
                specs = set()
                for m in range(1, 8193):
                    grid, waves, packed, cache_w, first, direct_max = configuration(m, fp8)
                    specs.add((waves, grid == m, fp8, cache_w, first, packed, direct_max))
                for options in sorted(specs):
                    waves = options[0]
                    binary = _fused_gfx938.warmup(*args, *options, grid=(1,), num_warps=waves, enable_fp_fusion=False)
                    caps.append(occupancy(binary, self.device, waves))
            limits[dtype] = min(caps)
        return limits

    def _quant(self, x, residual, weight, eps, fp8):
        self._check_fused_args(x, residual, weight, None)
        m = x.shape[0]
        grid, waves, packed, cache_w, first, direct_max = configuration(m, fp8)
        if grid > self._gluon_limits[weight.dtype]:
            raise RuntimeError("selected grid exceeds the two-rank residency limit")
        with torch.cuda.device(self.device):
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn if fp8 else torch.int8)
            scale = torch.empty((m, 1), device=self.device, dtype=torch.float32)
            updated = torch.empty_like(residual)
            out_q = q.view(torch.uint8) if fp8 else q
            args = self._arguments(x, residual, weight, eps, (out_q, scale, updated))
            _fused_gfx938[(grid,)](*args, waves, grid == m, fp8, cache_w, first, packed, direct_max,
                                  num_warps=waves, enable_fp_fusion=False)
            return q, scale, updated

    def fused_int8(self, inp, residual, weight, eps, *, fast=False):
        if type(fast) is not bool:
            raise TypeError("fast must be a bool")
        if fast:
            raise ValueError("the gfx938 Gluon INT8 path uses exact quantization")
        return self._quant(inp, residual, weight, eps, False)

    def check_quant_status(self):
        """Check the shared timeout latch after eager work or final Graph replay."""
        self.check_int8_status()

    def fused_fp8(self, inp, residual, weight, eps):
        return self._quant(inp, residual, weight, eps, True)
