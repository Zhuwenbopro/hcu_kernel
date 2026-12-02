"""Gluon INT8 AllReduce, residual add and Gemma RMSNorm for two gfx936 ranks."""

import ctypes

import torch
import torch.distributed as dist
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from tp2_ar import TunedOneShotAllreduce, fused_grid


@gluon.jit
def _ftz(value):
    bits = value.to(gl.uint32, bitcast=True)
    return gl.where((bits & 0x7fffffff) < 0x00800000, bits & 0x80000000, bits).to(gl.float32, bitcast=True)


@gluon.jit
def _onepack_sum(square, layout: gl.constexpr):
    even, odd = gl.split(gl.reshape(square, (1024, 4, 2)))
    c04, c26 = gl.split(gl.reshape(even, (1024, 2, 2)))
    c15, c37 = gl.split(gl.reshape(odd, (1024, 2, 2)))
    c0, c4 = gl.split(c04)
    c1, c5 = gl.split(c15)
    c2, c6 = gl.split(c26)
    c3, c7 = gl.split(c37)
    total = ((((((c0 + c1) + c2) + c3) + c4) + c5) + c6) + c7
    return gl.convert_layout(total, layout, assert_trivial=True)


@gluon.jit
def _dpp_wave_sum(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_add_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v", [x], gl.float32, is_pure=True, pack=1,
    )


@gluon.jit
def _dpp_row16_sum(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_add_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v", [x], gl.float32, is_pure=True, pack=1,
    )


@gluon.jit
def _dpp_wave_max(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_max_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v", [x], gl.float32, is_pure=True, pack=1,
    )


@gluon.jit
def _dpp_row16_max(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_max_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v", [x], gl.float32, is_pure=True, pack=1,
    )


@gluon.jit
def _save_partial(partial, scratch):
    by_wave = gl.reshape(partial, (16, 64))
    indices = gl.full((16, 1), 63, gl.int32, by_wave.type.layout)
    ends = gl.gather(by_wave, indices, axis=1)
    scratch.store(gl.reshape(ends, (16,)))


@gluon.jit
def _read_partials(lane, scratch):
    values = scratch.gather(gl.minimum(lane, 9), axis=0)
    return gl.where(lane < 10, values, 0.0)


@gluon.jit
def _broadcast15(x):
    result, spare = gl.inline_asm_elementwise(
        "v_readlane_b32 $1, $2, 15\n\tv_mov_b32 $0, $1",
        "=v,=&s,v", [x], (gl.float32, gl.int32), is_pure=True, pack=1,
    )
    return result


@gluon.jit
def _over_columns(x, matrix: gl.constexpr, data: gl.constexpr):
    x = gl.convert_layout(x, gl.SliceLayout(1, matrix), assert_trivial=True)
    x = gl.expand_dims(x, 1) + gl.full((1024, 8), 0.0, gl.float32, matrix)
    return gl.convert_layout(gl.reshape(x, (8192,)), data, assert_trivial=True)


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _fused_int8(input_ptr, residual_ptr, weight_ptr, q_ptr, scales_ptr, residual_out,
                failed_ptr, stage_self, stage_peer, signal_self, signal_peer, rows, epsilon,
                SLOT_ELEMENTS: gl.constexpr):
    WIDTH: gl.constexpr = 5120
    WAVES: gl.constexpr = 16
    EPOCH_WIDTH: gl.constexpr = 128
    POLL_LIMIT: gl.constexpr = 262144
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    matrix_layout: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [WAVES, 1], [1, 0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    # One thread holds eight adjacent BF16 values. Only ten waves contain row data.
    packs = gl.arange(0, 1024, layout=pack_layout)
    lane = packs & 63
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
    for row in range(pid, rows, grid):
        indices = row * WIDTH + stage_columns
        data = gl.load(input_ptr + indices, stage_columns < WIDTH, 0)
        gl.store(staging + indices, data, stage_columns < WIDTH)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Every wave completes its staging stores before lane zero publishes readiness.
    gl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, $1", "=v,v,~{memory}",
        [gl.arange(0, 64 * WAVES, layout=pack_layout)], gl.int32, is_pure=False, pack=1,
    )
    gl.barrier()
    gl.atomic_xchg(start_peer + 2 * pid + slot, generation, sem="release", scope="sys")
    flag = start_self + 2 * pid + slot
    ready = gl.atomic_cas(flag, generation, generation, sem="acquire", scope="sys")
    spins = 0
    while (ready != generation) & (spins < POLL_LIMIT):
        ready = gl.atomic_cas(flag, generation, generation, sem="acquire", scope="sys")
        spins += 1
    if ready == generation:
        gl.barrier()
        gl.store(own_epoch, generation)
        elements = gl.arange(0, 8192, layout=data_layout)
        use = elements < WIDTH
        for row in range(pid, rows, grid):
            index = row * WIDTH + elements
            local = gl.load(input_ptr + index, use, 0).to(gl.float32)
            peer = gl.load(remote + index, use, 0).to(gl.float32)
            old = gl.load(residual_ptr + index, use, 0).to(gl.float32)
            ar = _ftz(_ftz(local) + _ftz(peer)).to(gl.bfloat16).to(gl.float32)
            added = ar + old
            updated = gl.where(added == added, added.to(gl.bfloat16).to(gl.uint16, bitcast=True), 0x7fff).to(gl.uint16).to(gl.bfloat16, bitcast=True)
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
            q = gl.inline_asm_elementwise("v_rndne_f32 $0, $1", "=v,v",[scaled],gl.float32, is_pure=True, pack=1).to(gl.int8)
            gl.store(q_ptr + index, q, use)
            if row + grid < rows:
                gl.barrier()
    else:
        gl.store(failed_ptr + pid, 1)


class GluonOneShotAllreduce(TunedOneShotAllreduce):
    """TP2 gfx936 exact INT8 fusion with a standard 16-wave Gluon launch."""

    _int8_backend = "gluon"
    _warmup_rows = (1,)

    @staticmethod
    def _launch_config(rows):
        return _fused_int8, min(rows, fused_grid(rows)), 16, ()

    def __init__(self, group=None, device=None, max_size=4096 * 5120 * 2, *, library=None):
        super().__init__(group=group, device=device, max_size=max_size, library=library)
        self._slot_elements = ((max_size + 15) // 16) * 8
        try:
            limits = None
            error = None
            try:
                with torch.cuda.device(self.device):
                    if not self._osar.has_dual_staging:
                        raise RuntimeError("Gluon INT8 requires dual-slot HIP IPC staging")
                    self._gluon_failures = torch.zeros(self._block_cap, device=self.device, dtype=torch.int32)
                    limits = self._device_limits()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            reports = [None, None]
            dist.all_gather_object(reports, (error, limits), group=self.group)
            if any(report[0] for report in reports):
                raise RuntimeError(f"Gluon INT8 setup failed: {[report[0] for report in reports]}")
            self._gluon_limits = {
                dtype: min(report[1][dtype] for report in reports)
                for dtype in (torch.bfloat16, torch.float32)
            }
        except BaseException:
            self.close()
            raise

    def _device_limits(self):
        runtime = ctypes.CDLL("libamdhip64.so")
        occupancy = runtime.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor
        occupancy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                              ctypes.c_int, ctypes.c_size_t]
        occupancy.restype = ctypes.c_int
        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        sample = torch.empty((1, 5120), device=self.device, dtype=torch.bfloat16)
        outputs = (torch.empty_like(sample, dtype=torch.int8),
                   torch.empty((1, 1), device=self.device, dtype=torch.float32), sample)
        limits = {}
        for dtype in (torch.bfloat16, torch.float32):
            weight = torch.empty(5120, device=self.device, dtype=dtype)
            args = self._arguments(sample, sample, weight, 1e-6, outputs)
            resident_limits = []
            for rows in self._warmup_rows:
                kernel, _, waves, options = self._launch_config(rows)
                compiled = kernel.warmup(*args, *options, grid=(1,), num_warps=waves, enable_fp_fusion=False)
                compiled._init_handles()
                blocks = ctypes.c_int()
                rc = occupancy(ctypes.byref(blocks), ctypes.c_void_p(compiled.function),
                               waves * 64, compiled.metadata.shared)
                if rc or blocks.value < 1:
                    raise RuntimeError(f"Gluon INT8 occupancy query failed, HIP status {rc}")
                resident_limits.append(blocks.value * cu_count)
            limits[dtype] = min(resident_limits)
        return limits

    def _arguments(self, inp, residual, weight, eps, outputs):
        return (inp, residual, weight, *outputs, self._gluon_failures, *self._ipc_buffers,
                inp.shape[0], float(eps), self._slot_elements)

    def fused_int8(self, inp, residual, weight, eps, *, fast=False):
        """Return INT8 activations, FP32 scales and the updated BF16 residual."""
        if type(fast) is not bool:
            raise TypeError("fast must be a bool")
        if fast:
            raise ValueError("Gluon INT8 supports exact mode. Use TunedOneShotAllreduce for fast mode.")
        self._check_fused_args(inp, residual, weight, None)
        rows = inp.shape[0]
        kernel, grid, waves, options = self._launch_config(rows)
        limit = self._gluon_limits[weight.dtype]
        if grid > limit:
            raise RuntimeError(f"Gluon INT8 needs {grid} resident CTAs, but the group supports {limit}")
        with torch.cuda.device(self.device):
            outputs = (torch.empty_like(inp, dtype=torch.int8),
                       torch.empty((rows, 1), device=self.device, dtype=torch.float32),
                       torch.empty_like(residual))
            kernel[(grid,)](*self._arguments(inp, residual, weight, eps, outputs), *options,
                            num_warps=waves, enable_fp_fusion=False)
        return outputs

    def check_int8_status(self):
        """Synchronize the submission stream and surface a peer timeout outside graph capture."""
        if bool(self._gluon_failures.any().item()):
            raise RuntimeError("Gluon INT8 peer readiness timed out. Recreate the communicator.")
