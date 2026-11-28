; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.a48x64_m_coalesced,#alloc,#execinstr
.protected a48x64_m_coalesced
.globl a48x64_m_coalesced
.p2align 8
.type a48x64_m_coalesced,@function
a48x64_m_coalesced:
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
v_and_b32_e32 v32, 63, v0
v_lshlrev_b32_e32 v32, 4, v32
v_lshrrev_b32_e32 v33, 6, v0
v_lshlrev_b32_e32 v35, 4, v0
v_lshlrev_b32_e32 v36, 10, v33
GEMM_WAIT_LGKM 0
s_mov_b32 s16, 64
s_mov_b32 s17, 458752
s_mul_i32 s22, s6, 48
s_lshl_b32 s23, s7, 8
s_lshl_b32 s20, s7, 12
s_mul_i32 s21, s6, 3072
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v34, 10, v33
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v34, v34, v32
v_add_u32_e32 v35, s20, v35
v_lshrrev_b32_e32 v37, 6, v35
v_lshrrev_b32_e32 v38, 1, v37
v_lshrrev_b32_e32 v42, 4, v35
v_xor_b32_e32 v38, v38, v42
v_and_b32_e32 v38, 3, v38
v_lshlrev_b32_e32 v38, 4, v38
v_mul_u32_u24_e32 v37, 5120, v37
v_add_u32_e32 v35, v37, v38
v_lshrrev_b32_e32 v39, 1, v0
v_lshrrev_b32_e32 v42, 4, v0
v_xor_b32_e32 v39, v39, v42
v_and_b32_e32 v39, 3, v39
v_lshlrev_b32_e32 v39, 4, v39
v_and_b32_e32 v42, 15, v0
v_lshlrev_b32_e32 v42, 6, v42
v_or_b32_e32 v39, v39, v42
v_readfirstlane_b32 s25, v33
v_mov_b32_e32 v43, s11
v_readfirstlane_b32 s26, v36
s_mov_b32 s27, 327680
s_mov_b32 s28, 655360
s_mov_b32 s29, 983040
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[12:15], v34, s[10:11], 0
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_0_0
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v35, s[0:3], 0
.L_copy_skip_0_0:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v35, s19, v35
v_mov_b32_e32 v0, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0
v_mov_b32_e32 v3, 0
v_mov_b32_e32 v4, 0
v_mov_b32_e32 v5, 0
v_mov_b32_e32 v6, 0
v_mov_b32_e32 v7, 0
v_mov_b32_e32 v8, 0
v_mov_b32_e32 v9, 0
v_mov_b32_e32 v10, 0
v_mov_b32_e32 v11, 0
s_mov_b32 s24, 40
.p2align 5
.L_pair:
GEMM_WAIT_VM 0
; Prefetch the next W into private VGPRs before the current X LDS sync.
GEMM_W_GLOBAL_SADDR_TO_REG v[16:19], v34, s[10:11], 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
; issue private and shared stage to slot1
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_1_0
s_add_u32 m0, s26, 3072
GEMM_X_GLOBAL_TO_LDS v35, s[0:3], 0
.L_copy_skip_1_0:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v35, s19, v35
v_add_u32_e32 v41, 0, v39
GEMM_LDS_TO_REG v[20:23], v41, 0
GEMM_LDS_TO_REG v[24:27], v41, 1024
GEMM_LDS_TO_REG v[28:31], v41, 2048
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[0:3], v[20:21], v[12:13], v[0:3]
GEMM_MMA_I8 v[0:3], v[22:23], v[14:15], v[0:3]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[4:7], v[24:25], v[12:13], v[4:7]
GEMM_MMA_I8 v[4:7], v[26:27], v[14:15], v[4:7]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[8:11], v[28:29], v[12:13], v[8:11]
GEMM_MMA_I8 v[8:11], v[30:31], v[14:15], v[8:11]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_skip_next
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[12:15], v34, s[10:11], 0
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_2_0
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v35, s[0:3], 0
.L_copy_skip_2_0:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v35, s19, v35
.L_skip_next:
v_add_u32_e32 v41, 3072, v39
GEMM_LDS_TO_REG v[20:23], v41, 0
GEMM_LDS_TO_REG v[24:27], v41, 1024
GEMM_LDS_TO_REG v[28:31], v41, 2048
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[0:3], v[20:21], v[16:17], v[0:3]
GEMM_MMA_I8 v[0:3], v[22:23], v[18:19], v[0:3]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[4:7], v[24:25], v[16:17], v[4:7]
GEMM_MMA_I8 v[4:7], v[26:27], v[18:19], v[4:7]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[8:11], v[28:29], v[16:17], v[8:11]
GEMM_MMA_I8 v[8:11], v[30:31], v[18:19], v[8:11]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v43, s13
v_lshrrev_b32_e32 v34, 4, v32
v_and_b32_e32 v34, 15, v34
v_lshrrev_b32_e32 v35, 8, v32
v_lshlrev_b32_e32 v35, 4, v35
v_lshlrev_b32_e32 v36, 4, v33
v_lshlrev_b32_e32 v36, 2, v36
v_add_u32_e32 v35, v36, v35
v_add_u32_e32 v34, s22, v34
v_add_u32_e32 v35, s23, v35
global_load_dwordx4 v[12:15], v35, s[2:3] offset:0
v_add_u32_e32 v39, 0, v34
v_cmp_gt_u32_e32 vcc, s14, v39
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_0
v_lshlrev_b32_e32 v17, 2, v39
global_load_dword v16, v17, s[0:1]
v_mul_u32_u24_e32 v40, 28672, v39
v_add_u32_e32 v40, v35, v40
v_lshrrev_b32_e32 v40, 1, v40
v_add_co_u32_e32 v37, vcc, s12, v40
v_addc_co_u32_e32 v38, vcc, 0, v43, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v18, v16, v12
v_mul_f32_e32 v0, v18, v0
v_lshrrev_b32_e32 v18, 16, v0
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v18, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v18, v16, v13
v_mul_f32_e32 v1, v18, v1
v_lshrrev_b32_e32 v18, 16, v1
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v18, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v18, v16, v14
v_mul_f32_e32 v2, v18, v2
v_lshrrev_b32_e32 v18, 16, v2
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v18, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v18, v16, v15
v_mul_f32_e32 v3, v18, v3
v_lshrrev_b32_e32 v18, 16, v3
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v18, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[37:38], v[0:1], off offset:0 glc slc
.L_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v39, 16, v34
v_cmp_gt_u32_e32 vcc, s14, v39
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_1
v_lshlrev_b32_e32 v17, 2, v39
global_load_dword v16, v17, s[0:1]
v_mul_u32_u24_e32 v40, 28672, v39
v_add_u32_e32 v40, v35, v40
v_lshrrev_b32_e32 v40, 1, v40
v_add_co_u32_e32 v37, vcc, s12, v40
v_addc_co_u32_e32 v38, vcc, 0, v43, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v18, v16, v12
v_mul_f32_e32 v4, v18, v4
v_lshrrev_b32_e32 v18, 16, v4
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v18, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v18, v16, v13
v_mul_f32_e32 v5, v18, v5
v_lshrrev_b32_e32 v18, 16, v5
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v18, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v18, v16, v14
v_mul_f32_e32 v6, v18, v6
v_lshrrev_b32_e32 v18, 16, v6
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v18, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v18, v16, v15
v_mul_f32_e32 v7, v18, v7
v_lshrrev_b32_e32 v18, 16, v7
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v18, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[37:38], v[4:5], off offset:0 glc slc
.L_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v39, 32, v34
v_cmp_gt_u32_e32 vcc, s14, v39
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_2
v_lshlrev_b32_e32 v17, 2, v39
global_load_dword v16, v17, s[0:1]
v_mul_u32_u24_e32 v40, 28672, v39
v_add_u32_e32 v40, v35, v40
v_lshrrev_b32_e32 v40, 1, v40
v_add_co_u32_e32 v37, vcc, s12, v40
v_addc_co_u32_e32 v38, vcc, 0, v43, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v18, v16, v12
v_mul_f32_e32 v8, v18, v8
v_lshrrev_b32_e32 v18, 16, v8
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v18, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v18, v16, v13
v_mul_f32_e32 v9, v18, v9
v_lshrrev_b32_e32 v18, 16, v9
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v18, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v18, v16, v14
v_mul_f32_e32 v10, v18, v10
v_lshrrev_b32_e32 v18, 16, v10
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v18, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v18, v16, v15
v_mul_f32_e32 v11, v18, v11
v_lshrrev_b32_e32 v18, 16, v11
v_and_b32_e32 v18, 1, v18
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v18, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[37:38], v[8:9], off offset:0 glc slc
.L_store_skip_2:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_func_end:
.size a48x64_m_coalesced, .L_func_end-a48x64_m_coalesced
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel a48x64_m_coalesced
.amdhsa_group_segment_fixed_size 6144
.amdhsa_private_segment_fixed_size 0
.amdhsa_kernarg_size 56
.amdhsa_user_sgpr_count 6
.amdhsa_user_sgpr_private_segment_buffer 1
.amdhsa_user_sgpr_dispatch_ptr 0
.amdhsa_user_sgpr_queue_ptr 0
.amdhsa_user_sgpr_kernarg_segment_ptr 1
.amdhsa_user_sgpr_dispatch_id 0
.amdhsa_user_sgpr_flat_scratch_init 0
.amdhsa_user_sgpr_private_segment_size 0
.amdhsa_uses_dynamic_stack 0
.amdhsa_system_sgpr_private_segment_wavefront_offset 0
.amdhsa_system_sgpr_workgroup_id_x 1
.amdhsa_system_sgpr_workgroup_id_y 1
.amdhsa_system_sgpr_workgroup_id_z 0
.amdhsa_system_sgpr_workgroup_info 0
.amdhsa_system_vgpr_workitem_id 0
.amdhsa_next_free_vgpr 44
.amdhsa_next_free_sgpr 32
.amdhsa_reserve_flat_scratch 0
.amdhsa_reserve_xnack_mask 1
.amdhsa_float_round_mode_32 0
.amdhsa_float_round_mode_16_64 0
.amdhsa_float_denorm_mode_32 3
.amdhsa_float_denorm_mode_16_64 3
.amdhsa_dx10_clamp 1
.amdhsa_ieee_mode 1
.amdhsa_fp16_overflow 0
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.kernels:
- .args:
  - .address_space: global
    .offset: 0
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 8
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 16
    .size: 8
    .value_kind: global_buffer
  - .offset: 24
    .size: 4
    .value_kind: by_value
  - .offset: 28
    .size: 4
    .value_kind: by_value
  - .offset: 32
    .size: 4
    .value_kind: by_value
  - .offset: 36
    .size: 4
    .value_kind: by_value
  - .address_space: global
    .offset: 40
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 48
    .size: 8
    .value_kind: global_buffer
  .fp64_status: 0
  .group_segment_fixed_size: 6144
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 256
  .name: a48x64_m_coalesced
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: a48x64_m_coalesced.kd
  .unfolded_args:
  - .address_space: global
    .offset: 0
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 8
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 16
    .size: 8
    .value_kind: global_buffer
  - .offset: 24
    .size: 4
    .value_kind: by_value
  - .offset: 28
    .size: 4
    .value_kind: by_value
  - .offset: 32
    .size: 4
    .value_kind: by_value
  - .offset: 36
    .size: 4
    .value_kind: by_value
  - .address_space: global
    .offset: 40
    .size: 8
    .value_kind: global_buffer
  - .address_space: global
    .offset: 48
    .size: 8
    .value_kind: global_buffer
  .uniform_work_group_size: 1
  .uses_dynamic_stack: false
  .vgpr_count: 44
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
