; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.a80x64_m_coalesced,#alloc,#execinstr
.protected a80x64_m_coalesced
.globl a80x64_m_coalesced
.p2align 8
.type a80x64_m_coalesced,@function
a80x64_m_coalesced:
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
v_and_b32_e32 v48, 63, v0
v_lshlrev_b32_e32 v48, 4, v48
v_lshrrev_b32_e32 v49, 6, v0
v_lshlrev_b32_e32 v51, 4, v0
v_lshlrev_b32_e32 v52, 10, v49
GEMM_WAIT_LGKM 0
s_mov_b32 s16, 64
s_mov_b32 s17, 458752
s_mul_i32 s22, s6, 80
s_lshl_b32 s23, s7, 8
s_lshl_b32 s20, s7, 12
s_mul_i32 s21, s6, 5120
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v50, 10, v49
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v50, v50, v48
v_add_u32_e32 v51, s20, v51
v_lshrrev_b32_e32 v53, 6, v51
v_lshrrev_b32_e32 v54, 1, v53
v_lshrrev_b32_e32 v58, 4, v51
v_xor_b32_e32 v54, v54, v58
v_and_b32_e32 v54, 3, v54
v_lshlrev_b32_e32 v54, 4, v54
v_mul_u32_u24_e32 v53, 5120, v53
v_add_u32_e32 v51, v53, v54
v_lshrrev_b32_e32 v55, 1, v0
v_lshrrev_b32_e32 v58, 4, v0
v_xor_b32_e32 v55, v55, v58
v_and_b32_e32 v55, 3, v55
v_lshlrev_b32_e32 v55, 4, v55
v_and_b32_e32 v58, 15, v0
v_lshlrev_b32_e32 v58, 6, v58
v_or_b32_e32 v55, v55, v58
v_readfirstlane_b32 s25, v49
v_mov_b32_e32 v59, s11
v_readfirstlane_b32 s26, v52
s_mov_b32 s27, 327680
s_mov_b32 s28, 655360
s_mov_b32 s29, 983040
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[20:23], v50, s[10:11], 0
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_copy_skip_0_1
s_add_u32 m0, s26, 4096
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], s27
.L_copy_skip_0_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v51, s19, v51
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
v_mov_b32_e32 v12, 0
v_mov_b32_e32 v13, 0
v_mov_b32_e32 v14, 0
v_mov_b32_e32 v15, 0
v_mov_b32_e32 v16, 0
v_mov_b32_e32 v17, 0
v_mov_b32_e32 v18, 0
v_mov_b32_e32 v19, 0
s_mov_b32 s24, 40
.p2align 5
.L_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
; issue private and shared stage to slot1
GEMM_W_GLOBAL_SADDR_TO_REG v[24:27], v50, s[10:11], 0
s_add_u32 m0, s26, 5120
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_copy_skip_1_1
s_add_u32 m0, s26, 9216
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], s27
.L_copy_skip_1_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v51, s19, v51
v_add_u32_e32 v57, 0, v55
GEMM_LDS_TO_REG v[28:31], v57, 0
GEMM_LDS_TO_REG v[32:35], v57, 1024
GEMM_LDS_TO_REG v[36:39], v57, 2048
GEMM_LDS_TO_REG v[40:43], v57, 3072
GEMM_LDS_TO_REG v[44:47], v57, 4096
GEMM_WAIT_LGKM 4
GEMM_MMA_I8 v[0:3], v[28:29], v[20:21], v[0:3]
GEMM_MMA_I8 v[0:3], v[30:31], v[22:23], v[0:3]
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[4:7], v[32:33], v[20:21], v[4:7]
GEMM_MMA_I8 v[4:7], v[34:35], v[22:23], v[4:7]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[8:11], v[36:37], v[20:21], v[8:11]
GEMM_MMA_I8 v[8:11], v[38:39], v[22:23], v[8:11]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[12:15], v[40:41], v[20:21], v[12:15]
GEMM_MMA_I8 v[12:15], v[42:43], v[22:23], v[12:15]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[44:45], v[20:21], v[16:19]
GEMM_MMA_I8 v[16:19], v[46:47], v[22:23], v[16:19]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_skip_next
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[20:23], v50, s[10:11], 0
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_copy_skip_2_1
s_add_u32 m0, s26, 4096
GEMM_X_GLOBAL_TO_LDS v51, s[0:3], s27
.L_copy_skip_2_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v51, s19, v51
.L_skip_next:
v_add_u32_e32 v57, 5120, v55
GEMM_LDS_TO_REG v[28:31], v57, 0
GEMM_LDS_TO_REG v[32:35], v57, 1024
GEMM_LDS_TO_REG v[36:39], v57, 2048
GEMM_LDS_TO_REG v[40:43], v57, 3072
GEMM_LDS_TO_REG v[44:47], v57, 4096
GEMM_WAIT_LGKM 4
GEMM_MMA_I8 v[0:3], v[28:29], v[24:25], v[0:3]
GEMM_MMA_I8 v[0:3], v[30:31], v[26:27], v[0:3]
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[4:7], v[32:33], v[24:25], v[4:7]
GEMM_MMA_I8 v[4:7], v[34:35], v[26:27], v[4:7]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[8:11], v[36:37], v[24:25], v[8:11]
GEMM_MMA_I8 v[8:11], v[38:39], v[26:27], v[8:11]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[12:15], v[40:41], v[24:25], v[12:15]
GEMM_MMA_I8 v[12:15], v[42:43], v[26:27], v[12:15]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[44:45], v[24:25], v[16:19]
GEMM_MMA_I8 v[16:19], v[46:47], v[26:27], v[16:19]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v59, s13
v_lshrrev_b32_e32 v50, 4, v48
v_and_b32_e32 v50, 15, v50
v_lshrrev_b32_e32 v51, 8, v48
v_lshlrev_b32_e32 v51, 4, v51
v_lshlrev_b32_e32 v52, 4, v49
v_lshlrev_b32_e32 v52, 2, v52
v_add_u32_e32 v51, v52, v51
v_add_u32_e32 v50, s22, v50
v_add_u32_e32 v51, s23, v51
global_load_dwordx4 v[20:23], v51, s[2:3] offset:0
v_add_u32_e32 v55, 0, v50
v_cmp_gt_u32_e32 vcc, s14, v55
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_0
v_lshlrev_b32_e32 v25, 2, v55
global_load_dword v24, v25, s[0:1]
v_mul_u32_u24_e32 v56, 28672, v55
v_add_u32_e32 v56, v51, v56
v_lshrrev_b32_e32 v56, 1, v56
v_add_co_u32_e32 v53, vcc, s12, v56
v_addc_co_u32_e32 v54, vcc, 0, v59, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v26, v24, v20
v_mul_f32_e32 v0, v26, v0
v_lshrrev_b32_e32 v26, 16, v0
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v26, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v26, v24, v21
v_mul_f32_e32 v1, v26, v1
v_lshrrev_b32_e32 v26, 16, v1
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v26, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v26, v24, v22
v_mul_f32_e32 v2, v26, v2
v_lshrrev_b32_e32 v26, 16, v2
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v26, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v26, v24, v23
v_mul_f32_e32 v3, v26, v3
v_lshrrev_b32_e32 v26, 16, v3
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v26, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[53:54], v[0:1], off offset:0 glc slc
.L_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v55, 16, v50
v_cmp_gt_u32_e32 vcc, s14, v55
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_1
v_lshlrev_b32_e32 v25, 2, v55
global_load_dword v24, v25, s[0:1]
v_mul_u32_u24_e32 v56, 28672, v55
v_add_u32_e32 v56, v51, v56
v_lshrrev_b32_e32 v56, 1, v56
v_add_co_u32_e32 v53, vcc, s12, v56
v_addc_co_u32_e32 v54, vcc, 0, v59, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v26, v24, v20
v_mul_f32_e32 v4, v26, v4
v_lshrrev_b32_e32 v26, 16, v4
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v26, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v26, v24, v21
v_mul_f32_e32 v5, v26, v5
v_lshrrev_b32_e32 v26, 16, v5
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v26, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v26, v24, v22
v_mul_f32_e32 v6, v26, v6
v_lshrrev_b32_e32 v26, 16, v6
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v26, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v26, v24, v23
v_mul_f32_e32 v7, v26, v7
v_lshrrev_b32_e32 v26, 16, v7
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v26, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[53:54], v[4:5], off offset:0 glc slc
.L_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v55, 32, v50
v_cmp_gt_u32_e32 vcc, s14, v55
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_2
v_lshlrev_b32_e32 v25, 2, v55
global_load_dword v24, v25, s[0:1]
v_mul_u32_u24_e32 v56, 28672, v55
v_add_u32_e32 v56, v51, v56
v_lshrrev_b32_e32 v56, 1, v56
v_add_co_u32_e32 v53, vcc, s12, v56
v_addc_co_u32_e32 v54, vcc, 0, v59, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v26, v24, v20
v_mul_f32_e32 v8, v26, v8
v_lshrrev_b32_e32 v26, 16, v8
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v26, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v26, v24, v21
v_mul_f32_e32 v9, v26, v9
v_lshrrev_b32_e32 v26, 16, v9
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v26, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v26, v24, v22
v_mul_f32_e32 v10, v26, v10
v_lshrrev_b32_e32 v26, 16, v10
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v26, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v26, v24, v23
v_mul_f32_e32 v11, v26, v11
v_lshrrev_b32_e32 v26, 16, v11
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v26, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[53:54], v[8:9], off offset:0 glc slc
.L_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v55, 48, v50
v_cmp_gt_u32_e32 vcc, s14, v55
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_3
v_lshlrev_b32_e32 v25, 2, v55
global_load_dword v24, v25, s[0:1]
v_mul_u32_u24_e32 v56, 28672, v55
v_add_u32_e32 v56, v51, v56
v_lshrrev_b32_e32 v56, 1, v56
v_add_co_u32_e32 v53, vcc, s12, v56
v_addc_co_u32_e32 v54, vcc, 0, v59, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v26, v24, v20
v_mul_f32_e32 v12, v26, v12
v_lshrrev_b32_e32 v26, 16, v12
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v26, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v26, v24, v21
v_mul_f32_e32 v13, v26, v13
v_lshrrev_b32_e32 v26, 16, v13
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v26, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v26, v24, v22
v_mul_f32_e32 v14, v26, v14
v_lshrrev_b32_e32 v26, 16, v14
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v26, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v26, v24, v23
v_mul_f32_e32 v15, v26, v15
v_lshrrev_b32_e32 v26, 16, v15
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v26, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[53:54], v[12:13], off offset:0 glc slc
.L_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v55, 64, v50
v_cmp_gt_u32_e32 vcc, s14, v55
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_4
v_lshlrev_b32_e32 v25, 2, v55
global_load_dword v24, v25, s[0:1]
v_mul_u32_u24_e32 v56, 28672, v55
v_add_u32_e32 v56, v51, v56
v_lshrrev_b32_e32 v56, 1, v56
v_add_co_u32_e32 v53, vcc, s12, v56
v_addc_co_u32_e32 v54, vcc, 0, v59, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v26, v24, v20
v_mul_f32_e32 v16, v26, v16
v_lshrrev_b32_e32 v26, 16, v16
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v26, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v26, v24, v21
v_mul_f32_e32 v17, v26, v17
v_lshrrev_b32_e32 v26, 16, v17
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v26, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v26, v24, v22
v_mul_f32_e32 v18, v26, v18
v_lshrrev_b32_e32 v26, 16, v18
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v26, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v26, v24, v23
v_mul_f32_e32 v19, v26, v19
v_lshrrev_b32_e32 v26, 16, v19
v_and_b32_e32 v26, 1, v26
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v26, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[53:54], v[16:17], off offset:0 glc slc
.L_store_skip_4:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_func_end:
.size a80x64_m_coalesced, .L_func_end-a80x64_m_coalesced
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel a80x64_m_coalesced
.amdhsa_group_segment_fixed_size 10240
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
.amdhsa_next_free_vgpr 60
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
  .group_segment_fixed_size: 10240
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 256
  .name: a80x64_m_coalesced
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: a80x64_m_coalesced.kd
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
  .vgpr_count: 60
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
