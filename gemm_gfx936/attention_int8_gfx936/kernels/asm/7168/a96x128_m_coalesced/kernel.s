; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.a96x128_m_coalesced,#alloc,#execinstr
.protected a96x128_m_coalesced
.globl a96x128_m_coalesced
.p2align 8
.type a96x128_m_coalesced,@function
a96x128_m_coalesced:
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
v_and_b32_e32 v88, 63, v0
v_lshlrev_b32_e32 v88, 4, v88
v_lshrrev_b32_e32 v89, 6, v0
v_lshlrev_b32_e32 v91, 4, v0
v_lshlrev_b32_e32 v92, 10, v89
GEMM_WAIT_LGKM 0
s_mov_b32 s16, 64
s_mov_b32 s17, 458752
s_mul_i32 s22, s6, 96
s_lshl_b32 s23, s7, 9
s_lshl_b32 s20, s7, 13
s_mul_i32 s21, s6, 6144
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v90, 11, v89
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v90, v90, v88
v_add_u32_e32 v91, s20, v91
v_lshrrev_b32_e32 v93, 6, v91
v_lshrrev_b32_e32 v94, 1, v93
v_lshrrev_b32_e32 v98, 4, v91
v_xor_b32_e32 v94, v94, v98
v_and_b32_e32 v94, 3, v94
v_lshlrev_b32_e32 v94, 4, v94
v_mul_u32_u24_e32 v93, 5120, v93
v_add_u32_e32 v91, v93, v94
v_lshrrev_b32_e32 v95, 1, v0
v_lshrrev_b32_e32 v98, 4, v0
v_xor_b32_e32 v95, v95, v98
v_and_b32_e32 v95, 3, v95
v_lshlrev_b32_e32 v95, 4, v95
v_and_b32_e32 v98, 15, v0
v_lshlrev_b32_e32 v98, 6, v98
v_or_b32_e32 v95, v95, v98
v_readfirstlane_b32 s25, v89
v_mov_b32_e32 v99, s11
v_readfirstlane_b32 s26, v92
s_mov_b32 s27, 327680
s_mov_b32 s28, 655360
s_mov_b32 s29, 983040
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[48:51], v90, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[52:55], v90, s[10:11], 1024
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], 0
s_cmp_lt_u32 s25, 2
s_cbranch_scc0 .L_copy_skip_0_1
s_add_u32 m0, s26, 4096
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], s27
.L_copy_skip_0_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v91, s19, v91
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
v_mov_b32_e32 v20, 0
v_mov_b32_e32 v21, 0
v_mov_b32_e32 v22, 0
v_mov_b32_e32 v23, 0
v_mov_b32_e32 v24, 0
v_mov_b32_e32 v25, 0
v_mov_b32_e32 v26, 0
v_mov_b32_e32 v27, 0
v_mov_b32_e32 v28, 0
v_mov_b32_e32 v29, 0
v_mov_b32_e32 v30, 0
v_mov_b32_e32 v31, 0
v_mov_b32_e32 v32, 0
v_mov_b32_e32 v33, 0
v_mov_b32_e32 v34, 0
v_mov_b32_e32 v35, 0
v_mov_b32_e32 v36, 0
v_mov_b32_e32 v37, 0
v_mov_b32_e32 v38, 0
v_mov_b32_e32 v39, 0
v_mov_b32_e32 v40, 0
v_mov_b32_e32 v41, 0
v_mov_b32_e32 v42, 0
v_mov_b32_e32 v43, 0
v_mov_b32_e32 v44, 0
v_mov_b32_e32 v45, 0
v_mov_b32_e32 v46, 0
v_mov_b32_e32 v47, 0
s_mov_b32 s24, 40
.p2align 5
.L_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
; issue private and shared stage to slot1
GEMM_W_GLOBAL_SADDR_TO_REG v[56:59], v90, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[60:63], v90, s[10:11], 1024
s_add_u32 m0, s26, 6144
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], 0
s_cmp_lt_u32 s25, 2
s_cbranch_scc0 .L_copy_skip_1_1
s_add_u32 m0, s26, 10240
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], s27
.L_copy_skip_1_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v91, s19, v91
v_add_u32_e32 v97, 0, v95
GEMM_LDS_TO_REG v[64:67], v97, 0
GEMM_LDS_TO_REG v[68:71], v97, 1024
GEMM_LDS_TO_REG v[72:75], v97, 2048
GEMM_LDS_TO_REG v[76:79], v97, 3072
GEMM_LDS_TO_REG v[80:83], v97, 4096
GEMM_LDS_TO_REG v[84:87], v97, 5120
GEMM_WAIT_LGKM 5
GEMM_MMA_I8 v[0:3], v[64:65], v[48:49], v[0:3]
GEMM_MMA_I8 v[4:7], v[64:65], v[52:53], v[4:7]
GEMM_MMA_I8 v[0:3], v[66:67], v[50:51], v[0:3]
GEMM_MMA_I8 v[4:7], v[66:67], v[54:55], v[4:7]
GEMM_WAIT_LGKM 4
GEMM_MMA_I8 v[8:11], v[68:69], v[48:49], v[8:11]
GEMM_MMA_I8 v[12:15], v[68:69], v[52:53], v[12:15]
GEMM_MMA_I8 v[8:11], v[70:71], v[50:51], v[8:11]
GEMM_MMA_I8 v[12:15], v[70:71], v[54:55], v[12:15]
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[16:19], v[72:73], v[48:49], v[16:19]
GEMM_MMA_I8 v[20:23], v[72:73], v[52:53], v[20:23]
GEMM_MMA_I8 v[16:19], v[74:75], v[50:51], v[16:19]
GEMM_MMA_I8 v[20:23], v[74:75], v[54:55], v[20:23]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[24:27], v[76:77], v[48:49], v[24:27]
GEMM_MMA_I8 v[28:31], v[76:77], v[52:53], v[28:31]
GEMM_MMA_I8 v[24:27], v[78:79], v[50:51], v[24:27]
GEMM_MMA_I8 v[28:31], v[78:79], v[54:55], v[28:31]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[32:35], v[80:81], v[48:49], v[32:35]
GEMM_MMA_I8 v[36:39], v[80:81], v[52:53], v[36:39]
GEMM_MMA_I8 v[32:35], v[82:83], v[50:51], v[32:35]
GEMM_MMA_I8 v[36:39], v[82:83], v[54:55], v[36:39]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[40:43], v[84:85], v[48:49], v[40:43]
GEMM_MMA_I8 v[44:47], v[84:85], v[52:53], v[44:47]
GEMM_MMA_I8 v[40:43], v[86:87], v[50:51], v[40:43]
GEMM_MMA_I8 v[44:47], v[86:87], v[54:55], v[44:47]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_skip_next
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[48:51], v90, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[52:55], v90, s[10:11], 1024
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], 0
s_cmp_lt_u32 s25, 2
s_cbranch_scc0 .L_copy_skip_2_1
s_add_u32 m0, s26, 4096
GEMM_X_GLOBAL_TO_LDS v91, s[0:3], s27
.L_copy_skip_2_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v91, s19, v91
.L_skip_next:
v_add_u32_e32 v97, 6144, v95
GEMM_LDS_TO_REG v[64:67], v97, 0
GEMM_LDS_TO_REG v[68:71], v97, 1024
GEMM_LDS_TO_REG v[72:75], v97, 2048
GEMM_LDS_TO_REG v[76:79], v97, 3072
GEMM_LDS_TO_REG v[80:83], v97, 4096
GEMM_LDS_TO_REG v[84:87], v97, 5120
GEMM_WAIT_LGKM 5
GEMM_MMA_I8 v[0:3], v[64:65], v[56:57], v[0:3]
GEMM_MMA_I8 v[4:7], v[64:65], v[60:61], v[4:7]
GEMM_MMA_I8 v[0:3], v[66:67], v[58:59], v[0:3]
GEMM_MMA_I8 v[4:7], v[66:67], v[62:63], v[4:7]
GEMM_WAIT_LGKM 4
GEMM_MMA_I8 v[8:11], v[68:69], v[56:57], v[8:11]
GEMM_MMA_I8 v[12:15], v[68:69], v[60:61], v[12:15]
GEMM_MMA_I8 v[8:11], v[70:71], v[58:59], v[8:11]
GEMM_MMA_I8 v[12:15], v[70:71], v[62:63], v[12:15]
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[16:19], v[72:73], v[56:57], v[16:19]
GEMM_MMA_I8 v[20:23], v[72:73], v[60:61], v[20:23]
GEMM_MMA_I8 v[16:19], v[74:75], v[58:59], v[16:19]
GEMM_MMA_I8 v[20:23], v[74:75], v[62:63], v[20:23]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[24:27], v[76:77], v[56:57], v[24:27]
GEMM_MMA_I8 v[28:31], v[76:77], v[60:61], v[28:31]
GEMM_MMA_I8 v[24:27], v[78:79], v[58:59], v[24:27]
GEMM_MMA_I8 v[28:31], v[78:79], v[62:63], v[28:31]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[32:35], v[80:81], v[56:57], v[32:35]
GEMM_MMA_I8 v[36:39], v[80:81], v[60:61], v[36:39]
GEMM_MMA_I8 v[32:35], v[82:83], v[58:59], v[32:35]
GEMM_MMA_I8 v[36:39], v[82:83], v[62:63], v[36:39]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[40:43], v[84:85], v[56:57], v[40:43]
GEMM_MMA_I8 v[44:47], v[84:85], v[60:61], v[44:47]
GEMM_MMA_I8 v[40:43], v[86:87], v[58:59], v[40:43]
GEMM_MMA_I8 v[44:47], v[86:87], v[62:63], v[44:47]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v99, s13
v_lshrrev_b32_e32 v90, 4, v88
v_and_b32_e32 v90, 15, v90
v_lshrrev_b32_e32 v91, 8, v88
v_lshlrev_b32_e32 v91, 4, v91
v_lshlrev_b32_e32 v92, 5, v89
v_lshlrev_b32_e32 v92, 2, v92
v_add_u32_e32 v91, v92, v91
v_add_u32_e32 v90, s22, v90
v_add_u32_e32 v91, s23, v91
global_load_dwordx4 v[48:51], v91, s[2:3] offset:0
global_load_dwordx4 v[52:55], v91, s[2:3] offset:64
v_add_u32_e32 v95, 0, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_0
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v0, v58, v0
v_lshrrev_b32_e32 v58, 16, v0
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v58, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v1, v58, v1
v_lshrrev_b32_e32 v58, 16, v1
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v58, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v2, v58, v2
v_lshrrev_b32_e32 v58, 16, v2
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v58, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v3, v58, v3
v_lshrrev_b32_e32 v58, 16, v3
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v58, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[93:94], v[0:1], off offset:0 glc slc
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v4, v58, v4
v_lshrrev_b32_e32 v58, 16, v4
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v58, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v5, v58, v5
v_lshrrev_b32_e32 v58, 16, v5
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v58, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v6, v58, v6
v_lshrrev_b32_e32 v58, 16, v6
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v58, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v7, v58, v7
v_lshrrev_b32_e32 v58, 16, v7
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v58, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[93:94], v[4:5], off offset:32 glc slc
.L_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v95, 16, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_1
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v8, v58, v8
v_lshrrev_b32_e32 v58, 16, v8
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v58, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v9, v58, v9
v_lshrrev_b32_e32 v58, 16, v9
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v58, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v10, v58, v10
v_lshrrev_b32_e32 v58, 16, v10
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v58, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v11, v58, v11
v_lshrrev_b32_e32 v58, 16, v11
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v58, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[93:94], v[8:9], off offset:0 glc slc
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v12, v58, v12
v_lshrrev_b32_e32 v58, 16, v12
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v58, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v13, v58, v13
v_lshrrev_b32_e32 v58, 16, v13
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v58, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v14, v58, v14
v_lshrrev_b32_e32 v58, 16, v14
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v58, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v15, v58, v15
v_lshrrev_b32_e32 v58, 16, v15
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v58, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[93:94], v[12:13], off offset:32 glc slc
.L_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v95, 32, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_2
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v16, v58, v16
v_lshrrev_b32_e32 v58, 16, v16
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v58, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v17, v58, v17
v_lshrrev_b32_e32 v58, 16, v17
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v58, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v18, v58, v18
v_lshrrev_b32_e32 v58, 16, v18
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v58, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v19, v58, v19
v_lshrrev_b32_e32 v58, 16, v19
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v58, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[93:94], v[16:17], off offset:0 glc slc
v_cvt_f32_i32 v20, v20
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v20, v58, v20
v_lshrrev_b32_e32 v58, 16, v20
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v20, 0x7fff, v20
v_add_u32_e32 v20, v58, v20
v_cvt_f32_i32 v21, v21
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v21, v58, v21
v_lshrrev_b32_e32 v58, 16, v21
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v21, 0x7fff, v21
v_add_u32_e32 v21, v58, v21
v_cvt_f32_i32 v22, v22
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v22, v58, v22
v_lshrrev_b32_e32 v58, 16, v22
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v22, 0x7fff, v22
v_add_u32_e32 v22, v58, v22
v_cvt_f32_i32 v23, v23
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v23, v58, v23
v_lshrrev_b32_e32 v58, 16, v23
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v23, 0x7fff, v23
v_add_u32_e32 v23, v58, v23
v_lshrrev_b32_e32 v20, 16, v20
v_and_b32_e32 v21, 0xffff0000, v21
v_or_b32_e32 v20, v20, v21
v_lshrrev_b32_e32 v22, 16, v22
v_and_b32_e32 v23, 0xffff0000, v23
v_or_b32_e32 v21, v22, v23
global_store_dwordx2 v[93:94], v[20:21], off offset:32 glc slc
.L_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v95, 48, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_3
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v24, v24
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v24, v58, v24
v_lshrrev_b32_e32 v58, 16, v24
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v24, 0x7fff, v24
v_add_u32_e32 v24, v58, v24
v_cvt_f32_i32 v25, v25
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v25, v58, v25
v_lshrrev_b32_e32 v58, 16, v25
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v25, 0x7fff, v25
v_add_u32_e32 v25, v58, v25
v_cvt_f32_i32 v26, v26
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v26, v58, v26
v_lshrrev_b32_e32 v58, 16, v26
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v26, 0x7fff, v26
v_add_u32_e32 v26, v58, v26
v_cvt_f32_i32 v27, v27
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v27, v58, v27
v_lshrrev_b32_e32 v58, 16, v27
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v27, 0x7fff, v27
v_add_u32_e32 v27, v58, v27
v_lshrrev_b32_e32 v24, 16, v24
v_and_b32_e32 v25, 0xffff0000, v25
v_or_b32_e32 v24, v24, v25
v_lshrrev_b32_e32 v26, 16, v26
v_and_b32_e32 v27, 0xffff0000, v27
v_or_b32_e32 v25, v26, v27
global_store_dwordx2 v[93:94], v[24:25], off offset:0 glc slc
v_cvt_f32_i32 v28, v28
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v28, v58, v28
v_lshrrev_b32_e32 v58, 16, v28
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v28, 0x7fff, v28
v_add_u32_e32 v28, v58, v28
v_cvt_f32_i32 v29, v29
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v29, v58, v29
v_lshrrev_b32_e32 v58, 16, v29
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v29, 0x7fff, v29
v_add_u32_e32 v29, v58, v29
v_cvt_f32_i32 v30, v30
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v30, v58, v30
v_lshrrev_b32_e32 v58, 16, v30
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v30, 0x7fff, v30
v_add_u32_e32 v30, v58, v30
v_cvt_f32_i32 v31, v31
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v31, v58, v31
v_lshrrev_b32_e32 v58, 16, v31
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v31, 0x7fff, v31
v_add_u32_e32 v31, v58, v31
v_lshrrev_b32_e32 v28, 16, v28
v_and_b32_e32 v29, 0xffff0000, v29
v_or_b32_e32 v28, v28, v29
v_lshrrev_b32_e32 v30, 16, v30
v_and_b32_e32 v31, 0xffff0000, v31
v_or_b32_e32 v29, v30, v31
global_store_dwordx2 v[93:94], v[28:29], off offset:32 glc slc
.L_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v95, 64, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_4
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v32, v32
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v32, v58, v32
v_lshrrev_b32_e32 v58, 16, v32
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v32, 0x7fff, v32
v_add_u32_e32 v32, v58, v32
v_cvt_f32_i32 v33, v33
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v33, v58, v33
v_lshrrev_b32_e32 v58, 16, v33
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v33, 0x7fff, v33
v_add_u32_e32 v33, v58, v33
v_cvt_f32_i32 v34, v34
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v34, v58, v34
v_lshrrev_b32_e32 v58, 16, v34
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v34, 0x7fff, v34
v_add_u32_e32 v34, v58, v34
v_cvt_f32_i32 v35, v35
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v35, v58, v35
v_lshrrev_b32_e32 v58, 16, v35
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v35, 0x7fff, v35
v_add_u32_e32 v35, v58, v35
v_lshrrev_b32_e32 v32, 16, v32
v_and_b32_e32 v33, 0xffff0000, v33
v_or_b32_e32 v32, v32, v33
v_lshrrev_b32_e32 v34, 16, v34
v_and_b32_e32 v35, 0xffff0000, v35
v_or_b32_e32 v33, v34, v35
global_store_dwordx2 v[93:94], v[32:33], off offset:0 glc slc
v_cvt_f32_i32 v36, v36
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v36, v58, v36
v_lshrrev_b32_e32 v58, 16, v36
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v36, 0x7fff, v36
v_add_u32_e32 v36, v58, v36
v_cvt_f32_i32 v37, v37
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v37, v58, v37
v_lshrrev_b32_e32 v58, 16, v37
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v37, 0x7fff, v37
v_add_u32_e32 v37, v58, v37
v_cvt_f32_i32 v38, v38
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v38, v58, v38
v_lshrrev_b32_e32 v58, 16, v38
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v38, 0x7fff, v38
v_add_u32_e32 v38, v58, v38
v_cvt_f32_i32 v39, v39
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v39, v58, v39
v_lshrrev_b32_e32 v58, 16, v39
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v39, 0x7fff, v39
v_add_u32_e32 v39, v58, v39
v_lshrrev_b32_e32 v36, 16, v36
v_and_b32_e32 v37, 0xffff0000, v37
v_or_b32_e32 v36, v36, v37
v_lshrrev_b32_e32 v38, 16, v38
v_and_b32_e32 v39, 0xffff0000, v39
v_or_b32_e32 v37, v38, v39
global_store_dwordx2 v[93:94], v[36:37], off offset:32 glc slc
.L_store_skip_4:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v95, 80, v90
v_cmp_gt_u32_e32 vcc, s14, v95
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_5
v_lshlrev_b32_e32 v57, 2, v95
global_load_dword v56, v57, s[0:1]
v_mul_u32_u24_e32 v96, 28672, v95
v_add_u32_e32 v96, v91, v96
v_lshrrev_b32_e32 v96, 1, v96
v_add_co_u32_e32 v93, vcc, s12, v96
v_addc_co_u32_e32 v94, vcc, 0, v99, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v40, v40
v_mul_f32_e32 v58, v56, v48
v_mul_f32_e32 v40, v58, v40
v_lshrrev_b32_e32 v58, 16, v40
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v40, 0x7fff, v40
v_add_u32_e32 v40, v58, v40
v_cvt_f32_i32 v41, v41
v_mul_f32_e32 v58, v56, v49
v_mul_f32_e32 v41, v58, v41
v_lshrrev_b32_e32 v58, 16, v41
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v41, 0x7fff, v41
v_add_u32_e32 v41, v58, v41
v_cvt_f32_i32 v42, v42
v_mul_f32_e32 v58, v56, v50
v_mul_f32_e32 v42, v58, v42
v_lshrrev_b32_e32 v58, 16, v42
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v42, 0x7fff, v42
v_add_u32_e32 v42, v58, v42
v_cvt_f32_i32 v43, v43
v_mul_f32_e32 v58, v56, v51
v_mul_f32_e32 v43, v58, v43
v_lshrrev_b32_e32 v58, 16, v43
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v43, 0x7fff, v43
v_add_u32_e32 v43, v58, v43
v_lshrrev_b32_e32 v40, 16, v40
v_and_b32_e32 v41, 0xffff0000, v41
v_or_b32_e32 v40, v40, v41
v_lshrrev_b32_e32 v42, 16, v42
v_and_b32_e32 v43, 0xffff0000, v43
v_or_b32_e32 v41, v42, v43
global_store_dwordx2 v[93:94], v[40:41], off offset:0 glc slc
v_cvt_f32_i32 v44, v44
v_mul_f32_e32 v58, v56, v52
v_mul_f32_e32 v44, v58, v44
v_lshrrev_b32_e32 v58, 16, v44
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v44, 0x7fff, v44
v_add_u32_e32 v44, v58, v44
v_cvt_f32_i32 v45, v45
v_mul_f32_e32 v58, v56, v53
v_mul_f32_e32 v45, v58, v45
v_lshrrev_b32_e32 v58, 16, v45
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v45, 0x7fff, v45
v_add_u32_e32 v45, v58, v45
v_cvt_f32_i32 v46, v46
v_mul_f32_e32 v58, v56, v54
v_mul_f32_e32 v46, v58, v46
v_lshrrev_b32_e32 v58, 16, v46
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v46, 0x7fff, v46
v_add_u32_e32 v46, v58, v46
v_cvt_f32_i32 v47, v47
v_mul_f32_e32 v58, v56, v55
v_mul_f32_e32 v47, v58, v47
v_lshrrev_b32_e32 v58, 16, v47
v_and_b32_e32 v58, 1, v58
v_add_u32_e32 v47, 0x7fff, v47
v_add_u32_e32 v47, v58, v47
v_lshrrev_b32_e32 v44, 16, v44
v_and_b32_e32 v45, 0xffff0000, v45
v_or_b32_e32 v44, v44, v45
v_lshrrev_b32_e32 v46, 16, v46
v_and_b32_e32 v47, 0xffff0000, v47
v_or_b32_e32 v45, v46, v47
global_store_dwordx2 v[93:94], v[44:45], off offset:32 glc slc
.L_store_skip_5:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_func_end:
.size a96x128_m_coalesced, .L_func_end-a96x128_m_coalesced
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel a96x128_m_coalesced
.amdhsa_group_segment_fixed_size 12288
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
.amdhsa_next_free_vgpr 100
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
  .group_segment_fixed_size: 12288
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 256
  .name: a96x128_m_coalesced
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: a96x128_m_coalesced.kd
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
  .vgpr_count: 100
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
