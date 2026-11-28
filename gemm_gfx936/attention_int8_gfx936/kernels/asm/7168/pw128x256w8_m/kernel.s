; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.pw128x256w8_m,#alloc,#execinstr
.protected pw128x256w8_m
.globl pw128x256w8_m
.p2align 8
.type pw128x256w8_m,@function
pw128x256w8_m:
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
v_and_b32_e32 v96, 63, v0
v_lshlrev_b32_e32 v96, 4, v96
v_lshrrev_b32_e32 v97, 6, v0
v_lshlrev_b32_e32 v99, 4, v0
v_lshlrev_b32_e32 v100, 10, v97
GEMM_WAIT_LGKM 0
s_mov_b32 s16, 64
s_mov_b32 s17, 458752
s_lshl_b32 s22, s6, 7
s_lshl_b32 s23, s7, 10
s_lshl_b32 s20, s7, 14
s_lshl_b32 s21, s6, 13
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v98, 11, v97
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v98, v98, v96
v_add_u32_e32 v99, s20, v99
v_lshrrev_b32_e32 v101, 6, v99
v_lshrrev_b32_e32 v102, 1, v101
v_lshrrev_b32_e32 v106, 4, v99
v_xor_b32_e32 v102, v102, v106
v_and_b32_e32 v102, 3, v102
v_lshlrev_b32_e32 v102, 4, v102
v_mul_u32_u24_e32 v101, 5120, v101
v_add_u32_e32 v99, v101, v102
v_lshrrev_b32_e32 v103, 1, v0
v_lshrrev_b32_e32 v106, 4, v0
v_xor_b32_e32 v103, v103, v106
v_and_b32_e32 v103, 3, v103
v_lshlrev_b32_e32 v103, 4, v103
v_and_b32_e32 v106, 15, v0
v_lshlrev_b32_e32 v106, 6, v106
v_or_b32_e32 v103, v103, v106
v_mov_b32_e32 v107, s11
v_readfirstlane_b32 s26, v100
s_mov_b32 s27, 655360
s_mov_b32 s28, 1310720
s_mov_b32 s29, 1966080
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[64:67], v98, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[68:71], v98, s[10:11], 1024
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v99, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v99, s19, v99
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
v_mov_b32_e32 v48, 0
v_mov_b32_e32 v49, 0
v_mov_b32_e32 v50, 0
v_mov_b32_e32 v51, 0
v_mov_b32_e32 v52, 0
v_mov_b32_e32 v53, 0
v_mov_b32_e32 v54, 0
v_mov_b32_e32 v55, 0
v_mov_b32_e32 v56, 0
v_mov_b32_e32 v57, 0
v_mov_b32_e32 v58, 0
v_mov_b32_e32 v59, 0
v_mov_b32_e32 v60, 0
v_mov_b32_e32 v61, 0
v_mov_b32_e32 v62, 0
v_mov_b32_e32 v63, 0
s_mov_b32 s24, 40
.p2align 5
.L_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
v_add_u32_e32 v105, 0, v103
GEMM_LDS_TO_REG v[80:83], v105, 0
GEMM_LDS_TO_REG v[84:87], v105, 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[72:75], v98, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[76:79], v98, s[10:11], 1024
GEMM_LDS_TO_REG v[88:91], v105, 2048
GEMM_LDS_TO_REG v[92:95], v105, 3072
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v99, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v99, s19, v99
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[0:3], v[80:81], v[64:65], v[0:3]
GEMM_MMA_I8 v[4:7], v[80:81], v[68:69], v[4:7]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[8:11], v[84:85], v[64:65], v[8:11]
GEMM_MMA_I8 v[12:15], v[84:85], v[68:69], v[12:15]
GEMM_MMA_I8 v[0:3], v[82:83], v[66:67], v[0:3]
GEMM_MMA_I8 v[4:7], v[82:83], v[70:71], v[4:7]
GEMM_LDS_TO_REG v[80:83], v105, 4096
GEMM_MMA_I8 v[8:11], v[86:87], v[66:67], v[8:11]
GEMM_MMA_I8 v[12:15], v[86:87], v[70:71], v[12:15]
GEMM_LDS_TO_REG v[84:87], v105, 5120
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[16:19], v[88:89], v[64:65], v[16:19]
GEMM_MMA_I8 v[20:23], v[88:89], v[68:69], v[20:23]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[24:27], v[92:93], v[64:65], v[24:27]
GEMM_MMA_I8 v[28:31], v[92:93], v[68:69], v[28:31]
GEMM_MMA_I8 v[16:19], v[90:91], v[66:67], v[16:19]
GEMM_MMA_I8 v[20:23], v[90:91], v[70:71], v[20:23]
GEMM_LDS_TO_REG v[88:91], v105, 6144
GEMM_MMA_I8 v[24:27], v[94:95], v[66:67], v[24:27]
GEMM_MMA_I8 v[28:31], v[94:95], v[70:71], v[28:31]
GEMM_LDS_TO_REG v[92:95], v105, 7168
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[32:35], v[80:81], v[64:65], v[32:35]
GEMM_MMA_I8 v[36:39], v[80:81], v[68:69], v[36:39]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[40:43], v[84:85], v[64:65], v[40:43]
GEMM_MMA_I8 v[44:47], v[84:85], v[68:69], v[44:47]
GEMM_MMA_I8 v[32:35], v[82:83], v[66:67], v[32:35]
GEMM_MMA_I8 v[36:39], v[82:83], v[70:71], v[36:39]
GEMM_MMA_I8 v[40:43], v[86:87], v[66:67], v[40:43]
GEMM_MMA_I8 v[44:47], v[86:87], v[70:71], v[44:47]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[48:51], v[88:89], v[64:65], v[48:51]
GEMM_MMA_I8 v[52:55], v[88:89], v[68:69], v[52:55]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[56:59], v[92:93], v[64:65], v[56:59]
GEMM_MMA_I8 v[60:63], v[92:93], v[68:69], v[60:63]
GEMM_MMA_I8 v[48:51], v[90:91], v[66:67], v[48:51]
GEMM_MMA_I8 v[52:55], v[90:91], v[70:71], v[52:55]
GEMM_MMA_I8 v[56:59], v[94:95], v[66:67], v[56:59]
GEMM_MMA_I8 v[60:63], v[94:95], v[70:71], v[60:63]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
v_add_u32_e32 v105, 8192, v103
GEMM_LDS_TO_REG v[80:83], v105, 0
GEMM_LDS_TO_REG v[84:87], v105, 1024
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_custom_skip_P
GEMM_W_GLOBAL_SADDR_TO_REG v[64:67], v98, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[68:71], v98, s[10:11], 1024
.L_custom_skip_P:
GEMM_LDS_TO_REG v[88:91], v105, 2048
GEMM_LDS_TO_REG v[92:95], v105, 3072
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_custom_skip_S
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v99, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v99, s19, v99
.L_custom_skip_S:
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[0:3], v[80:81], v[72:73], v[0:3]
GEMM_MMA_I8 v[4:7], v[80:81], v[76:77], v[4:7]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[8:11], v[84:85], v[72:73], v[8:11]
GEMM_MMA_I8 v[12:15], v[84:85], v[76:77], v[12:15]
GEMM_MMA_I8 v[0:3], v[82:83], v[74:75], v[0:3]
GEMM_MMA_I8 v[4:7], v[82:83], v[78:79], v[4:7]
GEMM_LDS_TO_REG v[80:83], v105, 4096
GEMM_MMA_I8 v[8:11], v[86:87], v[74:75], v[8:11]
GEMM_MMA_I8 v[12:15], v[86:87], v[78:79], v[12:15]
GEMM_LDS_TO_REG v[84:87], v105, 5120
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[16:19], v[88:89], v[72:73], v[16:19]
GEMM_MMA_I8 v[20:23], v[88:89], v[76:77], v[20:23]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[24:27], v[92:93], v[72:73], v[24:27]
GEMM_MMA_I8 v[28:31], v[92:93], v[76:77], v[28:31]
GEMM_MMA_I8 v[16:19], v[90:91], v[74:75], v[16:19]
GEMM_MMA_I8 v[20:23], v[90:91], v[78:79], v[20:23]
GEMM_LDS_TO_REG v[88:91], v105, 6144
GEMM_MMA_I8 v[24:27], v[94:95], v[74:75], v[24:27]
GEMM_MMA_I8 v[28:31], v[94:95], v[78:79], v[28:31]
GEMM_LDS_TO_REG v[92:95], v105, 7168
GEMM_WAIT_LGKM 3
GEMM_MMA_I8 v[32:35], v[80:81], v[72:73], v[32:35]
GEMM_MMA_I8 v[36:39], v[80:81], v[76:77], v[36:39]
GEMM_WAIT_LGKM 2
GEMM_MMA_I8 v[40:43], v[84:85], v[72:73], v[40:43]
GEMM_MMA_I8 v[44:47], v[84:85], v[76:77], v[44:47]
GEMM_MMA_I8 v[32:35], v[82:83], v[74:75], v[32:35]
GEMM_MMA_I8 v[36:39], v[82:83], v[78:79], v[36:39]
GEMM_MMA_I8 v[40:43], v[86:87], v[74:75], v[40:43]
GEMM_MMA_I8 v[44:47], v[86:87], v[78:79], v[44:47]
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[48:51], v[88:89], v[72:73], v[48:51]
GEMM_MMA_I8 v[52:55], v[88:89], v[76:77], v[52:55]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[56:59], v[92:93], v[72:73], v[56:59]
GEMM_MMA_I8 v[60:63], v[92:93], v[76:77], v[60:63]
GEMM_MMA_I8 v[48:51], v[90:91], v[74:75], v[48:51]
GEMM_MMA_I8 v[52:55], v[90:91], v[78:79], v[52:55]
GEMM_MMA_I8 v[56:59], v[94:95], v[74:75], v[56:59]
GEMM_MMA_I8 v[60:63], v[94:95], v[78:79], v[60:63]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v107, s13
v_lshrrev_b32_e32 v98, 4, v96
v_and_b32_e32 v98, 15, v98
v_lshrrev_b32_e32 v99, 8, v96
v_lshlrev_b32_e32 v99, 4, v99
v_lshlrev_b32_e32 v100, 5, v97
v_lshlrev_b32_e32 v100, 2, v100
v_add_u32_e32 v99, v100, v99
v_add_u32_e32 v98, s22, v98
v_add_u32_e32 v99, s23, v99
global_load_dwordx4 v[64:67], v99, s[2:3] offset:0
global_load_dwordx4 v[68:71], v99, s[2:3] offset:64
v_add_u32_e32 v103, 0, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_0
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v0, v74, v0
v_lshrrev_b32_e32 v74, 16, v0
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v74, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v1, v74, v1
v_lshrrev_b32_e32 v74, 16, v1
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v74, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v2, v74, v2
v_lshrrev_b32_e32 v74, 16, v2
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v74, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v3, v74, v3
v_lshrrev_b32_e32 v74, 16, v3
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v74, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[101:102], v[0:1], off offset:0 
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v4, v74, v4
v_lshrrev_b32_e32 v74, 16, v4
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v74, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v5, v74, v5
v_lshrrev_b32_e32 v74, 16, v5
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v74, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v6, v74, v6
v_lshrrev_b32_e32 v74, 16, v6
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v74, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v7, v74, v7
v_lshrrev_b32_e32 v74, 16, v7
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v74, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[101:102], v[4:5], off offset:32 
.L_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 16, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_1
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v8, v74, v8
v_lshrrev_b32_e32 v74, 16, v8
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v74, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v9, v74, v9
v_lshrrev_b32_e32 v74, 16, v9
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v74, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v10, v74, v10
v_lshrrev_b32_e32 v74, 16, v10
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v74, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v11, v74, v11
v_lshrrev_b32_e32 v74, 16, v11
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v74, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[101:102], v[8:9], off offset:0 
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v12, v74, v12
v_lshrrev_b32_e32 v74, 16, v12
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v74, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v13, v74, v13
v_lshrrev_b32_e32 v74, 16, v13
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v74, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v14, v74, v14
v_lshrrev_b32_e32 v74, 16, v14
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v74, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v15, v74, v15
v_lshrrev_b32_e32 v74, 16, v15
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v74, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[101:102], v[12:13], off offset:32 
.L_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 32, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_2
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v16, v74, v16
v_lshrrev_b32_e32 v74, 16, v16
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v74, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v17, v74, v17
v_lshrrev_b32_e32 v74, 16, v17
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v74, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v18, v74, v18
v_lshrrev_b32_e32 v74, 16, v18
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v74, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v19, v74, v19
v_lshrrev_b32_e32 v74, 16, v19
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v74, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[101:102], v[16:17], off offset:0 
v_cvt_f32_i32 v20, v20
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v20, v74, v20
v_lshrrev_b32_e32 v74, 16, v20
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v20, 0x7fff, v20
v_add_u32_e32 v20, v74, v20
v_cvt_f32_i32 v21, v21
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v21, v74, v21
v_lshrrev_b32_e32 v74, 16, v21
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v21, 0x7fff, v21
v_add_u32_e32 v21, v74, v21
v_cvt_f32_i32 v22, v22
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v22, v74, v22
v_lshrrev_b32_e32 v74, 16, v22
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v22, 0x7fff, v22
v_add_u32_e32 v22, v74, v22
v_cvt_f32_i32 v23, v23
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v23, v74, v23
v_lshrrev_b32_e32 v74, 16, v23
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v23, 0x7fff, v23
v_add_u32_e32 v23, v74, v23
v_lshrrev_b32_e32 v20, 16, v20
v_and_b32_e32 v21, 0xffff0000, v21
v_or_b32_e32 v20, v20, v21
v_lshrrev_b32_e32 v22, 16, v22
v_and_b32_e32 v23, 0xffff0000, v23
v_or_b32_e32 v21, v22, v23
global_store_dwordx2 v[101:102], v[20:21], off offset:32 
.L_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 48, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_3
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v24, v24
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v24, v74, v24
v_lshrrev_b32_e32 v74, 16, v24
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v24, 0x7fff, v24
v_add_u32_e32 v24, v74, v24
v_cvt_f32_i32 v25, v25
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v25, v74, v25
v_lshrrev_b32_e32 v74, 16, v25
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v25, 0x7fff, v25
v_add_u32_e32 v25, v74, v25
v_cvt_f32_i32 v26, v26
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v26, v74, v26
v_lshrrev_b32_e32 v74, 16, v26
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v26, 0x7fff, v26
v_add_u32_e32 v26, v74, v26
v_cvt_f32_i32 v27, v27
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v27, v74, v27
v_lshrrev_b32_e32 v74, 16, v27
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v27, 0x7fff, v27
v_add_u32_e32 v27, v74, v27
v_lshrrev_b32_e32 v24, 16, v24
v_and_b32_e32 v25, 0xffff0000, v25
v_or_b32_e32 v24, v24, v25
v_lshrrev_b32_e32 v26, 16, v26
v_and_b32_e32 v27, 0xffff0000, v27
v_or_b32_e32 v25, v26, v27
global_store_dwordx2 v[101:102], v[24:25], off offset:0 
v_cvt_f32_i32 v28, v28
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v28, v74, v28
v_lshrrev_b32_e32 v74, 16, v28
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v28, 0x7fff, v28
v_add_u32_e32 v28, v74, v28
v_cvt_f32_i32 v29, v29
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v29, v74, v29
v_lshrrev_b32_e32 v74, 16, v29
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v29, 0x7fff, v29
v_add_u32_e32 v29, v74, v29
v_cvt_f32_i32 v30, v30
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v30, v74, v30
v_lshrrev_b32_e32 v74, 16, v30
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v30, 0x7fff, v30
v_add_u32_e32 v30, v74, v30
v_cvt_f32_i32 v31, v31
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v31, v74, v31
v_lshrrev_b32_e32 v74, 16, v31
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v31, 0x7fff, v31
v_add_u32_e32 v31, v74, v31
v_lshrrev_b32_e32 v28, 16, v28
v_and_b32_e32 v29, 0xffff0000, v29
v_or_b32_e32 v28, v28, v29
v_lshrrev_b32_e32 v30, 16, v30
v_and_b32_e32 v31, 0xffff0000, v31
v_or_b32_e32 v29, v30, v31
global_store_dwordx2 v[101:102], v[28:29], off offset:32 
.L_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 64, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_4
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v32, v32
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v32, v74, v32
v_lshrrev_b32_e32 v74, 16, v32
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v32, 0x7fff, v32
v_add_u32_e32 v32, v74, v32
v_cvt_f32_i32 v33, v33
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v33, v74, v33
v_lshrrev_b32_e32 v74, 16, v33
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v33, 0x7fff, v33
v_add_u32_e32 v33, v74, v33
v_cvt_f32_i32 v34, v34
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v34, v74, v34
v_lshrrev_b32_e32 v74, 16, v34
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v34, 0x7fff, v34
v_add_u32_e32 v34, v74, v34
v_cvt_f32_i32 v35, v35
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v35, v74, v35
v_lshrrev_b32_e32 v74, 16, v35
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v35, 0x7fff, v35
v_add_u32_e32 v35, v74, v35
v_lshrrev_b32_e32 v32, 16, v32
v_and_b32_e32 v33, 0xffff0000, v33
v_or_b32_e32 v32, v32, v33
v_lshrrev_b32_e32 v34, 16, v34
v_and_b32_e32 v35, 0xffff0000, v35
v_or_b32_e32 v33, v34, v35
global_store_dwordx2 v[101:102], v[32:33], off offset:0 
v_cvt_f32_i32 v36, v36
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v36, v74, v36
v_lshrrev_b32_e32 v74, 16, v36
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v36, 0x7fff, v36
v_add_u32_e32 v36, v74, v36
v_cvt_f32_i32 v37, v37
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v37, v74, v37
v_lshrrev_b32_e32 v74, 16, v37
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v37, 0x7fff, v37
v_add_u32_e32 v37, v74, v37
v_cvt_f32_i32 v38, v38
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v38, v74, v38
v_lshrrev_b32_e32 v74, 16, v38
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v38, 0x7fff, v38
v_add_u32_e32 v38, v74, v38
v_cvt_f32_i32 v39, v39
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v39, v74, v39
v_lshrrev_b32_e32 v74, 16, v39
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v39, 0x7fff, v39
v_add_u32_e32 v39, v74, v39
v_lshrrev_b32_e32 v36, 16, v36
v_and_b32_e32 v37, 0xffff0000, v37
v_or_b32_e32 v36, v36, v37
v_lshrrev_b32_e32 v38, 16, v38
v_and_b32_e32 v39, 0xffff0000, v39
v_or_b32_e32 v37, v38, v39
global_store_dwordx2 v[101:102], v[36:37], off offset:32 
.L_store_skip_4:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 80, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_5
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v40, v40
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v40, v74, v40
v_lshrrev_b32_e32 v74, 16, v40
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v40, 0x7fff, v40
v_add_u32_e32 v40, v74, v40
v_cvt_f32_i32 v41, v41
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v41, v74, v41
v_lshrrev_b32_e32 v74, 16, v41
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v41, 0x7fff, v41
v_add_u32_e32 v41, v74, v41
v_cvt_f32_i32 v42, v42
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v42, v74, v42
v_lshrrev_b32_e32 v74, 16, v42
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v42, 0x7fff, v42
v_add_u32_e32 v42, v74, v42
v_cvt_f32_i32 v43, v43
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v43, v74, v43
v_lshrrev_b32_e32 v74, 16, v43
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v43, 0x7fff, v43
v_add_u32_e32 v43, v74, v43
v_lshrrev_b32_e32 v40, 16, v40
v_and_b32_e32 v41, 0xffff0000, v41
v_or_b32_e32 v40, v40, v41
v_lshrrev_b32_e32 v42, 16, v42
v_and_b32_e32 v43, 0xffff0000, v43
v_or_b32_e32 v41, v42, v43
global_store_dwordx2 v[101:102], v[40:41], off offset:0 
v_cvt_f32_i32 v44, v44
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v44, v74, v44
v_lshrrev_b32_e32 v74, 16, v44
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v44, 0x7fff, v44
v_add_u32_e32 v44, v74, v44
v_cvt_f32_i32 v45, v45
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v45, v74, v45
v_lshrrev_b32_e32 v74, 16, v45
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v45, 0x7fff, v45
v_add_u32_e32 v45, v74, v45
v_cvt_f32_i32 v46, v46
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v46, v74, v46
v_lshrrev_b32_e32 v74, 16, v46
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v46, 0x7fff, v46
v_add_u32_e32 v46, v74, v46
v_cvt_f32_i32 v47, v47
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v47, v74, v47
v_lshrrev_b32_e32 v74, 16, v47
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v47, 0x7fff, v47
v_add_u32_e32 v47, v74, v47
v_lshrrev_b32_e32 v44, 16, v44
v_and_b32_e32 v45, 0xffff0000, v45
v_or_b32_e32 v44, v44, v45
v_lshrrev_b32_e32 v46, 16, v46
v_and_b32_e32 v47, 0xffff0000, v47
v_or_b32_e32 v45, v46, v47
global_store_dwordx2 v[101:102], v[44:45], off offset:32 
.L_store_skip_5:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 96, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_6
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v48, v48
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v48, v74, v48
v_lshrrev_b32_e32 v74, 16, v48
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v48, 0x7fff, v48
v_add_u32_e32 v48, v74, v48
v_cvt_f32_i32 v49, v49
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v49, v74, v49
v_lshrrev_b32_e32 v74, 16, v49
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v49, 0x7fff, v49
v_add_u32_e32 v49, v74, v49
v_cvt_f32_i32 v50, v50
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v50, v74, v50
v_lshrrev_b32_e32 v74, 16, v50
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v50, 0x7fff, v50
v_add_u32_e32 v50, v74, v50
v_cvt_f32_i32 v51, v51
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v51, v74, v51
v_lshrrev_b32_e32 v74, 16, v51
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v51, 0x7fff, v51
v_add_u32_e32 v51, v74, v51
v_lshrrev_b32_e32 v48, 16, v48
v_and_b32_e32 v49, 0xffff0000, v49
v_or_b32_e32 v48, v48, v49
v_lshrrev_b32_e32 v50, 16, v50
v_and_b32_e32 v51, 0xffff0000, v51
v_or_b32_e32 v49, v50, v51
global_store_dwordx2 v[101:102], v[48:49], off offset:0 
v_cvt_f32_i32 v52, v52
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v52, v74, v52
v_lshrrev_b32_e32 v74, 16, v52
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v52, 0x7fff, v52
v_add_u32_e32 v52, v74, v52
v_cvt_f32_i32 v53, v53
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v53, v74, v53
v_lshrrev_b32_e32 v74, 16, v53
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v53, 0x7fff, v53
v_add_u32_e32 v53, v74, v53
v_cvt_f32_i32 v54, v54
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v54, v74, v54
v_lshrrev_b32_e32 v74, 16, v54
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v54, 0x7fff, v54
v_add_u32_e32 v54, v74, v54
v_cvt_f32_i32 v55, v55
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v55, v74, v55
v_lshrrev_b32_e32 v74, 16, v55
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v55, 0x7fff, v55
v_add_u32_e32 v55, v74, v55
v_lshrrev_b32_e32 v52, 16, v52
v_and_b32_e32 v53, 0xffff0000, v53
v_or_b32_e32 v52, v52, v53
v_lshrrev_b32_e32 v54, 16, v54
v_and_b32_e32 v55, 0xffff0000, v55
v_or_b32_e32 v53, v54, v55
global_store_dwordx2 v[101:102], v[52:53], off offset:32 
.L_store_skip_6:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v103, 112, v98
v_cmp_gt_u32_e32 vcc, s14, v103
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_7
v_lshlrev_b32_e32 v73, 2, v103
global_load_dword v72, v73, s[0:1]
v_mul_u32_u24_e32 v104, 28672, v103
v_add_u32_e32 v104, v99, v104
v_lshrrev_b32_e32 v104, 1, v104
v_add_co_u32_e32 v101, vcc, s12, v104
v_addc_co_u32_e32 v102, vcc, 0, v107, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v56, v56
v_mul_f32_e32 v74, v72, v64
v_mul_f32_e32 v56, v74, v56
v_lshrrev_b32_e32 v74, 16, v56
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v56, 0x7fff, v56
v_add_u32_e32 v56, v74, v56
v_cvt_f32_i32 v57, v57
v_mul_f32_e32 v74, v72, v65
v_mul_f32_e32 v57, v74, v57
v_lshrrev_b32_e32 v74, 16, v57
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v57, 0x7fff, v57
v_add_u32_e32 v57, v74, v57
v_cvt_f32_i32 v58, v58
v_mul_f32_e32 v74, v72, v66
v_mul_f32_e32 v58, v74, v58
v_lshrrev_b32_e32 v74, 16, v58
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v58, 0x7fff, v58
v_add_u32_e32 v58, v74, v58
v_cvt_f32_i32 v59, v59
v_mul_f32_e32 v74, v72, v67
v_mul_f32_e32 v59, v74, v59
v_lshrrev_b32_e32 v74, 16, v59
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v59, 0x7fff, v59
v_add_u32_e32 v59, v74, v59
v_lshrrev_b32_e32 v56, 16, v56
v_and_b32_e32 v57, 0xffff0000, v57
v_or_b32_e32 v56, v56, v57
v_lshrrev_b32_e32 v58, 16, v58
v_and_b32_e32 v59, 0xffff0000, v59
v_or_b32_e32 v57, v58, v59
global_store_dwordx2 v[101:102], v[56:57], off offset:0 
v_cvt_f32_i32 v60, v60
v_mul_f32_e32 v74, v72, v68
v_mul_f32_e32 v60, v74, v60
v_lshrrev_b32_e32 v74, 16, v60
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v60, 0x7fff, v60
v_add_u32_e32 v60, v74, v60
v_cvt_f32_i32 v61, v61
v_mul_f32_e32 v74, v72, v69
v_mul_f32_e32 v61, v74, v61
v_lshrrev_b32_e32 v74, 16, v61
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v61, 0x7fff, v61
v_add_u32_e32 v61, v74, v61
v_cvt_f32_i32 v62, v62
v_mul_f32_e32 v74, v72, v70
v_mul_f32_e32 v62, v74, v62
v_lshrrev_b32_e32 v74, 16, v62
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v62, 0x7fff, v62
v_add_u32_e32 v62, v74, v62
v_cvt_f32_i32 v63, v63
v_mul_f32_e32 v74, v72, v71
v_mul_f32_e32 v63, v74, v63
v_lshrrev_b32_e32 v74, 16, v63
v_and_b32_e32 v74, 1, v74
v_add_u32_e32 v63, 0x7fff, v63
v_add_u32_e32 v63, v74, v63
v_lshrrev_b32_e32 v60, 16, v60
v_and_b32_e32 v61, 0xffff0000, v61
v_or_b32_e32 v60, v60, v61
v_lshrrev_b32_e32 v62, 16, v62
v_and_b32_e32 v63, 0xffff0000, v63
v_or_b32_e32 v61, v62, v63
global_store_dwordx2 v[101:102], v[60:61], off offset:32 
.L_store_skip_7:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_func_end:
.size pw128x256w8_m, .L_func_end-pw128x256w8_m
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel pw128x256w8_m
.amdhsa_group_segment_fixed_size 16384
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
.amdhsa_next_free_vgpr 108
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
  .group_segment_fixed_size: 16384
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 512
  .name: pw128x256w8_m
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: pw128x256w8_m.kd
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
  .vgpr_count: 108
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
