; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.cliff_mix128_144_v1_n,#alloc,#execinstr
.protected cliff_mix128_144_v1_n
.globl cliff_mix128_144_v1_n
.p2align 8
.type cliff_mix128_144_v1_n,@function
cliff_mix128_144_v1_n:
s_mov_b32 s31, s6
s_mov_b32 s6, s7
s_mov_b32 s7, s31
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
GEMM_WAIT_LGKM 0
s_sub_u32 s30, s14, 1281
s_cmp_le_u32 s30, 127
s_cbranch_scc0 .L_mix_stop
s_lshr_b32 s30, s30, 4
s_add_u32 s30, s30, 1
s_cmp_lt_u32 s6, s30
s_cbranch_scc1 .L_mix_wide
.p2align 8
.L_mix_narrow:
v_and_b32_e32 v164, 63, v0
v_lshlrev_b32_e32 v164, 4, v164
v_lshrrev_b32_e32 v165, 6, v0
v_lshlrev_b32_e32 v167, 4, v0
v_lshlrev_b32_e32 v168, 10, v165
s_mov_b32 s16, 64
s_mov_b32 s17, 524288
s_lshl_b32 s22, s6, 7
s_lshl_b32 s24, s30, 4
s_add_u32 s22, s22, s24
s_lshl_b32 s23, s7, 11
s_lshl_b32 s20, s7, 15
s_lshl_b32 s21, s22, 6
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v166, 12, v165
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v166, v166, v164
v_add_u32_e32 v167, s20, v167
v_lshrrev_b32_e32 v169, 6, v167
v_lshrrev_b32_e32 v170, 1, v169
v_lshrrev_b32_e32 v174, 4, v167
v_xor_b32_e32 v170, v170, v174
v_and_b32_e32 v170, 3, v170
v_lshlrev_b32_e32 v170, 4, v170
v_mul_u32_u24_e32 v169, 5120, v169
v_add_u32_e32 v167, v169, v170
v_lshrrev_b32_e32 v171, 1, v0
v_lshrrev_b32_e32 v174, 4, v0
v_xor_b32_e32 v171, v171, v174
v_and_b32_e32 v171, 3, v171
v_lshlrev_b32_e32 v171, 4, v171
v_and_b32_e32 v174, 15, v0
v_lshlrev_b32_e32 v174, 6, v174
v_or_b32_e32 v171, v171, v174
v_mov_b32_e32 v175, s11
v_readfirstlane_b32 s26, v168
s_mov_b32 s27, 655360
s_mov_b32 s28, 1310720
s_mov_b32 s29, 1966080
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[128:131], v166, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[132:135], v166, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[136:139], v166, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[140:143], v166, s[10:11], 3072
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v167, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v167, s19, v167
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
v_mov_b32_e32 v64, 0
v_mov_b32_e32 v65, 0
v_mov_b32_e32 v66, 0
v_mov_b32_e32 v67, 0
v_mov_b32_e32 v68, 0
v_mov_b32_e32 v69, 0
v_mov_b32_e32 v70, 0
v_mov_b32_e32 v71, 0
v_mov_b32_e32 v72, 0
v_mov_b32_e32 v73, 0
v_mov_b32_e32 v74, 0
v_mov_b32_e32 v75, 0
v_mov_b32_e32 v76, 0
v_mov_b32_e32 v77, 0
v_mov_b32_e32 v78, 0
v_mov_b32_e32 v79, 0
v_mov_b32_e32 v80, 0
v_mov_b32_e32 v81, 0
v_mov_b32_e32 v82, 0
v_mov_b32_e32 v83, 0
v_mov_b32_e32 v84, 0
v_mov_b32_e32 v85, 0
v_mov_b32_e32 v86, 0
v_mov_b32_e32 v87, 0
v_mov_b32_e32 v88, 0
v_mov_b32_e32 v89, 0
v_mov_b32_e32 v90, 0
v_mov_b32_e32 v91, 0
v_mov_b32_e32 v92, 0
v_mov_b32_e32 v93, 0
v_mov_b32_e32 v94, 0
v_mov_b32_e32 v95, 0
v_mov_b32_e32 v96, 0
v_mov_b32_e32 v97, 0
v_mov_b32_e32 v98, 0
v_mov_b32_e32 v99, 0
v_mov_b32_e32 v100, 0
v_mov_b32_e32 v101, 0
v_mov_b32_e32 v102, 0
v_mov_b32_e32 v103, 0
v_mov_b32_e32 v104, 0
v_mov_b32_e32 v105, 0
v_mov_b32_e32 v106, 0
v_mov_b32_e32 v107, 0
v_mov_b32_e32 v108, 0
v_mov_b32_e32 v109, 0
v_mov_b32_e32 v110, 0
v_mov_b32_e32 v111, 0
v_mov_b32_e32 v112, 0
v_mov_b32_e32 v113, 0
v_mov_b32_e32 v114, 0
v_mov_b32_e32 v115, 0
v_mov_b32_e32 v116, 0
v_mov_b32_e32 v117, 0
v_mov_b32_e32 v118, 0
v_mov_b32_e32 v119, 0
v_mov_b32_e32 v120, 0
v_mov_b32_e32 v121, 0
v_mov_b32_e32 v122, 0
v_mov_b32_e32 v123, 0
v_mov_b32_e32 v124, 0
v_mov_b32_e32 v125, 0
v_mov_b32_e32 v126, 0
v_mov_b32_e32 v127, 0
s_mov_b32 s24, 40
.p2align 5
.L_narrow_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
v_add_u32_e32 v173, 0, v171
GEMM_LDS_TO_REG v[160:163], v173, 0
GEMM_W_GLOBAL_SADDR_TO_REG v[144:147], v166, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[148:151], v166, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[152:155], v166, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[156:159], v166, s[10:11], 3072
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v167, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v167, s19, v167
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[0:3], v[160:161], v[128:129], v[0:3]
GEMM_MMA_I8 v[4:7], v[160:161], v[132:133], v[4:7]
GEMM_MMA_I8 v[8:11], v[160:161], v[136:137], v[8:11]
GEMM_MMA_I8 v[12:15], v[160:161], v[140:141], v[12:15]
GEMM_MMA_I8 v[0:3], v[162:163], v[130:131], v[0:3]
GEMM_MMA_I8 v[4:7], v[162:163], v[134:135], v[4:7]
GEMM_MMA_I8 v[8:11], v[162:163], v[138:139], v[8:11]
GEMM_MMA_I8 v[12:15], v[162:163], v[142:143], v[12:15]
GEMM_LDS_TO_REG v[160:163], v173, 1024
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[160:161], v[128:129], v[16:19]
GEMM_MMA_I8 v[20:23], v[160:161], v[132:133], v[20:23]
GEMM_MMA_I8 v[24:27], v[160:161], v[136:137], v[24:27]
GEMM_MMA_I8 v[28:31], v[160:161], v[140:141], v[28:31]
GEMM_MMA_I8 v[16:19], v[162:163], v[130:131], v[16:19]
GEMM_MMA_I8 v[20:23], v[162:163], v[134:135], v[20:23]
GEMM_MMA_I8 v[24:27], v[162:163], v[138:139], v[24:27]
GEMM_MMA_I8 v[28:31], v[162:163], v[142:143], v[28:31]
GEMM_LDS_TO_REG v[160:163], v173, 2048
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[32:35], v[160:161], v[128:129], v[32:35]
GEMM_MMA_I8 v[36:39], v[160:161], v[132:133], v[36:39]
GEMM_MMA_I8 v[40:43], v[160:161], v[136:137], v[40:43]
GEMM_MMA_I8 v[44:47], v[160:161], v[140:141], v[44:47]
GEMM_MMA_I8 v[32:35], v[162:163], v[130:131], v[32:35]
GEMM_MMA_I8 v[36:39], v[162:163], v[134:135], v[36:39]
GEMM_MMA_I8 v[40:43], v[162:163], v[138:139], v[40:43]
GEMM_MMA_I8 v[44:47], v[162:163], v[142:143], v[44:47]
GEMM_LDS_TO_REG v[160:163], v173, 3072
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[48:51], v[160:161], v[128:129], v[48:51]
GEMM_MMA_I8 v[52:55], v[160:161], v[132:133], v[52:55]
GEMM_MMA_I8 v[56:59], v[160:161], v[136:137], v[56:59]
GEMM_MMA_I8 v[60:63], v[160:161], v[140:141], v[60:63]
GEMM_MMA_I8 v[48:51], v[162:163], v[130:131], v[48:51]
GEMM_MMA_I8 v[52:55], v[162:163], v[134:135], v[52:55]
GEMM_MMA_I8 v[56:59], v[162:163], v[138:139], v[56:59]
GEMM_MMA_I8 v[60:63], v[162:163], v[142:143], v[60:63]
GEMM_LDS_TO_REG v[160:163], v173, 4096
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[64:67], v[160:161], v[128:129], v[64:67]
GEMM_MMA_I8 v[68:71], v[160:161], v[132:133], v[68:71]
GEMM_MMA_I8 v[72:75], v[160:161], v[136:137], v[72:75]
GEMM_MMA_I8 v[76:79], v[160:161], v[140:141], v[76:79]
GEMM_MMA_I8 v[64:67], v[162:163], v[130:131], v[64:67]
GEMM_MMA_I8 v[68:71], v[162:163], v[134:135], v[68:71]
GEMM_MMA_I8 v[72:75], v[162:163], v[138:139], v[72:75]
GEMM_MMA_I8 v[76:79], v[162:163], v[142:143], v[76:79]
GEMM_LDS_TO_REG v[160:163], v173, 5120
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[80:83], v[160:161], v[128:129], v[80:83]
GEMM_MMA_I8 v[84:87], v[160:161], v[132:133], v[84:87]
GEMM_MMA_I8 v[88:91], v[160:161], v[136:137], v[88:91]
GEMM_MMA_I8 v[92:95], v[160:161], v[140:141], v[92:95]
GEMM_MMA_I8 v[80:83], v[162:163], v[130:131], v[80:83]
GEMM_MMA_I8 v[84:87], v[162:163], v[134:135], v[84:87]
GEMM_MMA_I8 v[88:91], v[162:163], v[138:139], v[88:91]
GEMM_MMA_I8 v[92:95], v[162:163], v[142:143], v[92:95]
GEMM_LDS_TO_REG v[160:163], v173, 6144
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[96:99], v[160:161], v[128:129], v[96:99]
GEMM_MMA_I8 v[100:103], v[160:161], v[132:133], v[100:103]
GEMM_MMA_I8 v[104:107], v[160:161], v[136:137], v[104:107]
GEMM_MMA_I8 v[108:111], v[160:161], v[140:141], v[108:111]
GEMM_MMA_I8 v[96:99], v[162:163], v[130:131], v[96:99]
GEMM_MMA_I8 v[100:103], v[162:163], v[134:135], v[100:103]
GEMM_MMA_I8 v[104:107], v[162:163], v[138:139], v[104:107]
GEMM_MMA_I8 v[108:111], v[162:163], v[142:143], v[108:111]
GEMM_LDS_TO_REG v[160:163], v173, 7168
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[112:115], v[160:161], v[128:129], v[112:115]
GEMM_MMA_I8 v[116:119], v[160:161], v[132:133], v[116:119]
GEMM_MMA_I8 v[120:123], v[160:161], v[136:137], v[120:123]
GEMM_MMA_I8 v[124:127], v[160:161], v[140:141], v[124:127]
GEMM_MMA_I8 v[112:115], v[162:163], v[130:131], v[112:115]
GEMM_MMA_I8 v[116:119], v[162:163], v[134:135], v[116:119]
GEMM_MMA_I8 v[120:123], v[162:163], v[138:139], v[120:123]
GEMM_MMA_I8 v[124:127], v[162:163], v[142:143], v[124:127]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
v_add_u32_e32 v173, 8192, v171
GEMM_LDS_TO_REG v[160:163], v173, 0
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_narrow_custom_skip_P
GEMM_W_GLOBAL_SADDR_TO_REG v[128:131], v166, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[132:135], v166, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[136:139], v166, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[140:143], v166, s[10:11], 3072
.L_narrow_custom_skip_P:
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_narrow_custom_skip_S
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v167, s[0:3], 0
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v167, s19, v167
.L_narrow_custom_skip_S:
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[0:3], v[160:161], v[144:145], v[0:3]
GEMM_MMA_I8 v[4:7], v[160:161], v[148:149], v[4:7]
GEMM_MMA_I8 v[8:11], v[160:161], v[152:153], v[8:11]
GEMM_MMA_I8 v[12:15], v[160:161], v[156:157], v[12:15]
GEMM_MMA_I8 v[0:3], v[162:163], v[146:147], v[0:3]
GEMM_MMA_I8 v[4:7], v[162:163], v[150:151], v[4:7]
GEMM_MMA_I8 v[8:11], v[162:163], v[154:155], v[8:11]
GEMM_MMA_I8 v[12:15], v[162:163], v[158:159], v[12:15]
GEMM_LDS_TO_REG v[160:163], v173, 1024
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[160:161], v[144:145], v[16:19]
GEMM_MMA_I8 v[20:23], v[160:161], v[148:149], v[20:23]
GEMM_MMA_I8 v[24:27], v[160:161], v[152:153], v[24:27]
GEMM_MMA_I8 v[28:31], v[160:161], v[156:157], v[28:31]
GEMM_MMA_I8 v[16:19], v[162:163], v[146:147], v[16:19]
GEMM_MMA_I8 v[20:23], v[162:163], v[150:151], v[20:23]
GEMM_MMA_I8 v[24:27], v[162:163], v[154:155], v[24:27]
GEMM_MMA_I8 v[28:31], v[162:163], v[158:159], v[28:31]
GEMM_LDS_TO_REG v[160:163], v173, 2048
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[32:35], v[160:161], v[144:145], v[32:35]
GEMM_MMA_I8 v[36:39], v[160:161], v[148:149], v[36:39]
GEMM_MMA_I8 v[40:43], v[160:161], v[152:153], v[40:43]
GEMM_MMA_I8 v[44:47], v[160:161], v[156:157], v[44:47]
GEMM_MMA_I8 v[32:35], v[162:163], v[146:147], v[32:35]
GEMM_MMA_I8 v[36:39], v[162:163], v[150:151], v[36:39]
GEMM_MMA_I8 v[40:43], v[162:163], v[154:155], v[40:43]
GEMM_MMA_I8 v[44:47], v[162:163], v[158:159], v[44:47]
GEMM_LDS_TO_REG v[160:163], v173, 3072
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[48:51], v[160:161], v[144:145], v[48:51]
GEMM_MMA_I8 v[52:55], v[160:161], v[148:149], v[52:55]
GEMM_MMA_I8 v[56:59], v[160:161], v[152:153], v[56:59]
GEMM_MMA_I8 v[60:63], v[160:161], v[156:157], v[60:63]
GEMM_MMA_I8 v[48:51], v[162:163], v[146:147], v[48:51]
GEMM_MMA_I8 v[52:55], v[162:163], v[150:151], v[52:55]
GEMM_MMA_I8 v[56:59], v[162:163], v[154:155], v[56:59]
GEMM_MMA_I8 v[60:63], v[162:163], v[158:159], v[60:63]
GEMM_LDS_TO_REG v[160:163], v173, 4096
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[64:67], v[160:161], v[144:145], v[64:67]
GEMM_MMA_I8 v[68:71], v[160:161], v[148:149], v[68:71]
GEMM_MMA_I8 v[72:75], v[160:161], v[152:153], v[72:75]
GEMM_MMA_I8 v[76:79], v[160:161], v[156:157], v[76:79]
GEMM_MMA_I8 v[64:67], v[162:163], v[146:147], v[64:67]
GEMM_MMA_I8 v[68:71], v[162:163], v[150:151], v[68:71]
GEMM_MMA_I8 v[72:75], v[162:163], v[154:155], v[72:75]
GEMM_MMA_I8 v[76:79], v[162:163], v[158:159], v[76:79]
GEMM_LDS_TO_REG v[160:163], v173, 5120
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[80:83], v[160:161], v[144:145], v[80:83]
GEMM_MMA_I8 v[84:87], v[160:161], v[148:149], v[84:87]
GEMM_MMA_I8 v[88:91], v[160:161], v[152:153], v[88:91]
GEMM_MMA_I8 v[92:95], v[160:161], v[156:157], v[92:95]
GEMM_MMA_I8 v[80:83], v[162:163], v[146:147], v[80:83]
GEMM_MMA_I8 v[84:87], v[162:163], v[150:151], v[84:87]
GEMM_MMA_I8 v[88:91], v[162:163], v[154:155], v[88:91]
GEMM_MMA_I8 v[92:95], v[162:163], v[158:159], v[92:95]
GEMM_LDS_TO_REG v[160:163], v173, 6144
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[96:99], v[160:161], v[144:145], v[96:99]
GEMM_MMA_I8 v[100:103], v[160:161], v[148:149], v[100:103]
GEMM_MMA_I8 v[104:107], v[160:161], v[152:153], v[104:107]
GEMM_MMA_I8 v[108:111], v[160:161], v[156:157], v[108:111]
GEMM_MMA_I8 v[96:99], v[162:163], v[146:147], v[96:99]
GEMM_MMA_I8 v[100:103], v[162:163], v[150:151], v[100:103]
GEMM_MMA_I8 v[104:107], v[162:163], v[154:155], v[104:107]
GEMM_MMA_I8 v[108:111], v[162:163], v[158:159], v[108:111]
GEMM_LDS_TO_REG v[160:163], v173, 7168
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[112:115], v[160:161], v[144:145], v[112:115]
GEMM_MMA_I8 v[116:119], v[160:161], v[148:149], v[116:119]
GEMM_MMA_I8 v[120:123], v[160:161], v[152:153], v[120:123]
GEMM_MMA_I8 v[124:127], v[160:161], v[156:157], v[124:127]
GEMM_MMA_I8 v[112:115], v[162:163], v[146:147], v[112:115]
GEMM_MMA_I8 v[116:119], v[162:163], v[150:151], v[116:119]
GEMM_MMA_I8 v[120:123], v[162:163], v[154:155], v[120:123]
GEMM_MMA_I8 v[124:127], v[162:163], v[158:159], v[124:127]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_narrow_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v175, s13
v_lshrrev_b32_e32 v166, 4, v164
v_and_b32_e32 v166, 15, v166
v_lshrrev_b32_e32 v167, 8, v164
v_lshlrev_b32_e32 v167, 4, v167
v_lshlrev_b32_e32 v168, 6, v165
v_lshlrev_b32_e32 v168, 2, v168
v_add_u32_e32 v167, v168, v167
v_add_u32_e32 v166, s22, v166
v_add_u32_e32 v167, s23, v167
global_load_dwordx4 v[128:131], v167, s[2:3] offset:0
global_load_dwordx4 v[132:135], v167, s[2:3] offset:64
global_load_dwordx4 v[136:139], v167, s[2:3] offset:128
global_load_dwordx4 v[140:143], v167, s[2:3] offset:192
v_add_u32_e32 v171, 0, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_0
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v0, v146, v0
v_lshrrev_b32_e32 v146, 16, v0
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v146, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v1, v146, v1
v_lshrrev_b32_e32 v146, 16, v1
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v146, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v2, v146, v2
v_lshrrev_b32_e32 v146, 16, v2
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v146, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v3, v146, v3
v_lshrrev_b32_e32 v146, 16, v3
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v146, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[169:170], v[0:1], off offset:0 
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v4, v146, v4
v_lshrrev_b32_e32 v146, 16, v4
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v146, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v5, v146, v5
v_lshrrev_b32_e32 v146, 16, v5
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v146, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v6, v146, v6
v_lshrrev_b32_e32 v146, 16, v6
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v146, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v7, v146, v7
v_lshrrev_b32_e32 v146, 16, v7
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v146, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[169:170], v[4:5], off offset:32 
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v8, v146, v8
v_lshrrev_b32_e32 v146, 16, v8
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v146, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v9, v146, v9
v_lshrrev_b32_e32 v146, 16, v9
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v146, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v10, v146, v10
v_lshrrev_b32_e32 v146, 16, v10
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v146, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v11, v146, v11
v_lshrrev_b32_e32 v146, 16, v11
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v146, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[169:170], v[8:9], off offset:64 
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v12, v146, v12
v_lshrrev_b32_e32 v146, 16, v12
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v146, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v13, v146, v13
v_lshrrev_b32_e32 v146, 16, v13
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v146, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v14, v146, v14
v_lshrrev_b32_e32 v146, 16, v14
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v146, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v15, v146, v15
v_lshrrev_b32_e32 v146, 16, v15
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v146, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[169:170], v[12:13], off offset:96 
.L_narrow_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 16, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_1
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v16, v146, v16
v_lshrrev_b32_e32 v146, 16, v16
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v146, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v17, v146, v17
v_lshrrev_b32_e32 v146, 16, v17
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v146, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v18, v146, v18
v_lshrrev_b32_e32 v146, 16, v18
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v146, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v19, v146, v19
v_lshrrev_b32_e32 v146, 16, v19
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v146, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[169:170], v[16:17], off offset:0 
v_cvt_f32_i32 v20, v20
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v20, v146, v20
v_lshrrev_b32_e32 v146, 16, v20
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v20, 0x7fff, v20
v_add_u32_e32 v20, v146, v20
v_cvt_f32_i32 v21, v21
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v21, v146, v21
v_lshrrev_b32_e32 v146, 16, v21
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v21, 0x7fff, v21
v_add_u32_e32 v21, v146, v21
v_cvt_f32_i32 v22, v22
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v22, v146, v22
v_lshrrev_b32_e32 v146, 16, v22
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v22, 0x7fff, v22
v_add_u32_e32 v22, v146, v22
v_cvt_f32_i32 v23, v23
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v23, v146, v23
v_lshrrev_b32_e32 v146, 16, v23
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v23, 0x7fff, v23
v_add_u32_e32 v23, v146, v23
v_lshrrev_b32_e32 v20, 16, v20
v_and_b32_e32 v21, 0xffff0000, v21
v_or_b32_e32 v20, v20, v21
v_lshrrev_b32_e32 v22, 16, v22
v_and_b32_e32 v23, 0xffff0000, v23
v_or_b32_e32 v21, v22, v23
global_store_dwordx2 v[169:170], v[20:21], off offset:32 
v_cvt_f32_i32 v24, v24
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v24, v146, v24
v_lshrrev_b32_e32 v146, 16, v24
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v24, 0x7fff, v24
v_add_u32_e32 v24, v146, v24
v_cvt_f32_i32 v25, v25
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v25, v146, v25
v_lshrrev_b32_e32 v146, 16, v25
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v25, 0x7fff, v25
v_add_u32_e32 v25, v146, v25
v_cvt_f32_i32 v26, v26
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v26, v146, v26
v_lshrrev_b32_e32 v146, 16, v26
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v26, 0x7fff, v26
v_add_u32_e32 v26, v146, v26
v_cvt_f32_i32 v27, v27
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v27, v146, v27
v_lshrrev_b32_e32 v146, 16, v27
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v27, 0x7fff, v27
v_add_u32_e32 v27, v146, v27
v_lshrrev_b32_e32 v24, 16, v24
v_and_b32_e32 v25, 0xffff0000, v25
v_or_b32_e32 v24, v24, v25
v_lshrrev_b32_e32 v26, 16, v26
v_and_b32_e32 v27, 0xffff0000, v27
v_or_b32_e32 v25, v26, v27
global_store_dwordx2 v[169:170], v[24:25], off offset:64 
v_cvt_f32_i32 v28, v28
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v28, v146, v28
v_lshrrev_b32_e32 v146, 16, v28
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v28, 0x7fff, v28
v_add_u32_e32 v28, v146, v28
v_cvt_f32_i32 v29, v29
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v29, v146, v29
v_lshrrev_b32_e32 v146, 16, v29
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v29, 0x7fff, v29
v_add_u32_e32 v29, v146, v29
v_cvt_f32_i32 v30, v30
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v30, v146, v30
v_lshrrev_b32_e32 v146, 16, v30
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v30, 0x7fff, v30
v_add_u32_e32 v30, v146, v30
v_cvt_f32_i32 v31, v31
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v31, v146, v31
v_lshrrev_b32_e32 v146, 16, v31
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v31, 0x7fff, v31
v_add_u32_e32 v31, v146, v31
v_lshrrev_b32_e32 v28, 16, v28
v_and_b32_e32 v29, 0xffff0000, v29
v_or_b32_e32 v28, v28, v29
v_lshrrev_b32_e32 v30, 16, v30
v_and_b32_e32 v31, 0xffff0000, v31
v_or_b32_e32 v29, v30, v31
global_store_dwordx2 v[169:170], v[28:29], off offset:96 
.L_narrow_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 32, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_2
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v32, v32
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v32, v146, v32
v_lshrrev_b32_e32 v146, 16, v32
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v32, 0x7fff, v32
v_add_u32_e32 v32, v146, v32
v_cvt_f32_i32 v33, v33
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v33, v146, v33
v_lshrrev_b32_e32 v146, 16, v33
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v33, 0x7fff, v33
v_add_u32_e32 v33, v146, v33
v_cvt_f32_i32 v34, v34
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v34, v146, v34
v_lshrrev_b32_e32 v146, 16, v34
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v34, 0x7fff, v34
v_add_u32_e32 v34, v146, v34
v_cvt_f32_i32 v35, v35
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v35, v146, v35
v_lshrrev_b32_e32 v146, 16, v35
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v35, 0x7fff, v35
v_add_u32_e32 v35, v146, v35
v_lshrrev_b32_e32 v32, 16, v32
v_and_b32_e32 v33, 0xffff0000, v33
v_or_b32_e32 v32, v32, v33
v_lshrrev_b32_e32 v34, 16, v34
v_and_b32_e32 v35, 0xffff0000, v35
v_or_b32_e32 v33, v34, v35
global_store_dwordx2 v[169:170], v[32:33], off offset:0 
v_cvt_f32_i32 v36, v36
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v36, v146, v36
v_lshrrev_b32_e32 v146, 16, v36
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v36, 0x7fff, v36
v_add_u32_e32 v36, v146, v36
v_cvt_f32_i32 v37, v37
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v37, v146, v37
v_lshrrev_b32_e32 v146, 16, v37
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v37, 0x7fff, v37
v_add_u32_e32 v37, v146, v37
v_cvt_f32_i32 v38, v38
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v38, v146, v38
v_lshrrev_b32_e32 v146, 16, v38
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v38, 0x7fff, v38
v_add_u32_e32 v38, v146, v38
v_cvt_f32_i32 v39, v39
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v39, v146, v39
v_lshrrev_b32_e32 v146, 16, v39
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v39, 0x7fff, v39
v_add_u32_e32 v39, v146, v39
v_lshrrev_b32_e32 v36, 16, v36
v_and_b32_e32 v37, 0xffff0000, v37
v_or_b32_e32 v36, v36, v37
v_lshrrev_b32_e32 v38, 16, v38
v_and_b32_e32 v39, 0xffff0000, v39
v_or_b32_e32 v37, v38, v39
global_store_dwordx2 v[169:170], v[36:37], off offset:32 
v_cvt_f32_i32 v40, v40
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v40, v146, v40
v_lshrrev_b32_e32 v146, 16, v40
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v40, 0x7fff, v40
v_add_u32_e32 v40, v146, v40
v_cvt_f32_i32 v41, v41
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v41, v146, v41
v_lshrrev_b32_e32 v146, 16, v41
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v41, 0x7fff, v41
v_add_u32_e32 v41, v146, v41
v_cvt_f32_i32 v42, v42
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v42, v146, v42
v_lshrrev_b32_e32 v146, 16, v42
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v42, 0x7fff, v42
v_add_u32_e32 v42, v146, v42
v_cvt_f32_i32 v43, v43
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v43, v146, v43
v_lshrrev_b32_e32 v146, 16, v43
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v43, 0x7fff, v43
v_add_u32_e32 v43, v146, v43
v_lshrrev_b32_e32 v40, 16, v40
v_and_b32_e32 v41, 0xffff0000, v41
v_or_b32_e32 v40, v40, v41
v_lshrrev_b32_e32 v42, 16, v42
v_and_b32_e32 v43, 0xffff0000, v43
v_or_b32_e32 v41, v42, v43
global_store_dwordx2 v[169:170], v[40:41], off offset:64 
v_cvt_f32_i32 v44, v44
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v44, v146, v44
v_lshrrev_b32_e32 v146, 16, v44
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v44, 0x7fff, v44
v_add_u32_e32 v44, v146, v44
v_cvt_f32_i32 v45, v45
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v45, v146, v45
v_lshrrev_b32_e32 v146, 16, v45
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v45, 0x7fff, v45
v_add_u32_e32 v45, v146, v45
v_cvt_f32_i32 v46, v46
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v46, v146, v46
v_lshrrev_b32_e32 v146, 16, v46
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v46, 0x7fff, v46
v_add_u32_e32 v46, v146, v46
v_cvt_f32_i32 v47, v47
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v47, v146, v47
v_lshrrev_b32_e32 v146, 16, v47
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v47, 0x7fff, v47
v_add_u32_e32 v47, v146, v47
v_lshrrev_b32_e32 v44, 16, v44
v_and_b32_e32 v45, 0xffff0000, v45
v_or_b32_e32 v44, v44, v45
v_lshrrev_b32_e32 v46, 16, v46
v_and_b32_e32 v47, 0xffff0000, v47
v_or_b32_e32 v45, v46, v47
global_store_dwordx2 v[169:170], v[44:45], off offset:96 
.L_narrow_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 48, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_3
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v48, v48
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v48, v146, v48
v_lshrrev_b32_e32 v146, 16, v48
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v48, 0x7fff, v48
v_add_u32_e32 v48, v146, v48
v_cvt_f32_i32 v49, v49
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v49, v146, v49
v_lshrrev_b32_e32 v146, 16, v49
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v49, 0x7fff, v49
v_add_u32_e32 v49, v146, v49
v_cvt_f32_i32 v50, v50
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v50, v146, v50
v_lshrrev_b32_e32 v146, 16, v50
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v50, 0x7fff, v50
v_add_u32_e32 v50, v146, v50
v_cvt_f32_i32 v51, v51
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v51, v146, v51
v_lshrrev_b32_e32 v146, 16, v51
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v51, 0x7fff, v51
v_add_u32_e32 v51, v146, v51
v_lshrrev_b32_e32 v48, 16, v48
v_and_b32_e32 v49, 0xffff0000, v49
v_or_b32_e32 v48, v48, v49
v_lshrrev_b32_e32 v50, 16, v50
v_and_b32_e32 v51, 0xffff0000, v51
v_or_b32_e32 v49, v50, v51
global_store_dwordx2 v[169:170], v[48:49], off offset:0 
v_cvt_f32_i32 v52, v52
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v52, v146, v52
v_lshrrev_b32_e32 v146, 16, v52
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v52, 0x7fff, v52
v_add_u32_e32 v52, v146, v52
v_cvt_f32_i32 v53, v53
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v53, v146, v53
v_lshrrev_b32_e32 v146, 16, v53
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v53, 0x7fff, v53
v_add_u32_e32 v53, v146, v53
v_cvt_f32_i32 v54, v54
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v54, v146, v54
v_lshrrev_b32_e32 v146, 16, v54
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v54, 0x7fff, v54
v_add_u32_e32 v54, v146, v54
v_cvt_f32_i32 v55, v55
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v55, v146, v55
v_lshrrev_b32_e32 v146, 16, v55
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v55, 0x7fff, v55
v_add_u32_e32 v55, v146, v55
v_lshrrev_b32_e32 v52, 16, v52
v_and_b32_e32 v53, 0xffff0000, v53
v_or_b32_e32 v52, v52, v53
v_lshrrev_b32_e32 v54, 16, v54
v_and_b32_e32 v55, 0xffff0000, v55
v_or_b32_e32 v53, v54, v55
global_store_dwordx2 v[169:170], v[52:53], off offset:32 
v_cvt_f32_i32 v56, v56
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v56, v146, v56
v_lshrrev_b32_e32 v146, 16, v56
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v56, 0x7fff, v56
v_add_u32_e32 v56, v146, v56
v_cvt_f32_i32 v57, v57
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v57, v146, v57
v_lshrrev_b32_e32 v146, 16, v57
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v57, 0x7fff, v57
v_add_u32_e32 v57, v146, v57
v_cvt_f32_i32 v58, v58
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v58, v146, v58
v_lshrrev_b32_e32 v146, 16, v58
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v58, 0x7fff, v58
v_add_u32_e32 v58, v146, v58
v_cvt_f32_i32 v59, v59
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v59, v146, v59
v_lshrrev_b32_e32 v146, 16, v59
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v59, 0x7fff, v59
v_add_u32_e32 v59, v146, v59
v_lshrrev_b32_e32 v56, 16, v56
v_and_b32_e32 v57, 0xffff0000, v57
v_or_b32_e32 v56, v56, v57
v_lshrrev_b32_e32 v58, 16, v58
v_and_b32_e32 v59, 0xffff0000, v59
v_or_b32_e32 v57, v58, v59
global_store_dwordx2 v[169:170], v[56:57], off offset:64 
v_cvt_f32_i32 v60, v60
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v60, v146, v60
v_lshrrev_b32_e32 v146, 16, v60
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v60, 0x7fff, v60
v_add_u32_e32 v60, v146, v60
v_cvt_f32_i32 v61, v61
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v61, v146, v61
v_lshrrev_b32_e32 v146, 16, v61
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v61, 0x7fff, v61
v_add_u32_e32 v61, v146, v61
v_cvt_f32_i32 v62, v62
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v62, v146, v62
v_lshrrev_b32_e32 v146, 16, v62
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v62, 0x7fff, v62
v_add_u32_e32 v62, v146, v62
v_cvt_f32_i32 v63, v63
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v63, v146, v63
v_lshrrev_b32_e32 v146, 16, v63
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v63, 0x7fff, v63
v_add_u32_e32 v63, v146, v63
v_lshrrev_b32_e32 v60, 16, v60
v_and_b32_e32 v61, 0xffff0000, v61
v_or_b32_e32 v60, v60, v61
v_lshrrev_b32_e32 v62, 16, v62
v_and_b32_e32 v63, 0xffff0000, v63
v_or_b32_e32 v61, v62, v63
global_store_dwordx2 v[169:170], v[60:61], off offset:96 
.L_narrow_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 64, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_4
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v64, v64
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v64, v146, v64
v_lshrrev_b32_e32 v146, 16, v64
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v64, 0x7fff, v64
v_add_u32_e32 v64, v146, v64
v_cvt_f32_i32 v65, v65
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v65, v146, v65
v_lshrrev_b32_e32 v146, 16, v65
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v65, 0x7fff, v65
v_add_u32_e32 v65, v146, v65
v_cvt_f32_i32 v66, v66
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v66, v146, v66
v_lshrrev_b32_e32 v146, 16, v66
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v66, 0x7fff, v66
v_add_u32_e32 v66, v146, v66
v_cvt_f32_i32 v67, v67
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v67, v146, v67
v_lshrrev_b32_e32 v146, 16, v67
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v67, 0x7fff, v67
v_add_u32_e32 v67, v146, v67
v_lshrrev_b32_e32 v64, 16, v64
v_and_b32_e32 v65, 0xffff0000, v65
v_or_b32_e32 v64, v64, v65
v_lshrrev_b32_e32 v66, 16, v66
v_and_b32_e32 v67, 0xffff0000, v67
v_or_b32_e32 v65, v66, v67
global_store_dwordx2 v[169:170], v[64:65], off offset:0 
v_cvt_f32_i32 v68, v68
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v68, v146, v68
v_lshrrev_b32_e32 v146, 16, v68
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v68, 0x7fff, v68
v_add_u32_e32 v68, v146, v68
v_cvt_f32_i32 v69, v69
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v69, v146, v69
v_lshrrev_b32_e32 v146, 16, v69
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v69, 0x7fff, v69
v_add_u32_e32 v69, v146, v69
v_cvt_f32_i32 v70, v70
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v70, v146, v70
v_lshrrev_b32_e32 v146, 16, v70
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v70, 0x7fff, v70
v_add_u32_e32 v70, v146, v70
v_cvt_f32_i32 v71, v71
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v71, v146, v71
v_lshrrev_b32_e32 v146, 16, v71
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v71, 0x7fff, v71
v_add_u32_e32 v71, v146, v71
v_lshrrev_b32_e32 v68, 16, v68
v_and_b32_e32 v69, 0xffff0000, v69
v_or_b32_e32 v68, v68, v69
v_lshrrev_b32_e32 v70, 16, v70
v_and_b32_e32 v71, 0xffff0000, v71
v_or_b32_e32 v69, v70, v71
global_store_dwordx2 v[169:170], v[68:69], off offset:32 
v_cvt_f32_i32 v72, v72
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v72, v146, v72
v_lshrrev_b32_e32 v146, 16, v72
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v72, 0x7fff, v72
v_add_u32_e32 v72, v146, v72
v_cvt_f32_i32 v73, v73
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v73, v146, v73
v_lshrrev_b32_e32 v146, 16, v73
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v73, 0x7fff, v73
v_add_u32_e32 v73, v146, v73
v_cvt_f32_i32 v74, v74
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v74, v146, v74
v_lshrrev_b32_e32 v146, 16, v74
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v74, 0x7fff, v74
v_add_u32_e32 v74, v146, v74
v_cvt_f32_i32 v75, v75
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v75, v146, v75
v_lshrrev_b32_e32 v146, 16, v75
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v75, 0x7fff, v75
v_add_u32_e32 v75, v146, v75
v_lshrrev_b32_e32 v72, 16, v72
v_and_b32_e32 v73, 0xffff0000, v73
v_or_b32_e32 v72, v72, v73
v_lshrrev_b32_e32 v74, 16, v74
v_and_b32_e32 v75, 0xffff0000, v75
v_or_b32_e32 v73, v74, v75
global_store_dwordx2 v[169:170], v[72:73], off offset:64 
v_cvt_f32_i32 v76, v76
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v76, v146, v76
v_lshrrev_b32_e32 v146, 16, v76
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v76, 0x7fff, v76
v_add_u32_e32 v76, v146, v76
v_cvt_f32_i32 v77, v77
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v77, v146, v77
v_lshrrev_b32_e32 v146, 16, v77
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v77, 0x7fff, v77
v_add_u32_e32 v77, v146, v77
v_cvt_f32_i32 v78, v78
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v78, v146, v78
v_lshrrev_b32_e32 v146, 16, v78
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v78, 0x7fff, v78
v_add_u32_e32 v78, v146, v78
v_cvt_f32_i32 v79, v79
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v79, v146, v79
v_lshrrev_b32_e32 v146, 16, v79
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v79, 0x7fff, v79
v_add_u32_e32 v79, v146, v79
v_lshrrev_b32_e32 v76, 16, v76
v_and_b32_e32 v77, 0xffff0000, v77
v_or_b32_e32 v76, v76, v77
v_lshrrev_b32_e32 v78, 16, v78
v_and_b32_e32 v79, 0xffff0000, v79
v_or_b32_e32 v77, v78, v79
global_store_dwordx2 v[169:170], v[76:77], off offset:96 
.L_narrow_store_skip_4:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 80, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_5
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v80, v80
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v80, v146, v80
v_lshrrev_b32_e32 v146, 16, v80
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v80, 0x7fff, v80
v_add_u32_e32 v80, v146, v80
v_cvt_f32_i32 v81, v81
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v81, v146, v81
v_lshrrev_b32_e32 v146, 16, v81
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v81, 0x7fff, v81
v_add_u32_e32 v81, v146, v81
v_cvt_f32_i32 v82, v82
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v82, v146, v82
v_lshrrev_b32_e32 v146, 16, v82
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v82, 0x7fff, v82
v_add_u32_e32 v82, v146, v82
v_cvt_f32_i32 v83, v83
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v83, v146, v83
v_lshrrev_b32_e32 v146, 16, v83
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v83, 0x7fff, v83
v_add_u32_e32 v83, v146, v83
v_lshrrev_b32_e32 v80, 16, v80
v_and_b32_e32 v81, 0xffff0000, v81
v_or_b32_e32 v80, v80, v81
v_lshrrev_b32_e32 v82, 16, v82
v_and_b32_e32 v83, 0xffff0000, v83
v_or_b32_e32 v81, v82, v83
global_store_dwordx2 v[169:170], v[80:81], off offset:0 
v_cvt_f32_i32 v84, v84
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v84, v146, v84
v_lshrrev_b32_e32 v146, 16, v84
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v84, 0x7fff, v84
v_add_u32_e32 v84, v146, v84
v_cvt_f32_i32 v85, v85
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v85, v146, v85
v_lshrrev_b32_e32 v146, 16, v85
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v85, 0x7fff, v85
v_add_u32_e32 v85, v146, v85
v_cvt_f32_i32 v86, v86
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v86, v146, v86
v_lshrrev_b32_e32 v146, 16, v86
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v86, 0x7fff, v86
v_add_u32_e32 v86, v146, v86
v_cvt_f32_i32 v87, v87
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v87, v146, v87
v_lshrrev_b32_e32 v146, 16, v87
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v87, 0x7fff, v87
v_add_u32_e32 v87, v146, v87
v_lshrrev_b32_e32 v84, 16, v84
v_and_b32_e32 v85, 0xffff0000, v85
v_or_b32_e32 v84, v84, v85
v_lshrrev_b32_e32 v86, 16, v86
v_and_b32_e32 v87, 0xffff0000, v87
v_or_b32_e32 v85, v86, v87
global_store_dwordx2 v[169:170], v[84:85], off offset:32 
v_cvt_f32_i32 v88, v88
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v88, v146, v88
v_lshrrev_b32_e32 v146, 16, v88
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v88, 0x7fff, v88
v_add_u32_e32 v88, v146, v88
v_cvt_f32_i32 v89, v89
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v89, v146, v89
v_lshrrev_b32_e32 v146, 16, v89
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v89, 0x7fff, v89
v_add_u32_e32 v89, v146, v89
v_cvt_f32_i32 v90, v90
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v90, v146, v90
v_lshrrev_b32_e32 v146, 16, v90
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v90, 0x7fff, v90
v_add_u32_e32 v90, v146, v90
v_cvt_f32_i32 v91, v91
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v91, v146, v91
v_lshrrev_b32_e32 v146, 16, v91
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v91, 0x7fff, v91
v_add_u32_e32 v91, v146, v91
v_lshrrev_b32_e32 v88, 16, v88
v_and_b32_e32 v89, 0xffff0000, v89
v_or_b32_e32 v88, v88, v89
v_lshrrev_b32_e32 v90, 16, v90
v_and_b32_e32 v91, 0xffff0000, v91
v_or_b32_e32 v89, v90, v91
global_store_dwordx2 v[169:170], v[88:89], off offset:64 
v_cvt_f32_i32 v92, v92
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v92, v146, v92
v_lshrrev_b32_e32 v146, 16, v92
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v92, 0x7fff, v92
v_add_u32_e32 v92, v146, v92
v_cvt_f32_i32 v93, v93
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v93, v146, v93
v_lshrrev_b32_e32 v146, 16, v93
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v93, 0x7fff, v93
v_add_u32_e32 v93, v146, v93
v_cvt_f32_i32 v94, v94
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v94, v146, v94
v_lshrrev_b32_e32 v146, 16, v94
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v94, 0x7fff, v94
v_add_u32_e32 v94, v146, v94
v_cvt_f32_i32 v95, v95
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v95, v146, v95
v_lshrrev_b32_e32 v146, 16, v95
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v95, 0x7fff, v95
v_add_u32_e32 v95, v146, v95
v_lshrrev_b32_e32 v92, 16, v92
v_and_b32_e32 v93, 0xffff0000, v93
v_or_b32_e32 v92, v92, v93
v_lshrrev_b32_e32 v94, 16, v94
v_and_b32_e32 v95, 0xffff0000, v95
v_or_b32_e32 v93, v94, v95
global_store_dwordx2 v[169:170], v[92:93], off offset:96 
.L_narrow_store_skip_5:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 96, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_6
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v96, v96
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v96, v146, v96
v_lshrrev_b32_e32 v146, 16, v96
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v96, 0x7fff, v96
v_add_u32_e32 v96, v146, v96
v_cvt_f32_i32 v97, v97
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v97, v146, v97
v_lshrrev_b32_e32 v146, 16, v97
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v97, 0x7fff, v97
v_add_u32_e32 v97, v146, v97
v_cvt_f32_i32 v98, v98
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v98, v146, v98
v_lshrrev_b32_e32 v146, 16, v98
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v98, 0x7fff, v98
v_add_u32_e32 v98, v146, v98
v_cvt_f32_i32 v99, v99
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v99, v146, v99
v_lshrrev_b32_e32 v146, 16, v99
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v99, 0x7fff, v99
v_add_u32_e32 v99, v146, v99
v_lshrrev_b32_e32 v96, 16, v96
v_and_b32_e32 v97, 0xffff0000, v97
v_or_b32_e32 v96, v96, v97
v_lshrrev_b32_e32 v98, 16, v98
v_and_b32_e32 v99, 0xffff0000, v99
v_or_b32_e32 v97, v98, v99
global_store_dwordx2 v[169:170], v[96:97], off offset:0 
v_cvt_f32_i32 v100, v100
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v100, v146, v100
v_lshrrev_b32_e32 v146, 16, v100
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v100, 0x7fff, v100
v_add_u32_e32 v100, v146, v100
v_cvt_f32_i32 v101, v101
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v101, v146, v101
v_lshrrev_b32_e32 v146, 16, v101
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v101, 0x7fff, v101
v_add_u32_e32 v101, v146, v101
v_cvt_f32_i32 v102, v102
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v102, v146, v102
v_lshrrev_b32_e32 v146, 16, v102
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v102, 0x7fff, v102
v_add_u32_e32 v102, v146, v102
v_cvt_f32_i32 v103, v103
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v103, v146, v103
v_lshrrev_b32_e32 v146, 16, v103
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v103, 0x7fff, v103
v_add_u32_e32 v103, v146, v103
v_lshrrev_b32_e32 v100, 16, v100
v_and_b32_e32 v101, 0xffff0000, v101
v_or_b32_e32 v100, v100, v101
v_lshrrev_b32_e32 v102, 16, v102
v_and_b32_e32 v103, 0xffff0000, v103
v_or_b32_e32 v101, v102, v103
global_store_dwordx2 v[169:170], v[100:101], off offset:32 
v_cvt_f32_i32 v104, v104
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v104, v146, v104
v_lshrrev_b32_e32 v146, 16, v104
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v104, 0x7fff, v104
v_add_u32_e32 v104, v146, v104
v_cvt_f32_i32 v105, v105
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v105, v146, v105
v_lshrrev_b32_e32 v146, 16, v105
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v105, 0x7fff, v105
v_add_u32_e32 v105, v146, v105
v_cvt_f32_i32 v106, v106
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v106, v146, v106
v_lshrrev_b32_e32 v146, 16, v106
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v106, 0x7fff, v106
v_add_u32_e32 v106, v146, v106
v_cvt_f32_i32 v107, v107
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v107, v146, v107
v_lshrrev_b32_e32 v146, 16, v107
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v107, 0x7fff, v107
v_add_u32_e32 v107, v146, v107
v_lshrrev_b32_e32 v104, 16, v104
v_and_b32_e32 v105, 0xffff0000, v105
v_or_b32_e32 v104, v104, v105
v_lshrrev_b32_e32 v106, 16, v106
v_and_b32_e32 v107, 0xffff0000, v107
v_or_b32_e32 v105, v106, v107
global_store_dwordx2 v[169:170], v[104:105], off offset:64 
v_cvt_f32_i32 v108, v108
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v108, v146, v108
v_lshrrev_b32_e32 v146, 16, v108
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v108, 0x7fff, v108
v_add_u32_e32 v108, v146, v108
v_cvt_f32_i32 v109, v109
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v109, v146, v109
v_lshrrev_b32_e32 v146, 16, v109
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v109, 0x7fff, v109
v_add_u32_e32 v109, v146, v109
v_cvt_f32_i32 v110, v110
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v110, v146, v110
v_lshrrev_b32_e32 v146, 16, v110
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v110, 0x7fff, v110
v_add_u32_e32 v110, v146, v110
v_cvt_f32_i32 v111, v111
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v111, v146, v111
v_lshrrev_b32_e32 v146, 16, v111
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v111, 0x7fff, v111
v_add_u32_e32 v111, v146, v111
v_lshrrev_b32_e32 v108, 16, v108
v_and_b32_e32 v109, 0xffff0000, v109
v_or_b32_e32 v108, v108, v109
v_lshrrev_b32_e32 v110, 16, v110
v_and_b32_e32 v111, 0xffff0000, v111
v_or_b32_e32 v109, v110, v111
global_store_dwordx2 v[169:170], v[108:109], off offset:96 
.L_narrow_store_skip_6:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v171, 112, v166
v_cmp_gt_u32_e32 vcc, s14, v171
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_narrow_store_skip_7
v_lshlrev_b32_e32 v145, 2, v171
global_load_dword v144, v145, s[0:1]
v_mul_u32_u24_e32 v172, 32768, v171
v_add_u32_e32 v172, v167, v172
v_lshrrev_b32_e32 v172, 1, v172
v_add_co_u32_e32 v169, vcc, s12, v172
v_addc_co_u32_e32 v170, vcc, 0, v175, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v112, v112
v_mul_f32_e32 v146, v144, v128
v_mul_f32_e32 v112, v146, v112
v_lshrrev_b32_e32 v146, 16, v112
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v112, 0x7fff, v112
v_add_u32_e32 v112, v146, v112
v_cvt_f32_i32 v113, v113
v_mul_f32_e32 v146, v144, v129
v_mul_f32_e32 v113, v146, v113
v_lshrrev_b32_e32 v146, 16, v113
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v113, 0x7fff, v113
v_add_u32_e32 v113, v146, v113
v_cvt_f32_i32 v114, v114
v_mul_f32_e32 v146, v144, v130
v_mul_f32_e32 v114, v146, v114
v_lshrrev_b32_e32 v146, 16, v114
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v114, 0x7fff, v114
v_add_u32_e32 v114, v146, v114
v_cvt_f32_i32 v115, v115
v_mul_f32_e32 v146, v144, v131
v_mul_f32_e32 v115, v146, v115
v_lshrrev_b32_e32 v146, 16, v115
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v115, 0x7fff, v115
v_add_u32_e32 v115, v146, v115
v_lshrrev_b32_e32 v112, 16, v112
v_and_b32_e32 v113, 0xffff0000, v113
v_or_b32_e32 v112, v112, v113
v_lshrrev_b32_e32 v114, 16, v114
v_and_b32_e32 v115, 0xffff0000, v115
v_or_b32_e32 v113, v114, v115
global_store_dwordx2 v[169:170], v[112:113], off offset:0 
v_cvt_f32_i32 v116, v116
v_mul_f32_e32 v146, v144, v132
v_mul_f32_e32 v116, v146, v116
v_lshrrev_b32_e32 v146, 16, v116
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v116, 0x7fff, v116
v_add_u32_e32 v116, v146, v116
v_cvt_f32_i32 v117, v117
v_mul_f32_e32 v146, v144, v133
v_mul_f32_e32 v117, v146, v117
v_lshrrev_b32_e32 v146, 16, v117
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v117, 0x7fff, v117
v_add_u32_e32 v117, v146, v117
v_cvt_f32_i32 v118, v118
v_mul_f32_e32 v146, v144, v134
v_mul_f32_e32 v118, v146, v118
v_lshrrev_b32_e32 v146, 16, v118
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v118, 0x7fff, v118
v_add_u32_e32 v118, v146, v118
v_cvt_f32_i32 v119, v119
v_mul_f32_e32 v146, v144, v135
v_mul_f32_e32 v119, v146, v119
v_lshrrev_b32_e32 v146, 16, v119
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v119, 0x7fff, v119
v_add_u32_e32 v119, v146, v119
v_lshrrev_b32_e32 v116, 16, v116
v_and_b32_e32 v117, 0xffff0000, v117
v_or_b32_e32 v116, v116, v117
v_lshrrev_b32_e32 v118, 16, v118
v_and_b32_e32 v119, 0xffff0000, v119
v_or_b32_e32 v117, v118, v119
global_store_dwordx2 v[169:170], v[116:117], off offset:32 
v_cvt_f32_i32 v120, v120
v_mul_f32_e32 v146, v144, v136
v_mul_f32_e32 v120, v146, v120
v_lshrrev_b32_e32 v146, 16, v120
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v120, 0x7fff, v120
v_add_u32_e32 v120, v146, v120
v_cvt_f32_i32 v121, v121
v_mul_f32_e32 v146, v144, v137
v_mul_f32_e32 v121, v146, v121
v_lshrrev_b32_e32 v146, 16, v121
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v121, 0x7fff, v121
v_add_u32_e32 v121, v146, v121
v_cvt_f32_i32 v122, v122
v_mul_f32_e32 v146, v144, v138
v_mul_f32_e32 v122, v146, v122
v_lshrrev_b32_e32 v146, 16, v122
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v122, 0x7fff, v122
v_add_u32_e32 v122, v146, v122
v_cvt_f32_i32 v123, v123
v_mul_f32_e32 v146, v144, v139
v_mul_f32_e32 v123, v146, v123
v_lshrrev_b32_e32 v146, 16, v123
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v123, 0x7fff, v123
v_add_u32_e32 v123, v146, v123
v_lshrrev_b32_e32 v120, 16, v120
v_and_b32_e32 v121, 0xffff0000, v121
v_or_b32_e32 v120, v120, v121
v_lshrrev_b32_e32 v122, 16, v122
v_and_b32_e32 v123, 0xffff0000, v123
v_or_b32_e32 v121, v122, v123
global_store_dwordx2 v[169:170], v[120:121], off offset:64 
v_cvt_f32_i32 v124, v124
v_mul_f32_e32 v146, v144, v140
v_mul_f32_e32 v124, v146, v124
v_lshrrev_b32_e32 v146, 16, v124
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v124, 0x7fff, v124
v_add_u32_e32 v124, v146, v124
v_cvt_f32_i32 v125, v125
v_mul_f32_e32 v146, v144, v141
v_mul_f32_e32 v125, v146, v125
v_lshrrev_b32_e32 v146, 16, v125
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v125, 0x7fff, v125
v_add_u32_e32 v125, v146, v125
v_cvt_f32_i32 v126, v126
v_mul_f32_e32 v146, v144, v142
v_mul_f32_e32 v126, v146, v126
v_lshrrev_b32_e32 v146, 16, v126
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v126, 0x7fff, v126
v_add_u32_e32 v126, v146, v126
v_cvt_f32_i32 v127, v127
v_mul_f32_e32 v146, v144, v143
v_mul_f32_e32 v127, v146, v127
v_lshrrev_b32_e32 v146, 16, v127
v_and_b32_e32 v146, 1, v146
v_add_u32_e32 v127, 0x7fff, v127
v_add_u32_e32 v127, v146, v127
v_lshrrev_b32_e32 v124, 16, v124
v_and_b32_e32 v125, 0xffff0000, v125
v_or_b32_e32 v124, v124, v125
v_lshrrev_b32_e32 v126, 16, v126
v_and_b32_e32 v127, 0xffff0000, v127
v_or_b32_e32 v125, v126, v127
global_store_dwordx2 v[169:170], v[124:125], off offset:96 
.L_narrow_store_skip_7:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.p2align 8
.L_mix_wide:
v_and_b32_e32 v180, 63, v0
v_lshlrev_b32_e32 v180, 4, v180
v_lshrrev_b32_e32 v181, 6, v0
v_lshlrev_b32_e32 v183, 4, v0
v_lshlrev_b32_e32 v184, 10, v181
s_mov_b32 s16, 64
s_mov_b32 s17, 524288
s_mul_i32 s22, s6, 144
s_lshl_b32 s23, s7, 11
s_lshl_b32 s20, s7, 15
s_mul_i32 s21, s6, 9216
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v182, 12, v181
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v182, v182, v180
v_add_u32_e32 v183, s20, v183
v_lshrrev_b32_e32 v185, 6, v183
v_lshrrev_b32_e32 v186, 1, v185
v_lshrrev_b32_e32 v190, 4, v183
v_xor_b32_e32 v186, v186, v190
v_and_b32_e32 v186, 3, v186
v_lshlrev_b32_e32 v186, 4, v186
v_mul_u32_u24_e32 v185, 5120, v185
v_add_u32_e32 v183, v185, v186
v_lshrrev_b32_e32 v187, 1, v0
v_lshrrev_b32_e32 v190, 4, v0
v_xor_b32_e32 v187, v187, v190
v_and_b32_e32 v187, 3, v187
v_lshlrev_b32_e32 v187, 4, v187
v_and_b32_e32 v190, 15, v0
v_lshlrev_b32_e32 v190, 6, v190
v_or_b32_e32 v187, v187, v190
v_readfirstlane_b32 s25, v181
v_mov_b32_e32 v191, s11
v_readfirstlane_b32 s26, v184
s_mov_b32 s27, 655360
s_mov_b32 s28, 1310720
s_mov_b32 s29, 1966080
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[144:147], v182, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[148:151], v182, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[152:155], v182, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[156:159], v182, s[10:11], 3072
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_wide_copy_skip_0_1
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], s27
.L_wide_copy_skip_0_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v183, s19, v183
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
v_mov_b32_e32 v64, 0
v_mov_b32_e32 v65, 0
v_mov_b32_e32 v66, 0
v_mov_b32_e32 v67, 0
v_mov_b32_e32 v68, 0
v_mov_b32_e32 v69, 0
v_mov_b32_e32 v70, 0
v_mov_b32_e32 v71, 0
v_mov_b32_e32 v72, 0
v_mov_b32_e32 v73, 0
v_mov_b32_e32 v74, 0
v_mov_b32_e32 v75, 0
v_mov_b32_e32 v76, 0
v_mov_b32_e32 v77, 0
v_mov_b32_e32 v78, 0
v_mov_b32_e32 v79, 0
v_mov_b32_e32 v80, 0
v_mov_b32_e32 v81, 0
v_mov_b32_e32 v82, 0
v_mov_b32_e32 v83, 0
v_mov_b32_e32 v84, 0
v_mov_b32_e32 v85, 0
v_mov_b32_e32 v86, 0
v_mov_b32_e32 v87, 0
v_mov_b32_e32 v88, 0
v_mov_b32_e32 v89, 0
v_mov_b32_e32 v90, 0
v_mov_b32_e32 v91, 0
v_mov_b32_e32 v92, 0
v_mov_b32_e32 v93, 0
v_mov_b32_e32 v94, 0
v_mov_b32_e32 v95, 0
v_mov_b32_e32 v96, 0
v_mov_b32_e32 v97, 0
v_mov_b32_e32 v98, 0
v_mov_b32_e32 v99, 0
v_mov_b32_e32 v100, 0
v_mov_b32_e32 v101, 0
v_mov_b32_e32 v102, 0
v_mov_b32_e32 v103, 0
v_mov_b32_e32 v104, 0
v_mov_b32_e32 v105, 0
v_mov_b32_e32 v106, 0
v_mov_b32_e32 v107, 0
v_mov_b32_e32 v108, 0
v_mov_b32_e32 v109, 0
v_mov_b32_e32 v110, 0
v_mov_b32_e32 v111, 0
v_mov_b32_e32 v112, 0
v_mov_b32_e32 v113, 0
v_mov_b32_e32 v114, 0
v_mov_b32_e32 v115, 0
v_mov_b32_e32 v116, 0
v_mov_b32_e32 v117, 0
v_mov_b32_e32 v118, 0
v_mov_b32_e32 v119, 0
v_mov_b32_e32 v120, 0
v_mov_b32_e32 v121, 0
v_mov_b32_e32 v122, 0
v_mov_b32_e32 v123, 0
v_mov_b32_e32 v124, 0
v_mov_b32_e32 v125, 0
v_mov_b32_e32 v126, 0
v_mov_b32_e32 v127, 0
v_mov_b32_e32 v128, 0
v_mov_b32_e32 v129, 0
v_mov_b32_e32 v130, 0
v_mov_b32_e32 v131, 0
v_mov_b32_e32 v132, 0
v_mov_b32_e32 v133, 0
v_mov_b32_e32 v134, 0
v_mov_b32_e32 v135, 0
v_mov_b32_e32 v136, 0
v_mov_b32_e32 v137, 0
v_mov_b32_e32 v138, 0
v_mov_b32_e32 v139, 0
v_mov_b32_e32 v140, 0
v_mov_b32_e32 v141, 0
v_mov_b32_e32 v142, 0
v_mov_b32_e32 v143, 0
s_mov_b32 s24, 40
.p2align 5
.L_wide_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
v_add_u32_e32 v189, 0, v187
GEMM_LDS_TO_REG v[176:179], v189, 0
GEMM_W_GLOBAL_SADDR_TO_REG v[160:163], v182, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[164:167], v182, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[168:171], v182, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[172:175], v182, s[10:11], 3072
s_add_u32 m0, s26, 9216
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_wide_copy_skip_1_1
s_add_u32 m0, s26, 17408
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], s27
.L_wide_copy_skip_1_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v183, s19, v183
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[0:3], v[176:177], v[144:145], v[0:3]
GEMM_MMA_I8 v[4:7], v[176:177], v[148:149], v[4:7]
GEMM_MMA_I8 v[8:11], v[176:177], v[152:153], v[8:11]
GEMM_MMA_I8 v[12:15], v[176:177], v[156:157], v[12:15]
GEMM_MMA_I8 v[0:3], v[178:179], v[146:147], v[0:3]
GEMM_MMA_I8 v[4:7], v[178:179], v[150:151], v[4:7]
GEMM_MMA_I8 v[8:11], v[178:179], v[154:155], v[8:11]
GEMM_MMA_I8 v[12:15], v[178:179], v[158:159], v[12:15]
GEMM_LDS_TO_REG v[176:179], v189, 1024
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[176:177], v[144:145], v[16:19]
GEMM_MMA_I8 v[20:23], v[176:177], v[148:149], v[20:23]
GEMM_MMA_I8 v[24:27], v[176:177], v[152:153], v[24:27]
GEMM_MMA_I8 v[28:31], v[176:177], v[156:157], v[28:31]
GEMM_MMA_I8 v[16:19], v[178:179], v[146:147], v[16:19]
GEMM_MMA_I8 v[20:23], v[178:179], v[150:151], v[20:23]
GEMM_MMA_I8 v[24:27], v[178:179], v[154:155], v[24:27]
GEMM_MMA_I8 v[28:31], v[178:179], v[158:159], v[28:31]
GEMM_LDS_TO_REG v[176:179], v189, 2048
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[32:35], v[176:177], v[144:145], v[32:35]
GEMM_MMA_I8 v[36:39], v[176:177], v[148:149], v[36:39]
GEMM_MMA_I8 v[40:43], v[176:177], v[152:153], v[40:43]
GEMM_MMA_I8 v[44:47], v[176:177], v[156:157], v[44:47]
GEMM_MMA_I8 v[32:35], v[178:179], v[146:147], v[32:35]
GEMM_MMA_I8 v[36:39], v[178:179], v[150:151], v[36:39]
GEMM_MMA_I8 v[40:43], v[178:179], v[154:155], v[40:43]
GEMM_MMA_I8 v[44:47], v[178:179], v[158:159], v[44:47]
GEMM_LDS_TO_REG v[176:179], v189, 3072
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[48:51], v[176:177], v[144:145], v[48:51]
GEMM_MMA_I8 v[52:55], v[176:177], v[148:149], v[52:55]
GEMM_MMA_I8 v[56:59], v[176:177], v[152:153], v[56:59]
GEMM_MMA_I8 v[60:63], v[176:177], v[156:157], v[60:63]
GEMM_MMA_I8 v[48:51], v[178:179], v[146:147], v[48:51]
GEMM_MMA_I8 v[52:55], v[178:179], v[150:151], v[52:55]
GEMM_MMA_I8 v[56:59], v[178:179], v[154:155], v[56:59]
GEMM_MMA_I8 v[60:63], v[178:179], v[158:159], v[60:63]
GEMM_LDS_TO_REG v[176:179], v189, 4096
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[64:67], v[176:177], v[144:145], v[64:67]
GEMM_MMA_I8 v[68:71], v[176:177], v[148:149], v[68:71]
GEMM_MMA_I8 v[72:75], v[176:177], v[152:153], v[72:75]
GEMM_MMA_I8 v[76:79], v[176:177], v[156:157], v[76:79]
GEMM_MMA_I8 v[64:67], v[178:179], v[146:147], v[64:67]
GEMM_MMA_I8 v[68:71], v[178:179], v[150:151], v[68:71]
GEMM_MMA_I8 v[72:75], v[178:179], v[154:155], v[72:75]
GEMM_MMA_I8 v[76:79], v[178:179], v[158:159], v[76:79]
GEMM_LDS_TO_REG v[176:179], v189, 5120
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[80:83], v[176:177], v[144:145], v[80:83]
GEMM_MMA_I8 v[84:87], v[176:177], v[148:149], v[84:87]
GEMM_MMA_I8 v[88:91], v[176:177], v[152:153], v[88:91]
GEMM_MMA_I8 v[92:95], v[176:177], v[156:157], v[92:95]
GEMM_MMA_I8 v[80:83], v[178:179], v[146:147], v[80:83]
GEMM_MMA_I8 v[84:87], v[178:179], v[150:151], v[84:87]
GEMM_MMA_I8 v[88:91], v[178:179], v[154:155], v[88:91]
GEMM_MMA_I8 v[92:95], v[178:179], v[158:159], v[92:95]
GEMM_LDS_TO_REG v[176:179], v189, 6144
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[96:99], v[176:177], v[144:145], v[96:99]
GEMM_MMA_I8 v[100:103], v[176:177], v[148:149], v[100:103]
GEMM_MMA_I8 v[104:107], v[176:177], v[152:153], v[104:107]
GEMM_MMA_I8 v[108:111], v[176:177], v[156:157], v[108:111]
GEMM_MMA_I8 v[96:99], v[178:179], v[146:147], v[96:99]
GEMM_MMA_I8 v[100:103], v[178:179], v[150:151], v[100:103]
GEMM_MMA_I8 v[104:107], v[178:179], v[154:155], v[104:107]
GEMM_MMA_I8 v[108:111], v[178:179], v[158:159], v[108:111]
GEMM_LDS_TO_REG v[176:179], v189, 7168
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[112:115], v[176:177], v[144:145], v[112:115]
GEMM_MMA_I8 v[116:119], v[176:177], v[148:149], v[116:119]
GEMM_MMA_I8 v[120:123], v[176:177], v[152:153], v[120:123]
GEMM_MMA_I8 v[124:127], v[176:177], v[156:157], v[124:127]
GEMM_MMA_I8 v[112:115], v[178:179], v[146:147], v[112:115]
GEMM_MMA_I8 v[116:119], v[178:179], v[150:151], v[116:119]
GEMM_MMA_I8 v[120:123], v[178:179], v[154:155], v[120:123]
GEMM_MMA_I8 v[124:127], v[178:179], v[158:159], v[124:127]
GEMM_LDS_TO_REG v[176:179], v189, 8192
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[128:131], v[176:177], v[144:145], v[128:131]
GEMM_MMA_I8 v[132:135], v[176:177], v[148:149], v[132:135]
GEMM_MMA_I8 v[136:139], v[176:177], v[152:153], v[136:139]
GEMM_MMA_I8 v[140:143], v[176:177], v[156:157], v[140:143]
GEMM_MMA_I8 v[128:131], v[178:179], v[146:147], v[128:131]
GEMM_MMA_I8 v[132:135], v[178:179], v[150:151], v[132:135]
GEMM_MMA_I8 v[136:139], v[178:179], v[154:155], v[136:139]
GEMM_MMA_I8 v[140:143], v[178:179], v[158:159], v[140:143]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
v_add_u32_e32 v189, 9216, v187
GEMM_LDS_TO_REG v[176:179], v189, 0
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_wide_custom_skip_P
GEMM_W_GLOBAL_SADDR_TO_REG v[144:147], v182, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[148:151], v182, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[152:155], v182, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[156:159], v182, s[10:11], 3072
.L_wide_custom_skip_P:
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_wide_custom_skip_S
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], 0
s_cmp_lt_u32 s25, 1
s_cbranch_scc0 .L_wide_copy_skip_2_1
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v183, s[0:3], s27
.L_wide_copy_skip_2_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v183, s19, v183
.L_wide_custom_skip_S:
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[0:3], v[176:177], v[160:161], v[0:3]
GEMM_MMA_I8 v[4:7], v[176:177], v[164:165], v[4:7]
GEMM_MMA_I8 v[8:11], v[176:177], v[168:169], v[8:11]
GEMM_MMA_I8 v[12:15], v[176:177], v[172:173], v[12:15]
GEMM_MMA_I8 v[0:3], v[178:179], v[162:163], v[0:3]
GEMM_MMA_I8 v[4:7], v[178:179], v[166:167], v[4:7]
GEMM_MMA_I8 v[8:11], v[178:179], v[170:171], v[8:11]
GEMM_MMA_I8 v[12:15], v[178:179], v[174:175], v[12:15]
GEMM_LDS_TO_REG v[176:179], v189, 1024
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[16:19], v[176:177], v[160:161], v[16:19]
GEMM_MMA_I8 v[20:23], v[176:177], v[164:165], v[20:23]
GEMM_MMA_I8 v[24:27], v[176:177], v[168:169], v[24:27]
GEMM_MMA_I8 v[28:31], v[176:177], v[172:173], v[28:31]
GEMM_MMA_I8 v[16:19], v[178:179], v[162:163], v[16:19]
GEMM_MMA_I8 v[20:23], v[178:179], v[166:167], v[20:23]
GEMM_MMA_I8 v[24:27], v[178:179], v[170:171], v[24:27]
GEMM_MMA_I8 v[28:31], v[178:179], v[174:175], v[28:31]
GEMM_LDS_TO_REG v[176:179], v189, 2048
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[32:35], v[176:177], v[160:161], v[32:35]
GEMM_MMA_I8 v[36:39], v[176:177], v[164:165], v[36:39]
GEMM_MMA_I8 v[40:43], v[176:177], v[168:169], v[40:43]
GEMM_MMA_I8 v[44:47], v[176:177], v[172:173], v[44:47]
GEMM_MMA_I8 v[32:35], v[178:179], v[162:163], v[32:35]
GEMM_MMA_I8 v[36:39], v[178:179], v[166:167], v[36:39]
GEMM_MMA_I8 v[40:43], v[178:179], v[170:171], v[40:43]
GEMM_MMA_I8 v[44:47], v[178:179], v[174:175], v[44:47]
GEMM_LDS_TO_REG v[176:179], v189, 3072
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[48:51], v[176:177], v[160:161], v[48:51]
GEMM_MMA_I8 v[52:55], v[176:177], v[164:165], v[52:55]
GEMM_MMA_I8 v[56:59], v[176:177], v[168:169], v[56:59]
GEMM_MMA_I8 v[60:63], v[176:177], v[172:173], v[60:63]
GEMM_MMA_I8 v[48:51], v[178:179], v[162:163], v[48:51]
GEMM_MMA_I8 v[52:55], v[178:179], v[166:167], v[52:55]
GEMM_MMA_I8 v[56:59], v[178:179], v[170:171], v[56:59]
GEMM_MMA_I8 v[60:63], v[178:179], v[174:175], v[60:63]
GEMM_LDS_TO_REG v[176:179], v189, 4096
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[64:67], v[176:177], v[160:161], v[64:67]
GEMM_MMA_I8 v[68:71], v[176:177], v[164:165], v[68:71]
GEMM_MMA_I8 v[72:75], v[176:177], v[168:169], v[72:75]
GEMM_MMA_I8 v[76:79], v[176:177], v[172:173], v[76:79]
GEMM_MMA_I8 v[64:67], v[178:179], v[162:163], v[64:67]
GEMM_MMA_I8 v[68:71], v[178:179], v[166:167], v[68:71]
GEMM_MMA_I8 v[72:75], v[178:179], v[170:171], v[72:75]
GEMM_MMA_I8 v[76:79], v[178:179], v[174:175], v[76:79]
GEMM_LDS_TO_REG v[176:179], v189, 5120
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[80:83], v[176:177], v[160:161], v[80:83]
GEMM_MMA_I8 v[84:87], v[176:177], v[164:165], v[84:87]
GEMM_MMA_I8 v[88:91], v[176:177], v[168:169], v[88:91]
GEMM_MMA_I8 v[92:95], v[176:177], v[172:173], v[92:95]
GEMM_MMA_I8 v[80:83], v[178:179], v[162:163], v[80:83]
GEMM_MMA_I8 v[84:87], v[178:179], v[166:167], v[84:87]
GEMM_MMA_I8 v[88:91], v[178:179], v[170:171], v[88:91]
GEMM_MMA_I8 v[92:95], v[178:179], v[174:175], v[92:95]
GEMM_LDS_TO_REG v[176:179], v189, 6144
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[96:99], v[176:177], v[160:161], v[96:99]
GEMM_MMA_I8 v[100:103], v[176:177], v[164:165], v[100:103]
GEMM_MMA_I8 v[104:107], v[176:177], v[168:169], v[104:107]
GEMM_MMA_I8 v[108:111], v[176:177], v[172:173], v[108:111]
GEMM_MMA_I8 v[96:99], v[178:179], v[162:163], v[96:99]
GEMM_MMA_I8 v[100:103], v[178:179], v[166:167], v[100:103]
GEMM_MMA_I8 v[104:107], v[178:179], v[170:171], v[104:107]
GEMM_MMA_I8 v[108:111], v[178:179], v[174:175], v[108:111]
GEMM_LDS_TO_REG v[176:179], v189, 7168
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[112:115], v[176:177], v[160:161], v[112:115]
GEMM_MMA_I8 v[116:119], v[176:177], v[164:165], v[116:119]
GEMM_MMA_I8 v[120:123], v[176:177], v[168:169], v[120:123]
GEMM_MMA_I8 v[124:127], v[176:177], v[172:173], v[124:127]
GEMM_MMA_I8 v[112:115], v[178:179], v[162:163], v[112:115]
GEMM_MMA_I8 v[116:119], v[178:179], v[166:167], v[116:119]
GEMM_MMA_I8 v[120:123], v[178:179], v[170:171], v[120:123]
GEMM_MMA_I8 v[124:127], v[178:179], v[174:175], v[124:127]
GEMM_LDS_TO_REG v[176:179], v189, 8192
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[128:131], v[176:177], v[160:161], v[128:131]
GEMM_MMA_I8 v[132:135], v[176:177], v[164:165], v[132:135]
GEMM_MMA_I8 v[136:139], v[176:177], v[168:169], v[136:139]
GEMM_MMA_I8 v[140:143], v[176:177], v[172:173], v[140:143]
GEMM_MMA_I8 v[128:131], v[178:179], v[162:163], v[128:131]
GEMM_MMA_I8 v[132:135], v[178:179], v[166:167], v[132:135]
GEMM_MMA_I8 v[136:139], v[178:179], v[170:171], v[136:139]
GEMM_MMA_I8 v[140:143], v[178:179], v[174:175], v[140:143]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_wide_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v191, s13
v_lshrrev_b32_e32 v182, 4, v180
v_and_b32_e32 v182, 15, v182
v_lshrrev_b32_e32 v183, 8, v180
v_lshlrev_b32_e32 v183, 4, v183
v_lshlrev_b32_e32 v184, 6, v181
v_lshlrev_b32_e32 v184, 2, v184
v_add_u32_e32 v183, v184, v183
v_add_u32_e32 v182, s22, v182
v_add_u32_e32 v183, s23, v183
global_load_dwordx4 v[144:147], v183, s[2:3] offset:0
global_load_dwordx4 v[148:151], v183, s[2:3] offset:64
global_load_dwordx4 v[152:155], v183, s[2:3] offset:128
global_load_dwordx4 v[156:159], v183, s[2:3] offset:192
v_add_u32_e32 v187, 0, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_0
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v0, v162, v0
v_lshrrev_b32_e32 v162, 16, v0
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v162, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v1, v162, v1
v_lshrrev_b32_e32 v162, 16, v1
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v162, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v2, v162, v2
v_lshrrev_b32_e32 v162, 16, v2
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v162, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v3, v162, v3
v_lshrrev_b32_e32 v162, 16, v3
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v162, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[185:186], v[0:1], off offset:0 
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v4, v162, v4
v_lshrrev_b32_e32 v162, 16, v4
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v162, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v5, v162, v5
v_lshrrev_b32_e32 v162, 16, v5
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v162, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v6, v162, v6
v_lshrrev_b32_e32 v162, 16, v6
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v162, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v7, v162, v7
v_lshrrev_b32_e32 v162, 16, v7
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v162, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[185:186], v[4:5], off offset:32 
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v8, v162, v8
v_lshrrev_b32_e32 v162, 16, v8
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v162, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v9, v162, v9
v_lshrrev_b32_e32 v162, 16, v9
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v162, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v10, v162, v10
v_lshrrev_b32_e32 v162, 16, v10
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v162, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v11, v162, v11
v_lshrrev_b32_e32 v162, 16, v11
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v162, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[185:186], v[8:9], off offset:64 
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v12, v162, v12
v_lshrrev_b32_e32 v162, 16, v12
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v162, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v13, v162, v13
v_lshrrev_b32_e32 v162, 16, v13
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v162, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v14, v162, v14
v_lshrrev_b32_e32 v162, 16, v14
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v162, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v15, v162, v15
v_lshrrev_b32_e32 v162, 16, v15
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v162, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[185:186], v[12:13], off offset:96 
.L_wide_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 16, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_1
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v16, v162, v16
v_lshrrev_b32_e32 v162, 16, v16
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v162, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v17, v162, v17
v_lshrrev_b32_e32 v162, 16, v17
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v162, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v18, v162, v18
v_lshrrev_b32_e32 v162, 16, v18
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v162, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v19, v162, v19
v_lshrrev_b32_e32 v162, 16, v19
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v162, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[185:186], v[16:17], off offset:0 
v_cvt_f32_i32 v20, v20
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v20, v162, v20
v_lshrrev_b32_e32 v162, 16, v20
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v20, 0x7fff, v20
v_add_u32_e32 v20, v162, v20
v_cvt_f32_i32 v21, v21
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v21, v162, v21
v_lshrrev_b32_e32 v162, 16, v21
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v21, 0x7fff, v21
v_add_u32_e32 v21, v162, v21
v_cvt_f32_i32 v22, v22
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v22, v162, v22
v_lshrrev_b32_e32 v162, 16, v22
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v22, 0x7fff, v22
v_add_u32_e32 v22, v162, v22
v_cvt_f32_i32 v23, v23
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v23, v162, v23
v_lshrrev_b32_e32 v162, 16, v23
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v23, 0x7fff, v23
v_add_u32_e32 v23, v162, v23
v_lshrrev_b32_e32 v20, 16, v20
v_and_b32_e32 v21, 0xffff0000, v21
v_or_b32_e32 v20, v20, v21
v_lshrrev_b32_e32 v22, 16, v22
v_and_b32_e32 v23, 0xffff0000, v23
v_or_b32_e32 v21, v22, v23
global_store_dwordx2 v[185:186], v[20:21], off offset:32 
v_cvt_f32_i32 v24, v24
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v24, v162, v24
v_lshrrev_b32_e32 v162, 16, v24
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v24, 0x7fff, v24
v_add_u32_e32 v24, v162, v24
v_cvt_f32_i32 v25, v25
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v25, v162, v25
v_lshrrev_b32_e32 v162, 16, v25
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v25, 0x7fff, v25
v_add_u32_e32 v25, v162, v25
v_cvt_f32_i32 v26, v26
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v26, v162, v26
v_lshrrev_b32_e32 v162, 16, v26
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v26, 0x7fff, v26
v_add_u32_e32 v26, v162, v26
v_cvt_f32_i32 v27, v27
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v27, v162, v27
v_lshrrev_b32_e32 v162, 16, v27
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v27, 0x7fff, v27
v_add_u32_e32 v27, v162, v27
v_lshrrev_b32_e32 v24, 16, v24
v_and_b32_e32 v25, 0xffff0000, v25
v_or_b32_e32 v24, v24, v25
v_lshrrev_b32_e32 v26, 16, v26
v_and_b32_e32 v27, 0xffff0000, v27
v_or_b32_e32 v25, v26, v27
global_store_dwordx2 v[185:186], v[24:25], off offset:64 
v_cvt_f32_i32 v28, v28
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v28, v162, v28
v_lshrrev_b32_e32 v162, 16, v28
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v28, 0x7fff, v28
v_add_u32_e32 v28, v162, v28
v_cvt_f32_i32 v29, v29
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v29, v162, v29
v_lshrrev_b32_e32 v162, 16, v29
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v29, 0x7fff, v29
v_add_u32_e32 v29, v162, v29
v_cvt_f32_i32 v30, v30
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v30, v162, v30
v_lshrrev_b32_e32 v162, 16, v30
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v30, 0x7fff, v30
v_add_u32_e32 v30, v162, v30
v_cvt_f32_i32 v31, v31
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v31, v162, v31
v_lshrrev_b32_e32 v162, 16, v31
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v31, 0x7fff, v31
v_add_u32_e32 v31, v162, v31
v_lshrrev_b32_e32 v28, 16, v28
v_and_b32_e32 v29, 0xffff0000, v29
v_or_b32_e32 v28, v28, v29
v_lshrrev_b32_e32 v30, 16, v30
v_and_b32_e32 v31, 0xffff0000, v31
v_or_b32_e32 v29, v30, v31
global_store_dwordx2 v[185:186], v[28:29], off offset:96 
.L_wide_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 32, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_2
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v32, v32
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v32, v162, v32
v_lshrrev_b32_e32 v162, 16, v32
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v32, 0x7fff, v32
v_add_u32_e32 v32, v162, v32
v_cvt_f32_i32 v33, v33
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v33, v162, v33
v_lshrrev_b32_e32 v162, 16, v33
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v33, 0x7fff, v33
v_add_u32_e32 v33, v162, v33
v_cvt_f32_i32 v34, v34
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v34, v162, v34
v_lshrrev_b32_e32 v162, 16, v34
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v34, 0x7fff, v34
v_add_u32_e32 v34, v162, v34
v_cvt_f32_i32 v35, v35
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v35, v162, v35
v_lshrrev_b32_e32 v162, 16, v35
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v35, 0x7fff, v35
v_add_u32_e32 v35, v162, v35
v_lshrrev_b32_e32 v32, 16, v32
v_and_b32_e32 v33, 0xffff0000, v33
v_or_b32_e32 v32, v32, v33
v_lshrrev_b32_e32 v34, 16, v34
v_and_b32_e32 v35, 0xffff0000, v35
v_or_b32_e32 v33, v34, v35
global_store_dwordx2 v[185:186], v[32:33], off offset:0 
v_cvt_f32_i32 v36, v36
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v36, v162, v36
v_lshrrev_b32_e32 v162, 16, v36
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v36, 0x7fff, v36
v_add_u32_e32 v36, v162, v36
v_cvt_f32_i32 v37, v37
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v37, v162, v37
v_lshrrev_b32_e32 v162, 16, v37
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v37, 0x7fff, v37
v_add_u32_e32 v37, v162, v37
v_cvt_f32_i32 v38, v38
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v38, v162, v38
v_lshrrev_b32_e32 v162, 16, v38
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v38, 0x7fff, v38
v_add_u32_e32 v38, v162, v38
v_cvt_f32_i32 v39, v39
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v39, v162, v39
v_lshrrev_b32_e32 v162, 16, v39
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v39, 0x7fff, v39
v_add_u32_e32 v39, v162, v39
v_lshrrev_b32_e32 v36, 16, v36
v_and_b32_e32 v37, 0xffff0000, v37
v_or_b32_e32 v36, v36, v37
v_lshrrev_b32_e32 v38, 16, v38
v_and_b32_e32 v39, 0xffff0000, v39
v_or_b32_e32 v37, v38, v39
global_store_dwordx2 v[185:186], v[36:37], off offset:32 
v_cvt_f32_i32 v40, v40
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v40, v162, v40
v_lshrrev_b32_e32 v162, 16, v40
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v40, 0x7fff, v40
v_add_u32_e32 v40, v162, v40
v_cvt_f32_i32 v41, v41
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v41, v162, v41
v_lshrrev_b32_e32 v162, 16, v41
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v41, 0x7fff, v41
v_add_u32_e32 v41, v162, v41
v_cvt_f32_i32 v42, v42
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v42, v162, v42
v_lshrrev_b32_e32 v162, 16, v42
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v42, 0x7fff, v42
v_add_u32_e32 v42, v162, v42
v_cvt_f32_i32 v43, v43
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v43, v162, v43
v_lshrrev_b32_e32 v162, 16, v43
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v43, 0x7fff, v43
v_add_u32_e32 v43, v162, v43
v_lshrrev_b32_e32 v40, 16, v40
v_and_b32_e32 v41, 0xffff0000, v41
v_or_b32_e32 v40, v40, v41
v_lshrrev_b32_e32 v42, 16, v42
v_and_b32_e32 v43, 0xffff0000, v43
v_or_b32_e32 v41, v42, v43
global_store_dwordx2 v[185:186], v[40:41], off offset:64 
v_cvt_f32_i32 v44, v44
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v44, v162, v44
v_lshrrev_b32_e32 v162, 16, v44
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v44, 0x7fff, v44
v_add_u32_e32 v44, v162, v44
v_cvt_f32_i32 v45, v45
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v45, v162, v45
v_lshrrev_b32_e32 v162, 16, v45
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v45, 0x7fff, v45
v_add_u32_e32 v45, v162, v45
v_cvt_f32_i32 v46, v46
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v46, v162, v46
v_lshrrev_b32_e32 v162, 16, v46
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v46, 0x7fff, v46
v_add_u32_e32 v46, v162, v46
v_cvt_f32_i32 v47, v47
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v47, v162, v47
v_lshrrev_b32_e32 v162, 16, v47
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v47, 0x7fff, v47
v_add_u32_e32 v47, v162, v47
v_lshrrev_b32_e32 v44, 16, v44
v_and_b32_e32 v45, 0xffff0000, v45
v_or_b32_e32 v44, v44, v45
v_lshrrev_b32_e32 v46, 16, v46
v_and_b32_e32 v47, 0xffff0000, v47
v_or_b32_e32 v45, v46, v47
global_store_dwordx2 v[185:186], v[44:45], off offset:96 
.L_wide_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 48, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_3
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v48, v48
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v48, v162, v48
v_lshrrev_b32_e32 v162, 16, v48
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v48, 0x7fff, v48
v_add_u32_e32 v48, v162, v48
v_cvt_f32_i32 v49, v49
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v49, v162, v49
v_lshrrev_b32_e32 v162, 16, v49
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v49, 0x7fff, v49
v_add_u32_e32 v49, v162, v49
v_cvt_f32_i32 v50, v50
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v50, v162, v50
v_lshrrev_b32_e32 v162, 16, v50
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v50, 0x7fff, v50
v_add_u32_e32 v50, v162, v50
v_cvt_f32_i32 v51, v51
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v51, v162, v51
v_lshrrev_b32_e32 v162, 16, v51
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v51, 0x7fff, v51
v_add_u32_e32 v51, v162, v51
v_lshrrev_b32_e32 v48, 16, v48
v_and_b32_e32 v49, 0xffff0000, v49
v_or_b32_e32 v48, v48, v49
v_lshrrev_b32_e32 v50, 16, v50
v_and_b32_e32 v51, 0xffff0000, v51
v_or_b32_e32 v49, v50, v51
global_store_dwordx2 v[185:186], v[48:49], off offset:0 
v_cvt_f32_i32 v52, v52
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v52, v162, v52
v_lshrrev_b32_e32 v162, 16, v52
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v52, 0x7fff, v52
v_add_u32_e32 v52, v162, v52
v_cvt_f32_i32 v53, v53
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v53, v162, v53
v_lshrrev_b32_e32 v162, 16, v53
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v53, 0x7fff, v53
v_add_u32_e32 v53, v162, v53
v_cvt_f32_i32 v54, v54
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v54, v162, v54
v_lshrrev_b32_e32 v162, 16, v54
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v54, 0x7fff, v54
v_add_u32_e32 v54, v162, v54
v_cvt_f32_i32 v55, v55
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v55, v162, v55
v_lshrrev_b32_e32 v162, 16, v55
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v55, 0x7fff, v55
v_add_u32_e32 v55, v162, v55
v_lshrrev_b32_e32 v52, 16, v52
v_and_b32_e32 v53, 0xffff0000, v53
v_or_b32_e32 v52, v52, v53
v_lshrrev_b32_e32 v54, 16, v54
v_and_b32_e32 v55, 0xffff0000, v55
v_or_b32_e32 v53, v54, v55
global_store_dwordx2 v[185:186], v[52:53], off offset:32 
v_cvt_f32_i32 v56, v56
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v56, v162, v56
v_lshrrev_b32_e32 v162, 16, v56
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v56, 0x7fff, v56
v_add_u32_e32 v56, v162, v56
v_cvt_f32_i32 v57, v57
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v57, v162, v57
v_lshrrev_b32_e32 v162, 16, v57
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v57, 0x7fff, v57
v_add_u32_e32 v57, v162, v57
v_cvt_f32_i32 v58, v58
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v58, v162, v58
v_lshrrev_b32_e32 v162, 16, v58
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v58, 0x7fff, v58
v_add_u32_e32 v58, v162, v58
v_cvt_f32_i32 v59, v59
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v59, v162, v59
v_lshrrev_b32_e32 v162, 16, v59
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v59, 0x7fff, v59
v_add_u32_e32 v59, v162, v59
v_lshrrev_b32_e32 v56, 16, v56
v_and_b32_e32 v57, 0xffff0000, v57
v_or_b32_e32 v56, v56, v57
v_lshrrev_b32_e32 v58, 16, v58
v_and_b32_e32 v59, 0xffff0000, v59
v_or_b32_e32 v57, v58, v59
global_store_dwordx2 v[185:186], v[56:57], off offset:64 
v_cvt_f32_i32 v60, v60
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v60, v162, v60
v_lshrrev_b32_e32 v162, 16, v60
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v60, 0x7fff, v60
v_add_u32_e32 v60, v162, v60
v_cvt_f32_i32 v61, v61
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v61, v162, v61
v_lshrrev_b32_e32 v162, 16, v61
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v61, 0x7fff, v61
v_add_u32_e32 v61, v162, v61
v_cvt_f32_i32 v62, v62
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v62, v162, v62
v_lshrrev_b32_e32 v162, 16, v62
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v62, 0x7fff, v62
v_add_u32_e32 v62, v162, v62
v_cvt_f32_i32 v63, v63
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v63, v162, v63
v_lshrrev_b32_e32 v162, 16, v63
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v63, 0x7fff, v63
v_add_u32_e32 v63, v162, v63
v_lshrrev_b32_e32 v60, 16, v60
v_and_b32_e32 v61, 0xffff0000, v61
v_or_b32_e32 v60, v60, v61
v_lshrrev_b32_e32 v62, 16, v62
v_and_b32_e32 v63, 0xffff0000, v63
v_or_b32_e32 v61, v62, v63
global_store_dwordx2 v[185:186], v[60:61], off offset:96 
.L_wide_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 64, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_4
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v64, v64
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v64, v162, v64
v_lshrrev_b32_e32 v162, 16, v64
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v64, 0x7fff, v64
v_add_u32_e32 v64, v162, v64
v_cvt_f32_i32 v65, v65
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v65, v162, v65
v_lshrrev_b32_e32 v162, 16, v65
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v65, 0x7fff, v65
v_add_u32_e32 v65, v162, v65
v_cvt_f32_i32 v66, v66
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v66, v162, v66
v_lshrrev_b32_e32 v162, 16, v66
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v66, 0x7fff, v66
v_add_u32_e32 v66, v162, v66
v_cvt_f32_i32 v67, v67
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v67, v162, v67
v_lshrrev_b32_e32 v162, 16, v67
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v67, 0x7fff, v67
v_add_u32_e32 v67, v162, v67
v_lshrrev_b32_e32 v64, 16, v64
v_and_b32_e32 v65, 0xffff0000, v65
v_or_b32_e32 v64, v64, v65
v_lshrrev_b32_e32 v66, 16, v66
v_and_b32_e32 v67, 0xffff0000, v67
v_or_b32_e32 v65, v66, v67
global_store_dwordx2 v[185:186], v[64:65], off offset:0 
v_cvt_f32_i32 v68, v68
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v68, v162, v68
v_lshrrev_b32_e32 v162, 16, v68
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v68, 0x7fff, v68
v_add_u32_e32 v68, v162, v68
v_cvt_f32_i32 v69, v69
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v69, v162, v69
v_lshrrev_b32_e32 v162, 16, v69
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v69, 0x7fff, v69
v_add_u32_e32 v69, v162, v69
v_cvt_f32_i32 v70, v70
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v70, v162, v70
v_lshrrev_b32_e32 v162, 16, v70
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v70, 0x7fff, v70
v_add_u32_e32 v70, v162, v70
v_cvt_f32_i32 v71, v71
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v71, v162, v71
v_lshrrev_b32_e32 v162, 16, v71
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v71, 0x7fff, v71
v_add_u32_e32 v71, v162, v71
v_lshrrev_b32_e32 v68, 16, v68
v_and_b32_e32 v69, 0xffff0000, v69
v_or_b32_e32 v68, v68, v69
v_lshrrev_b32_e32 v70, 16, v70
v_and_b32_e32 v71, 0xffff0000, v71
v_or_b32_e32 v69, v70, v71
global_store_dwordx2 v[185:186], v[68:69], off offset:32 
v_cvt_f32_i32 v72, v72
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v72, v162, v72
v_lshrrev_b32_e32 v162, 16, v72
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v72, 0x7fff, v72
v_add_u32_e32 v72, v162, v72
v_cvt_f32_i32 v73, v73
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v73, v162, v73
v_lshrrev_b32_e32 v162, 16, v73
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v73, 0x7fff, v73
v_add_u32_e32 v73, v162, v73
v_cvt_f32_i32 v74, v74
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v74, v162, v74
v_lshrrev_b32_e32 v162, 16, v74
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v74, 0x7fff, v74
v_add_u32_e32 v74, v162, v74
v_cvt_f32_i32 v75, v75
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v75, v162, v75
v_lshrrev_b32_e32 v162, 16, v75
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v75, 0x7fff, v75
v_add_u32_e32 v75, v162, v75
v_lshrrev_b32_e32 v72, 16, v72
v_and_b32_e32 v73, 0xffff0000, v73
v_or_b32_e32 v72, v72, v73
v_lshrrev_b32_e32 v74, 16, v74
v_and_b32_e32 v75, 0xffff0000, v75
v_or_b32_e32 v73, v74, v75
global_store_dwordx2 v[185:186], v[72:73], off offset:64 
v_cvt_f32_i32 v76, v76
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v76, v162, v76
v_lshrrev_b32_e32 v162, 16, v76
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v76, 0x7fff, v76
v_add_u32_e32 v76, v162, v76
v_cvt_f32_i32 v77, v77
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v77, v162, v77
v_lshrrev_b32_e32 v162, 16, v77
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v77, 0x7fff, v77
v_add_u32_e32 v77, v162, v77
v_cvt_f32_i32 v78, v78
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v78, v162, v78
v_lshrrev_b32_e32 v162, 16, v78
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v78, 0x7fff, v78
v_add_u32_e32 v78, v162, v78
v_cvt_f32_i32 v79, v79
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v79, v162, v79
v_lshrrev_b32_e32 v162, 16, v79
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v79, 0x7fff, v79
v_add_u32_e32 v79, v162, v79
v_lshrrev_b32_e32 v76, 16, v76
v_and_b32_e32 v77, 0xffff0000, v77
v_or_b32_e32 v76, v76, v77
v_lshrrev_b32_e32 v78, 16, v78
v_and_b32_e32 v79, 0xffff0000, v79
v_or_b32_e32 v77, v78, v79
global_store_dwordx2 v[185:186], v[76:77], off offset:96 
.L_wide_store_skip_4:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 80, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_5
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v80, v80
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v80, v162, v80
v_lshrrev_b32_e32 v162, 16, v80
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v80, 0x7fff, v80
v_add_u32_e32 v80, v162, v80
v_cvt_f32_i32 v81, v81
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v81, v162, v81
v_lshrrev_b32_e32 v162, 16, v81
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v81, 0x7fff, v81
v_add_u32_e32 v81, v162, v81
v_cvt_f32_i32 v82, v82
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v82, v162, v82
v_lshrrev_b32_e32 v162, 16, v82
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v82, 0x7fff, v82
v_add_u32_e32 v82, v162, v82
v_cvt_f32_i32 v83, v83
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v83, v162, v83
v_lshrrev_b32_e32 v162, 16, v83
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v83, 0x7fff, v83
v_add_u32_e32 v83, v162, v83
v_lshrrev_b32_e32 v80, 16, v80
v_and_b32_e32 v81, 0xffff0000, v81
v_or_b32_e32 v80, v80, v81
v_lshrrev_b32_e32 v82, 16, v82
v_and_b32_e32 v83, 0xffff0000, v83
v_or_b32_e32 v81, v82, v83
global_store_dwordx2 v[185:186], v[80:81], off offset:0 
v_cvt_f32_i32 v84, v84
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v84, v162, v84
v_lshrrev_b32_e32 v162, 16, v84
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v84, 0x7fff, v84
v_add_u32_e32 v84, v162, v84
v_cvt_f32_i32 v85, v85
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v85, v162, v85
v_lshrrev_b32_e32 v162, 16, v85
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v85, 0x7fff, v85
v_add_u32_e32 v85, v162, v85
v_cvt_f32_i32 v86, v86
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v86, v162, v86
v_lshrrev_b32_e32 v162, 16, v86
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v86, 0x7fff, v86
v_add_u32_e32 v86, v162, v86
v_cvt_f32_i32 v87, v87
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v87, v162, v87
v_lshrrev_b32_e32 v162, 16, v87
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v87, 0x7fff, v87
v_add_u32_e32 v87, v162, v87
v_lshrrev_b32_e32 v84, 16, v84
v_and_b32_e32 v85, 0xffff0000, v85
v_or_b32_e32 v84, v84, v85
v_lshrrev_b32_e32 v86, 16, v86
v_and_b32_e32 v87, 0xffff0000, v87
v_or_b32_e32 v85, v86, v87
global_store_dwordx2 v[185:186], v[84:85], off offset:32 
v_cvt_f32_i32 v88, v88
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v88, v162, v88
v_lshrrev_b32_e32 v162, 16, v88
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v88, 0x7fff, v88
v_add_u32_e32 v88, v162, v88
v_cvt_f32_i32 v89, v89
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v89, v162, v89
v_lshrrev_b32_e32 v162, 16, v89
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v89, 0x7fff, v89
v_add_u32_e32 v89, v162, v89
v_cvt_f32_i32 v90, v90
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v90, v162, v90
v_lshrrev_b32_e32 v162, 16, v90
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v90, 0x7fff, v90
v_add_u32_e32 v90, v162, v90
v_cvt_f32_i32 v91, v91
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v91, v162, v91
v_lshrrev_b32_e32 v162, 16, v91
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v91, 0x7fff, v91
v_add_u32_e32 v91, v162, v91
v_lshrrev_b32_e32 v88, 16, v88
v_and_b32_e32 v89, 0xffff0000, v89
v_or_b32_e32 v88, v88, v89
v_lshrrev_b32_e32 v90, 16, v90
v_and_b32_e32 v91, 0xffff0000, v91
v_or_b32_e32 v89, v90, v91
global_store_dwordx2 v[185:186], v[88:89], off offset:64 
v_cvt_f32_i32 v92, v92
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v92, v162, v92
v_lshrrev_b32_e32 v162, 16, v92
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v92, 0x7fff, v92
v_add_u32_e32 v92, v162, v92
v_cvt_f32_i32 v93, v93
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v93, v162, v93
v_lshrrev_b32_e32 v162, 16, v93
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v93, 0x7fff, v93
v_add_u32_e32 v93, v162, v93
v_cvt_f32_i32 v94, v94
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v94, v162, v94
v_lshrrev_b32_e32 v162, 16, v94
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v94, 0x7fff, v94
v_add_u32_e32 v94, v162, v94
v_cvt_f32_i32 v95, v95
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v95, v162, v95
v_lshrrev_b32_e32 v162, 16, v95
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v95, 0x7fff, v95
v_add_u32_e32 v95, v162, v95
v_lshrrev_b32_e32 v92, 16, v92
v_and_b32_e32 v93, 0xffff0000, v93
v_or_b32_e32 v92, v92, v93
v_lshrrev_b32_e32 v94, 16, v94
v_and_b32_e32 v95, 0xffff0000, v95
v_or_b32_e32 v93, v94, v95
global_store_dwordx2 v[185:186], v[92:93], off offset:96 
.L_wide_store_skip_5:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 96, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_6
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v96, v96
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v96, v162, v96
v_lshrrev_b32_e32 v162, 16, v96
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v96, 0x7fff, v96
v_add_u32_e32 v96, v162, v96
v_cvt_f32_i32 v97, v97
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v97, v162, v97
v_lshrrev_b32_e32 v162, 16, v97
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v97, 0x7fff, v97
v_add_u32_e32 v97, v162, v97
v_cvt_f32_i32 v98, v98
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v98, v162, v98
v_lshrrev_b32_e32 v162, 16, v98
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v98, 0x7fff, v98
v_add_u32_e32 v98, v162, v98
v_cvt_f32_i32 v99, v99
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v99, v162, v99
v_lshrrev_b32_e32 v162, 16, v99
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v99, 0x7fff, v99
v_add_u32_e32 v99, v162, v99
v_lshrrev_b32_e32 v96, 16, v96
v_and_b32_e32 v97, 0xffff0000, v97
v_or_b32_e32 v96, v96, v97
v_lshrrev_b32_e32 v98, 16, v98
v_and_b32_e32 v99, 0xffff0000, v99
v_or_b32_e32 v97, v98, v99
global_store_dwordx2 v[185:186], v[96:97], off offset:0 
v_cvt_f32_i32 v100, v100
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v100, v162, v100
v_lshrrev_b32_e32 v162, 16, v100
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v100, 0x7fff, v100
v_add_u32_e32 v100, v162, v100
v_cvt_f32_i32 v101, v101
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v101, v162, v101
v_lshrrev_b32_e32 v162, 16, v101
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v101, 0x7fff, v101
v_add_u32_e32 v101, v162, v101
v_cvt_f32_i32 v102, v102
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v102, v162, v102
v_lshrrev_b32_e32 v162, 16, v102
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v102, 0x7fff, v102
v_add_u32_e32 v102, v162, v102
v_cvt_f32_i32 v103, v103
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v103, v162, v103
v_lshrrev_b32_e32 v162, 16, v103
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v103, 0x7fff, v103
v_add_u32_e32 v103, v162, v103
v_lshrrev_b32_e32 v100, 16, v100
v_and_b32_e32 v101, 0xffff0000, v101
v_or_b32_e32 v100, v100, v101
v_lshrrev_b32_e32 v102, 16, v102
v_and_b32_e32 v103, 0xffff0000, v103
v_or_b32_e32 v101, v102, v103
global_store_dwordx2 v[185:186], v[100:101], off offset:32 
v_cvt_f32_i32 v104, v104
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v104, v162, v104
v_lshrrev_b32_e32 v162, 16, v104
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v104, 0x7fff, v104
v_add_u32_e32 v104, v162, v104
v_cvt_f32_i32 v105, v105
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v105, v162, v105
v_lshrrev_b32_e32 v162, 16, v105
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v105, 0x7fff, v105
v_add_u32_e32 v105, v162, v105
v_cvt_f32_i32 v106, v106
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v106, v162, v106
v_lshrrev_b32_e32 v162, 16, v106
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v106, 0x7fff, v106
v_add_u32_e32 v106, v162, v106
v_cvt_f32_i32 v107, v107
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v107, v162, v107
v_lshrrev_b32_e32 v162, 16, v107
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v107, 0x7fff, v107
v_add_u32_e32 v107, v162, v107
v_lshrrev_b32_e32 v104, 16, v104
v_and_b32_e32 v105, 0xffff0000, v105
v_or_b32_e32 v104, v104, v105
v_lshrrev_b32_e32 v106, 16, v106
v_and_b32_e32 v107, 0xffff0000, v107
v_or_b32_e32 v105, v106, v107
global_store_dwordx2 v[185:186], v[104:105], off offset:64 
v_cvt_f32_i32 v108, v108
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v108, v162, v108
v_lshrrev_b32_e32 v162, 16, v108
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v108, 0x7fff, v108
v_add_u32_e32 v108, v162, v108
v_cvt_f32_i32 v109, v109
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v109, v162, v109
v_lshrrev_b32_e32 v162, 16, v109
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v109, 0x7fff, v109
v_add_u32_e32 v109, v162, v109
v_cvt_f32_i32 v110, v110
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v110, v162, v110
v_lshrrev_b32_e32 v162, 16, v110
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v110, 0x7fff, v110
v_add_u32_e32 v110, v162, v110
v_cvt_f32_i32 v111, v111
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v111, v162, v111
v_lshrrev_b32_e32 v162, 16, v111
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v111, 0x7fff, v111
v_add_u32_e32 v111, v162, v111
v_lshrrev_b32_e32 v108, 16, v108
v_and_b32_e32 v109, 0xffff0000, v109
v_or_b32_e32 v108, v108, v109
v_lshrrev_b32_e32 v110, 16, v110
v_and_b32_e32 v111, 0xffff0000, v111
v_or_b32_e32 v109, v110, v111
global_store_dwordx2 v[185:186], v[108:109], off offset:96 
.L_wide_store_skip_6:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 112, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_7
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v112, v112
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v112, v162, v112
v_lshrrev_b32_e32 v162, 16, v112
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v112, 0x7fff, v112
v_add_u32_e32 v112, v162, v112
v_cvt_f32_i32 v113, v113
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v113, v162, v113
v_lshrrev_b32_e32 v162, 16, v113
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v113, 0x7fff, v113
v_add_u32_e32 v113, v162, v113
v_cvt_f32_i32 v114, v114
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v114, v162, v114
v_lshrrev_b32_e32 v162, 16, v114
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v114, 0x7fff, v114
v_add_u32_e32 v114, v162, v114
v_cvt_f32_i32 v115, v115
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v115, v162, v115
v_lshrrev_b32_e32 v162, 16, v115
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v115, 0x7fff, v115
v_add_u32_e32 v115, v162, v115
v_lshrrev_b32_e32 v112, 16, v112
v_and_b32_e32 v113, 0xffff0000, v113
v_or_b32_e32 v112, v112, v113
v_lshrrev_b32_e32 v114, 16, v114
v_and_b32_e32 v115, 0xffff0000, v115
v_or_b32_e32 v113, v114, v115
global_store_dwordx2 v[185:186], v[112:113], off offset:0 
v_cvt_f32_i32 v116, v116
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v116, v162, v116
v_lshrrev_b32_e32 v162, 16, v116
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v116, 0x7fff, v116
v_add_u32_e32 v116, v162, v116
v_cvt_f32_i32 v117, v117
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v117, v162, v117
v_lshrrev_b32_e32 v162, 16, v117
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v117, 0x7fff, v117
v_add_u32_e32 v117, v162, v117
v_cvt_f32_i32 v118, v118
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v118, v162, v118
v_lshrrev_b32_e32 v162, 16, v118
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v118, 0x7fff, v118
v_add_u32_e32 v118, v162, v118
v_cvt_f32_i32 v119, v119
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v119, v162, v119
v_lshrrev_b32_e32 v162, 16, v119
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v119, 0x7fff, v119
v_add_u32_e32 v119, v162, v119
v_lshrrev_b32_e32 v116, 16, v116
v_and_b32_e32 v117, 0xffff0000, v117
v_or_b32_e32 v116, v116, v117
v_lshrrev_b32_e32 v118, 16, v118
v_and_b32_e32 v119, 0xffff0000, v119
v_or_b32_e32 v117, v118, v119
global_store_dwordx2 v[185:186], v[116:117], off offset:32 
v_cvt_f32_i32 v120, v120
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v120, v162, v120
v_lshrrev_b32_e32 v162, 16, v120
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v120, 0x7fff, v120
v_add_u32_e32 v120, v162, v120
v_cvt_f32_i32 v121, v121
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v121, v162, v121
v_lshrrev_b32_e32 v162, 16, v121
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v121, 0x7fff, v121
v_add_u32_e32 v121, v162, v121
v_cvt_f32_i32 v122, v122
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v122, v162, v122
v_lshrrev_b32_e32 v162, 16, v122
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v122, 0x7fff, v122
v_add_u32_e32 v122, v162, v122
v_cvt_f32_i32 v123, v123
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v123, v162, v123
v_lshrrev_b32_e32 v162, 16, v123
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v123, 0x7fff, v123
v_add_u32_e32 v123, v162, v123
v_lshrrev_b32_e32 v120, 16, v120
v_and_b32_e32 v121, 0xffff0000, v121
v_or_b32_e32 v120, v120, v121
v_lshrrev_b32_e32 v122, 16, v122
v_and_b32_e32 v123, 0xffff0000, v123
v_or_b32_e32 v121, v122, v123
global_store_dwordx2 v[185:186], v[120:121], off offset:64 
v_cvt_f32_i32 v124, v124
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v124, v162, v124
v_lshrrev_b32_e32 v162, 16, v124
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v124, 0x7fff, v124
v_add_u32_e32 v124, v162, v124
v_cvt_f32_i32 v125, v125
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v125, v162, v125
v_lshrrev_b32_e32 v162, 16, v125
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v125, 0x7fff, v125
v_add_u32_e32 v125, v162, v125
v_cvt_f32_i32 v126, v126
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v126, v162, v126
v_lshrrev_b32_e32 v162, 16, v126
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v126, 0x7fff, v126
v_add_u32_e32 v126, v162, v126
v_cvt_f32_i32 v127, v127
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v127, v162, v127
v_lshrrev_b32_e32 v162, 16, v127
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v127, 0x7fff, v127
v_add_u32_e32 v127, v162, v127
v_lshrrev_b32_e32 v124, 16, v124
v_and_b32_e32 v125, 0xffff0000, v125
v_or_b32_e32 v124, v124, v125
v_lshrrev_b32_e32 v126, 16, v126
v_and_b32_e32 v127, 0xffff0000, v127
v_or_b32_e32 v125, v126, v127
global_store_dwordx2 v[185:186], v[124:125], off offset:96 
.L_wide_store_skip_7:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v187, 128, v182
v_cmp_gt_u32_e32 vcc, s14, v187
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_wide_store_skip_8
v_lshlrev_b32_e32 v161, 2, v187
global_load_dword v160, v161, s[0:1]
v_mul_u32_u24_e32 v188, 32768, v187
v_add_u32_e32 v188, v183, v188
v_lshrrev_b32_e32 v188, 1, v188
v_add_co_u32_e32 v185, vcc, s12, v188
v_addc_co_u32_e32 v186, vcc, 0, v191, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v128, v128
v_mul_f32_e32 v162, v160, v144
v_mul_f32_e32 v128, v162, v128
v_lshrrev_b32_e32 v162, 16, v128
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v128, 0x7fff, v128
v_add_u32_e32 v128, v162, v128
v_cvt_f32_i32 v129, v129
v_mul_f32_e32 v162, v160, v145
v_mul_f32_e32 v129, v162, v129
v_lshrrev_b32_e32 v162, 16, v129
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v129, 0x7fff, v129
v_add_u32_e32 v129, v162, v129
v_cvt_f32_i32 v130, v130
v_mul_f32_e32 v162, v160, v146
v_mul_f32_e32 v130, v162, v130
v_lshrrev_b32_e32 v162, 16, v130
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v130, 0x7fff, v130
v_add_u32_e32 v130, v162, v130
v_cvt_f32_i32 v131, v131
v_mul_f32_e32 v162, v160, v147
v_mul_f32_e32 v131, v162, v131
v_lshrrev_b32_e32 v162, 16, v131
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v131, 0x7fff, v131
v_add_u32_e32 v131, v162, v131
v_lshrrev_b32_e32 v128, 16, v128
v_and_b32_e32 v129, 0xffff0000, v129
v_or_b32_e32 v128, v128, v129
v_lshrrev_b32_e32 v130, 16, v130
v_and_b32_e32 v131, 0xffff0000, v131
v_or_b32_e32 v129, v130, v131
global_store_dwordx2 v[185:186], v[128:129], off offset:0 
v_cvt_f32_i32 v132, v132
v_mul_f32_e32 v162, v160, v148
v_mul_f32_e32 v132, v162, v132
v_lshrrev_b32_e32 v162, 16, v132
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v132, 0x7fff, v132
v_add_u32_e32 v132, v162, v132
v_cvt_f32_i32 v133, v133
v_mul_f32_e32 v162, v160, v149
v_mul_f32_e32 v133, v162, v133
v_lshrrev_b32_e32 v162, 16, v133
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v133, 0x7fff, v133
v_add_u32_e32 v133, v162, v133
v_cvt_f32_i32 v134, v134
v_mul_f32_e32 v162, v160, v150
v_mul_f32_e32 v134, v162, v134
v_lshrrev_b32_e32 v162, 16, v134
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v134, 0x7fff, v134
v_add_u32_e32 v134, v162, v134
v_cvt_f32_i32 v135, v135
v_mul_f32_e32 v162, v160, v151
v_mul_f32_e32 v135, v162, v135
v_lshrrev_b32_e32 v162, 16, v135
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v135, 0x7fff, v135
v_add_u32_e32 v135, v162, v135
v_lshrrev_b32_e32 v132, 16, v132
v_and_b32_e32 v133, 0xffff0000, v133
v_or_b32_e32 v132, v132, v133
v_lshrrev_b32_e32 v134, 16, v134
v_and_b32_e32 v135, 0xffff0000, v135
v_or_b32_e32 v133, v134, v135
global_store_dwordx2 v[185:186], v[132:133], off offset:32 
v_cvt_f32_i32 v136, v136
v_mul_f32_e32 v162, v160, v152
v_mul_f32_e32 v136, v162, v136
v_lshrrev_b32_e32 v162, 16, v136
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v136, 0x7fff, v136
v_add_u32_e32 v136, v162, v136
v_cvt_f32_i32 v137, v137
v_mul_f32_e32 v162, v160, v153
v_mul_f32_e32 v137, v162, v137
v_lshrrev_b32_e32 v162, 16, v137
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v137, 0x7fff, v137
v_add_u32_e32 v137, v162, v137
v_cvt_f32_i32 v138, v138
v_mul_f32_e32 v162, v160, v154
v_mul_f32_e32 v138, v162, v138
v_lshrrev_b32_e32 v162, 16, v138
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v138, 0x7fff, v138
v_add_u32_e32 v138, v162, v138
v_cvt_f32_i32 v139, v139
v_mul_f32_e32 v162, v160, v155
v_mul_f32_e32 v139, v162, v139
v_lshrrev_b32_e32 v162, 16, v139
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v139, 0x7fff, v139
v_add_u32_e32 v139, v162, v139
v_lshrrev_b32_e32 v136, 16, v136
v_and_b32_e32 v137, 0xffff0000, v137
v_or_b32_e32 v136, v136, v137
v_lshrrev_b32_e32 v138, 16, v138
v_and_b32_e32 v139, 0xffff0000, v139
v_or_b32_e32 v137, v138, v139
global_store_dwordx2 v[185:186], v[136:137], off offset:64 
v_cvt_f32_i32 v140, v140
v_mul_f32_e32 v162, v160, v156
v_mul_f32_e32 v140, v162, v140
v_lshrrev_b32_e32 v162, 16, v140
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v140, 0x7fff, v140
v_add_u32_e32 v140, v162, v140
v_cvt_f32_i32 v141, v141
v_mul_f32_e32 v162, v160, v157
v_mul_f32_e32 v141, v162, v141
v_lshrrev_b32_e32 v162, 16, v141
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v141, 0x7fff, v141
v_add_u32_e32 v141, v162, v141
v_cvt_f32_i32 v142, v142
v_mul_f32_e32 v162, v160, v158
v_mul_f32_e32 v142, v162, v142
v_lshrrev_b32_e32 v162, 16, v142
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v142, 0x7fff, v142
v_add_u32_e32 v142, v162, v142
v_cvt_f32_i32 v143, v143
v_mul_f32_e32 v162, v160, v159
v_mul_f32_e32 v143, v162, v143
v_lshrrev_b32_e32 v162, 16, v143
v_and_b32_e32 v162, 1, v162
v_add_u32_e32 v143, 0x7fff, v143
v_add_u32_e32 v143, v162, v143
v_lshrrev_b32_e32 v140, 16, v140
v_and_b32_e32 v141, 0xffff0000, v141
v_or_b32_e32 v140, v140, v141
v_lshrrev_b32_e32 v142, 16, v142
v_and_b32_e32 v143, 0xffff0000, v143
v_or_b32_e32 v141, v142, v143
global_store_dwordx2 v[185:186], v[140:141], off offset:96 
.L_wide_store_skip_8:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_mix_stop:
s_endpgm
.L_func_end:
.size cliff_mix128_144_v1_n, .L_func_end-cliff_mix128_144_v1_n
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel cliff_mix128_144_v1_n
.amdhsa_group_segment_fixed_size 18432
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
.amdhsa_next_free_vgpr 192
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
  .group_segment_fixed_size: 18432
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 512
  .name: cliff_mix128_144_v1_n
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: cliff_mix128_144_v1_n.kd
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
  .vgpr_count: 192
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
