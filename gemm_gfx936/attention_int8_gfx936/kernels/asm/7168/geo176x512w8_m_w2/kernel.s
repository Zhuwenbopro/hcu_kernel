; Physical-register gfx936 kernel, generated deterministically. No device compiler.
.include "common_gfx936.inc"
.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
.section .text.geo176x512w8_m_w2,#alloc,#execinstr
.protected geo176x512w8_m_w2
.globl geo176x512w8_m_w2
.p2align 8
.type geo176x512w8_m_w2,@function
geo176x512w8_m_w2:
s_load_dwordx4 s[8:11], s[4:5], 0
s_load_dwordx2 s[12:13], s[4:5], 0x10
s_load_dword s14, s[4:5], 0x18
s_load_dword s15, s[4:5], 0x24
v_and_b32_e32 v216, 63, v0
v_lshlrev_b32_e32 v216, 4, v216
v_lshrrev_b32_e32 v217, 6, v0
v_lshlrev_b32_e32 v219, 4, v0
v_lshlrev_b32_e32 v220, 10, v217
GEMM_WAIT_LGKM 0
s_mov_b32 s16, 64
s_mov_b32 s17, 458752
s_mul_i32 s22, s6, 176
s_lshl_b32 s23, s7, 11
s_lshl_b32 s20, s7, 15
s_mul_i32 s21, s6, 11264
s_mov_b32 s0, s8
s_mov_b32 s1, s9
s_mov_b32 s18, s17
s_mov_b32 s19, s16
s_mov_b32 s26, s20
s_mov_b32 s20, s21
s_mov_b32 s21, s26
s_mul_i32 s2, s14, 5120
s_mov_b32 s3, 0x20000
v_lshlrev_b32_e32 v218, 12, v217
s_add_u32 s10, s10, s21
s_addc_u32 s11, s11, 0
v_add_u32_e32 v218, v218, v216
v_add_u32_e32 v219, s20, v219
v_lshrrev_b32_e32 v221, 6, v219
v_lshrrev_b32_e32 v222, 1, v221
v_lshrrev_b32_e32 v226, 4, v219
v_xor_b32_e32 v222, v222, v226
v_and_b32_e32 v222, 3, v222
v_lshlrev_b32_e32 v222, 4, v222
v_mul_u32_u24_e32 v221, 5120, v221
v_add_u32_e32 v219, v221, v222
v_lshrrev_b32_e32 v223, 1, v0
v_lshrrev_b32_e32 v226, 4, v0
v_xor_b32_e32 v223, v223, v226
v_and_b32_e32 v223, 3, v223
v_lshlrev_b32_e32 v223, 4, v223
v_and_b32_e32 v226, 15, v0
v_lshlrev_b32_e32 v226, 6, v226
v_or_b32_e32 v223, v223, v226
v_readfirstlane_b32 s25, v217
v_mov_b32_e32 v227, s11
v_readfirstlane_b32 s26, v220
s_mov_b32 s27, 655360
s_mov_b32 s28, 1310720
s_mov_b32 s29, 1966080
; issue private and shared stage to slot0
GEMM_W_GLOBAL_SADDR_TO_REG v[176:179], v218, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[180:183], v218, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[184:187], v218, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[188:191], v218, s[10:11], 3072
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], 0
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_0_1
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], s27
.L_copy_skip_0_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v219, s19, v219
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
v_mov_b32_e32 v144, 0
v_mov_b32_e32 v145, 0
v_mov_b32_e32 v146, 0
v_mov_b32_e32 v147, 0
v_mov_b32_e32 v148, 0
v_mov_b32_e32 v149, 0
v_mov_b32_e32 v150, 0
v_mov_b32_e32 v151, 0
v_mov_b32_e32 v152, 0
v_mov_b32_e32 v153, 0
v_mov_b32_e32 v154, 0
v_mov_b32_e32 v155, 0
v_mov_b32_e32 v156, 0
v_mov_b32_e32 v157, 0
v_mov_b32_e32 v158, 0
v_mov_b32_e32 v159, 0
v_mov_b32_e32 v160, 0
v_mov_b32_e32 v161, 0
v_mov_b32_e32 v162, 0
v_mov_b32_e32 v163, 0
v_mov_b32_e32 v164, 0
v_mov_b32_e32 v165, 0
v_mov_b32_e32 v166, 0
v_mov_b32_e32 v167, 0
v_mov_b32_e32 v168, 0
v_mov_b32_e32 v169, 0
v_mov_b32_e32 v170, 0
v_mov_b32_e32 v171, 0
v_mov_b32_e32 v172, 0
v_mov_b32_e32 v173, 0
v_mov_b32_e32 v174, 0
v_mov_b32_e32 v175, 0
s_mov_b32 s24, 40
.p2align 5
.L_pair:
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
v_add_u32_e32 v225, 0, v223
GEMM_W_GLOBAL_SADDR_TO_REG v[192:195], v218, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[196:199], v218, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[200:203], v218, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[204:207], v218, s[10:11], 3072
GEMM_LDS_TO_REG v[208:211], v225, 0
GEMM_LDS_TO_REG v[212:215], v225, 1024
s_add_u32 m0, s26, 11264
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], 0
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_1_1
s_add_u32 m0, s26, 19456
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], s27
.L_copy_skip_1_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v219, s19, v219
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[0:3], v[208:209], v[176:177], v[0:3]
GEMM_MMA_I8 v[4:7], v[208:209], v[180:181], v[4:7]
GEMM_MMA_I8 v[8:11], v[208:209], v[184:185], v[8:11]
GEMM_MMA_I8 v[12:15], v[208:209], v[188:189], v[12:15]
GEMM_MMA_I8 v[0:3], v[210:211], v[178:179], v[0:3]
GEMM_MMA_I8 v[4:7], v[210:211], v[182:183], v[4:7]
GEMM_MMA_I8 v[8:11], v[210:211], v[186:187], v[8:11]
GEMM_MMA_I8 v[12:15], v[210:211], v[190:191], v[12:15]
GEMM_LDS_TO_REG v[208:211], v225, 2048
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[16:19], v[212:213], v[176:177], v[16:19]
GEMM_MMA_I8 v[20:23], v[212:213], v[180:181], v[20:23]
GEMM_MMA_I8 v[24:27], v[212:213], v[184:185], v[24:27]
GEMM_MMA_I8 v[28:31], v[212:213], v[188:189], v[28:31]
GEMM_MMA_I8 v[16:19], v[214:215], v[178:179], v[16:19]
GEMM_MMA_I8 v[20:23], v[214:215], v[182:183], v[20:23]
GEMM_MMA_I8 v[24:27], v[214:215], v[186:187], v[24:27]
GEMM_MMA_I8 v[28:31], v[214:215], v[190:191], v[28:31]
GEMM_LDS_TO_REG v[212:215], v225, 3072
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[32:35], v[208:209], v[176:177], v[32:35]
GEMM_MMA_I8 v[36:39], v[208:209], v[180:181], v[36:39]
GEMM_MMA_I8 v[40:43], v[208:209], v[184:185], v[40:43]
GEMM_MMA_I8 v[44:47], v[208:209], v[188:189], v[44:47]
GEMM_MMA_I8 v[32:35], v[210:211], v[178:179], v[32:35]
GEMM_MMA_I8 v[36:39], v[210:211], v[182:183], v[36:39]
GEMM_MMA_I8 v[40:43], v[210:211], v[186:187], v[40:43]
GEMM_MMA_I8 v[44:47], v[210:211], v[190:191], v[44:47]
GEMM_LDS_TO_REG v[208:211], v225, 4096
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[48:51], v[212:213], v[176:177], v[48:51]
GEMM_MMA_I8 v[52:55], v[212:213], v[180:181], v[52:55]
GEMM_MMA_I8 v[56:59], v[212:213], v[184:185], v[56:59]
GEMM_MMA_I8 v[60:63], v[212:213], v[188:189], v[60:63]
GEMM_MMA_I8 v[48:51], v[214:215], v[178:179], v[48:51]
GEMM_MMA_I8 v[52:55], v[214:215], v[182:183], v[52:55]
GEMM_MMA_I8 v[56:59], v[214:215], v[186:187], v[56:59]
GEMM_MMA_I8 v[60:63], v[214:215], v[190:191], v[60:63]
GEMM_LDS_TO_REG v[212:215], v225, 5120
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[64:67], v[208:209], v[176:177], v[64:67]
GEMM_MMA_I8 v[68:71], v[208:209], v[180:181], v[68:71]
GEMM_MMA_I8 v[72:75], v[208:209], v[184:185], v[72:75]
GEMM_MMA_I8 v[76:79], v[208:209], v[188:189], v[76:79]
GEMM_MMA_I8 v[64:67], v[210:211], v[178:179], v[64:67]
GEMM_MMA_I8 v[68:71], v[210:211], v[182:183], v[68:71]
GEMM_MMA_I8 v[72:75], v[210:211], v[186:187], v[72:75]
GEMM_MMA_I8 v[76:79], v[210:211], v[190:191], v[76:79]
GEMM_LDS_TO_REG v[208:211], v225, 6144
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[80:83], v[212:213], v[176:177], v[80:83]
GEMM_MMA_I8 v[84:87], v[212:213], v[180:181], v[84:87]
GEMM_MMA_I8 v[88:91], v[212:213], v[184:185], v[88:91]
GEMM_MMA_I8 v[92:95], v[212:213], v[188:189], v[92:95]
GEMM_MMA_I8 v[80:83], v[214:215], v[178:179], v[80:83]
GEMM_MMA_I8 v[84:87], v[214:215], v[182:183], v[84:87]
GEMM_MMA_I8 v[88:91], v[214:215], v[186:187], v[88:91]
GEMM_MMA_I8 v[92:95], v[214:215], v[190:191], v[92:95]
GEMM_LDS_TO_REG v[212:215], v225, 7168
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[96:99], v[208:209], v[176:177], v[96:99]
GEMM_MMA_I8 v[100:103], v[208:209], v[180:181], v[100:103]
GEMM_MMA_I8 v[104:107], v[208:209], v[184:185], v[104:107]
GEMM_MMA_I8 v[108:111], v[208:209], v[188:189], v[108:111]
GEMM_MMA_I8 v[96:99], v[210:211], v[178:179], v[96:99]
GEMM_MMA_I8 v[100:103], v[210:211], v[182:183], v[100:103]
GEMM_MMA_I8 v[104:107], v[210:211], v[186:187], v[104:107]
GEMM_MMA_I8 v[108:111], v[210:211], v[190:191], v[108:111]
GEMM_LDS_TO_REG v[208:211], v225, 8192
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[112:115], v[212:213], v[176:177], v[112:115]
GEMM_MMA_I8 v[116:119], v[212:213], v[180:181], v[116:119]
GEMM_MMA_I8 v[120:123], v[212:213], v[184:185], v[120:123]
GEMM_MMA_I8 v[124:127], v[212:213], v[188:189], v[124:127]
GEMM_MMA_I8 v[112:115], v[214:215], v[178:179], v[112:115]
GEMM_MMA_I8 v[116:119], v[214:215], v[182:183], v[116:119]
GEMM_MMA_I8 v[120:123], v[214:215], v[186:187], v[120:123]
GEMM_MMA_I8 v[124:127], v[214:215], v[190:191], v[124:127]
GEMM_LDS_TO_REG v[212:215], v225, 9216
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[128:131], v[208:209], v[176:177], v[128:131]
GEMM_MMA_I8 v[132:135], v[208:209], v[180:181], v[132:135]
GEMM_MMA_I8 v[136:139], v[208:209], v[184:185], v[136:139]
GEMM_MMA_I8 v[140:143], v[208:209], v[188:189], v[140:143]
GEMM_MMA_I8 v[128:131], v[210:211], v[178:179], v[128:131]
GEMM_MMA_I8 v[132:135], v[210:211], v[182:183], v[132:135]
GEMM_MMA_I8 v[136:139], v[210:211], v[186:187], v[136:139]
GEMM_MMA_I8 v[140:143], v[210:211], v[190:191], v[140:143]
GEMM_LDS_TO_REG v[208:211], v225, 10240
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[144:147], v[212:213], v[176:177], v[144:147]
GEMM_MMA_I8 v[148:151], v[212:213], v[180:181], v[148:151]
GEMM_MMA_I8 v[152:155], v[212:213], v[184:185], v[152:155]
GEMM_MMA_I8 v[156:159], v[212:213], v[188:189], v[156:159]
GEMM_MMA_I8 v[144:147], v[214:215], v[178:179], v[144:147]
GEMM_MMA_I8 v[148:151], v[214:215], v[182:183], v[148:151]
GEMM_MMA_I8 v[152:155], v[214:215], v[186:187], v[152:155]
GEMM_MMA_I8 v[156:159], v[214:215], v[190:191], v[156:159]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[160:163], v[208:209], v[176:177], v[160:163]
GEMM_MMA_I8 v[164:167], v[208:209], v[180:181], v[164:167]
GEMM_MMA_I8 v[168:171], v[208:209], v[184:185], v[168:171]
GEMM_MMA_I8 v[172:175], v[208:209], v[188:189], v[172:175]
GEMM_MMA_I8 v[160:163], v[210:211], v[178:179], v[160:163]
GEMM_MMA_I8 v[164:167], v[210:211], v[182:183], v[164:167]
GEMM_MMA_I8 v[168:171], v[210:211], v[186:187], v[168:171]
GEMM_MMA_I8 v[172:175], v[210:211], v[190:191], v[172:175]
GEMM_WAIT_VM 0
GEMM_WAIT_LGKM 0
GEMM_CTA_BARRIER
s_sub_u32 s24, s24, 1
v_add_u32_e32 v225, 11264, v223
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_custom_skip_P
GEMM_W_GLOBAL_SADDR_TO_REG v[176:179], v218, s[10:11], 0
GEMM_W_GLOBAL_SADDR_TO_REG v[180:183], v218, s[10:11], 1024
GEMM_W_GLOBAL_SADDR_TO_REG v[184:187], v218, s[10:11], 2048
GEMM_W_GLOBAL_SADDR_TO_REG v[188:191], v218, s[10:11], 3072
.L_custom_skip_P:
GEMM_LDS_TO_REG v[208:211], v225, 0
GEMM_LDS_TO_REG v[212:215], v225, 1024
s_cmp_eq_u32 s24, 0
s_cbranch_scc1 .L_custom_skip_S
s_mov_b32 m0, s26
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], 0
s_cmp_lt_u32 s25, 3
s_cbranch_scc0 .L_copy_skip_2_1
s_add_u32 m0, s26, 8192
GEMM_X_GLOBAL_TO_LDS v219, s[0:3], s27
.L_copy_skip_2_1:
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_add_u32_e32 v219, s19, v219
.L_custom_skip_S:
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[0:3], v[208:209], v[192:193], v[0:3]
GEMM_MMA_I8 v[4:7], v[208:209], v[196:197], v[4:7]
GEMM_MMA_I8 v[8:11], v[208:209], v[200:201], v[8:11]
GEMM_MMA_I8 v[12:15], v[208:209], v[204:205], v[12:15]
GEMM_MMA_I8 v[0:3], v[210:211], v[194:195], v[0:3]
GEMM_MMA_I8 v[4:7], v[210:211], v[198:199], v[4:7]
GEMM_MMA_I8 v[8:11], v[210:211], v[202:203], v[8:11]
GEMM_MMA_I8 v[12:15], v[210:211], v[206:207], v[12:15]
GEMM_LDS_TO_REG v[208:211], v225, 2048
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[16:19], v[212:213], v[192:193], v[16:19]
GEMM_MMA_I8 v[20:23], v[212:213], v[196:197], v[20:23]
GEMM_MMA_I8 v[24:27], v[212:213], v[200:201], v[24:27]
GEMM_MMA_I8 v[28:31], v[212:213], v[204:205], v[28:31]
GEMM_MMA_I8 v[16:19], v[214:215], v[194:195], v[16:19]
GEMM_MMA_I8 v[20:23], v[214:215], v[198:199], v[20:23]
GEMM_MMA_I8 v[24:27], v[214:215], v[202:203], v[24:27]
GEMM_MMA_I8 v[28:31], v[214:215], v[206:207], v[28:31]
GEMM_LDS_TO_REG v[212:215], v225, 3072
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[32:35], v[208:209], v[192:193], v[32:35]
GEMM_MMA_I8 v[36:39], v[208:209], v[196:197], v[36:39]
GEMM_MMA_I8 v[40:43], v[208:209], v[200:201], v[40:43]
GEMM_MMA_I8 v[44:47], v[208:209], v[204:205], v[44:47]
GEMM_MMA_I8 v[32:35], v[210:211], v[194:195], v[32:35]
GEMM_MMA_I8 v[36:39], v[210:211], v[198:199], v[36:39]
GEMM_MMA_I8 v[40:43], v[210:211], v[202:203], v[40:43]
GEMM_MMA_I8 v[44:47], v[210:211], v[206:207], v[44:47]
GEMM_LDS_TO_REG v[208:211], v225, 4096
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[48:51], v[212:213], v[192:193], v[48:51]
GEMM_MMA_I8 v[52:55], v[212:213], v[196:197], v[52:55]
GEMM_MMA_I8 v[56:59], v[212:213], v[200:201], v[56:59]
GEMM_MMA_I8 v[60:63], v[212:213], v[204:205], v[60:63]
GEMM_MMA_I8 v[48:51], v[214:215], v[194:195], v[48:51]
GEMM_MMA_I8 v[52:55], v[214:215], v[198:199], v[52:55]
GEMM_MMA_I8 v[56:59], v[214:215], v[202:203], v[56:59]
GEMM_MMA_I8 v[60:63], v[214:215], v[206:207], v[60:63]
GEMM_LDS_TO_REG v[212:215], v225, 5120
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[64:67], v[208:209], v[192:193], v[64:67]
GEMM_MMA_I8 v[68:71], v[208:209], v[196:197], v[68:71]
GEMM_MMA_I8 v[72:75], v[208:209], v[200:201], v[72:75]
GEMM_MMA_I8 v[76:79], v[208:209], v[204:205], v[76:79]
GEMM_MMA_I8 v[64:67], v[210:211], v[194:195], v[64:67]
GEMM_MMA_I8 v[68:71], v[210:211], v[198:199], v[68:71]
GEMM_MMA_I8 v[72:75], v[210:211], v[202:203], v[72:75]
GEMM_MMA_I8 v[76:79], v[210:211], v[206:207], v[76:79]
GEMM_LDS_TO_REG v[208:211], v225, 6144
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[80:83], v[212:213], v[192:193], v[80:83]
GEMM_MMA_I8 v[84:87], v[212:213], v[196:197], v[84:87]
GEMM_MMA_I8 v[88:91], v[212:213], v[200:201], v[88:91]
GEMM_MMA_I8 v[92:95], v[212:213], v[204:205], v[92:95]
GEMM_MMA_I8 v[80:83], v[214:215], v[194:195], v[80:83]
GEMM_MMA_I8 v[84:87], v[214:215], v[198:199], v[84:87]
GEMM_MMA_I8 v[88:91], v[214:215], v[202:203], v[88:91]
GEMM_MMA_I8 v[92:95], v[214:215], v[206:207], v[92:95]
GEMM_LDS_TO_REG v[212:215], v225, 7168
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[96:99], v[208:209], v[192:193], v[96:99]
GEMM_MMA_I8 v[100:103], v[208:209], v[196:197], v[100:103]
GEMM_MMA_I8 v[104:107], v[208:209], v[200:201], v[104:107]
GEMM_MMA_I8 v[108:111], v[208:209], v[204:205], v[108:111]
GEMM_MMA_I8 v[96:99], v[210:211], v[194:195], v[96:99]
GEMM_MMA_I8 v[100:103], v[210:211], v[198:199], v[100:103]
GEMM_MMA_I8 v[104:107], v[210:211], v[202:203], v[104:107]
GEMM_MMA_I8 v[108:111], v[210:211], v[206:207], v[108:111]
GEMM_LDS_TO_REG v[208:211], v225, 8192
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[112:115], v[212:213], v[192:193], v[112:115]
GEMM_MMA_I8 v[116:119], v[212:213], v[196:197], v[116:119]
GEMM_MMA_I8 v[120:123], v[212:213], v[200:201], v[120:123]
GEMM_MMA_I8 v[124:127], v[212:213], v[204:205], v[124:127]
GEMM_MMA_I8 v[112:115], v[214:215], v[194:195], v[112:115]
GEMM_MMA_I8 v[116:119], v[214:215], v[198:199], v[116:119]
GEMM_MMA_I8 v[120:123], v[214:215], v[202:203], v[120:123]
GEMM_MMA_I8 v[124:127], v[214:215], v[206:207], v[124:127]
GEMM_LDS_TO_REG v[212:215], v225, 9216
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[128:131], v[208:209], v[192:193], v[128:131]
GEMM_MMA_I8 v[132:135], v[208:209], v[196:197], v[132:135]
GEMM_MMA_I8 v[136:139], v[208:209], v[200:201], v[136:139]
GEMM_MMA_I8 v[140:143], v[208:209], v[204:205], v[140:143]
GEMM_MMA_I8 v[128:131], v[210:211], v[194:195], v[128:131]
GEMM_MMA_I8 v[132:135], v[210:211], v[198:199], v[132:135]
GEMM_MMA_I8 v[136:139], v[210:211], v[202:203], v[136:139]
GEMM_MMA_I8 v[140:143], v[210:211], v[206:207], v[140:143]
GEMM_LDS_TO_REG v[208:211], v225, 10240
GEMM_WAIT_LGKM 1
GEMM_MMA_I8 v[144:147], v[212:213], v[192:193], v[144:147]
GEMM_MMA_I8 v[148:151], v[212:213], v[196:197], v[148:151]
GEMM_MMA_I8 v[152:155], v[212:213], v[200:201], v[152:155]
GEMM_MMA_I8 v[156:159], v[212:213], v[204:205], v[156:159]
GEMM_MMA_I8 v[144:147], v[214:215], v[194:195], v[144:147]
GEMM_MMA_I8 v[148:151], v[214:215], v[198:199], v[148:151]
GEMM_MMA_I8 v[152:155], v[214:215], v[202:203], v[152:155]
GEMM_MMA_I8 v[156:159], v[214:215], v[206:207], v[156:159]
GEMM_WAIT_LGKM 0
GEMM_MMA_I8 v[160:163], v[208:209], v[192:193], v[160:163]
GEMM_MMA_I8 v[164:167], v[208:209], v[196:197], v[164:167]
GEMM_MMA_I8 v[168:171], v[208:209], v[200:201], v[168:171]
GEMM_MMA_I8 v[172:175], v[208:209], v[204:205], v[172:175]
GEMM_MMA_I8 v[160:163], v[210:211], v[194:195], v[160:163]
GEMM_MMA_I8 v[164:167], v[210:211], v[198:199], v[164:167]
GEMM_MMA_I8 v[168:171], v[210:211], v[202:203], v[168:171]
GEMM_MMA_I8 v[172:175], v[210:211], v[206:207], v[172:175]
s_cmp_lg_u32 s24, 0
s_cbranch_scc1 .L_pair
GEMM_WAIT_VM 0
s_load_dwordx4 s[0:3], s[4:5], 0x28
GEMM_WAIT_LGKM 0
v_mov_b32_e32 v227, s13
v_lshrrev_b32_e32 v218, 4, v216
v_and_b32_e32 v218, 15, v218
v_lshrrev_b32_e32 v219, 8, v216
v_lshlrev_b32_e32 v219, 4, v219
v_lshlrev_b32_e32 v220, 6, v217
v_lshlrev_b32_e32 v220, 2, v220
v_add_u32_e32 v219, v220, v219
v_add_u32_e32 v218, s22, v218
v_add_u32_e32 v219, s23, v219
global_load_dwordx4 v[176:179], v219, s[2:3] offset:0
global_load_dwordx4 v[180:183], v219, s[2:3] offset:64
global_load_dwordx4 v[184:187], v219, s[2:3] offset:128
global_load_dwordx4 v[188:191], v219, s[2:3] offset:192
v_add_u32_e32 v223, 0, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_0
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v0, v0
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v0, v194, v0
v_lshrrev_b32_e32 v194, 16, v0
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v0, 0x7fff, v0
v_add_u32_e32 v0, v194, v0
v_cvt_f32_i32 v1, v1
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v1, v194, v1
v_lshrrev_b32_e32 v194, 16, v1
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v1, 0x7fff, v1
v_add_u32_e32 v1, v194, v1
v_cvt_f32_i32 v2, v2
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v2, v194, v2
v_lshrrev_b32_e32 v194, 16, v2
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v2, 0x7fff, v2
v_add_u32_e32 v2, v194, v2
v_cvt_f32_i32 v3, v3
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v3, v194, v3
v_lshrrev_b32_e32 v194, 16, v3
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v3, 0x7fff, v3
v_add_u32_e32 v3, v194, v3
v_lshrrev_b32_e32 v0, 16, v0
v_and_b32_e32 v1, 0xffff0000, v1
v_or_b32_e32 v0, v0, v1
v_lshrrev_b32_e32 v2, 16, v2
v_and_b32_e32 v3, 0xffff0000, v3
v_or_b32_e32 v1, v2, v3
global_store_dwordx2 v[221:222], v[0:1], off offset:0 
v_cvt_f32_i32 v4, v4
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v4, v194, v4
v_lshrrev_b32_e32 v194, 16, v4
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v4, 0x7fff, v4
v_add_u32_e32 v4, v194, v4
v_cvt_f32_i32 v5, v5
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v5, v194, v5
v_lshrrev_b32_e32 v194, 16, v5
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v5, 0x7fff, v5
v_add_u32_e32 v5, v194, v5
v_cvt_f32_i32 v6, v6
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v6, v194, v6
v_lshrrev_b32_e32 v194, 16, v6
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v6, 0x7fff, v6
v_add_u32_e32 v6, v194, v6
v_cvt_f32_i32 v7, v7
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v7, v194, v7
v_lshrrev_b32_e32 v194, 16, v7
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v7, 0x7fff, v7
v_add_u32_e32 v7, v194, v7
v_lshrrev_b32_e32 v4, 16, v4
v_and_b32_e32 v5, 0xffff0000, v5
v_or_b32_e32 v4, v4, v5
v_lshrrev_b32_e32 v6, 16, v6
v_and_b32_e32 v7, 0xffff0000, v7
v_or_b32_e32 v5, v6, v7
global_store_dwordx2 v[221:222], v[4:5], off offset:32 
v_cvt_f32_i32 v8, v8
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v8, v194, v8
v_lshrrev_b32_e32 v194, 16, v8
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v8, 0x7fff, v8
v_add_u32_e32 v8, v194, v8
v_cvt_f32_i32 v9, v9
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v9, v194, v9
v_lshrrev_b32_e32 v194, 16, v9
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v9, 0x7fff, v9
v_add_u32_e32 v9, v194, v9
v_cvt_f32_i32 v10, v10
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v10, v194, v10
v_lshrrev_b32_e32 v194, 16, v10
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v10, 0x7fff, v10
v_add_u32_e32 v10, v194, v10
v_cvt_f32_i32 v11, v11
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v11, v194, v11
v_lshrrev_b32_e32 v194, 16, v11
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v11, 0x7fff, v11
v_add_u32_e32 v11, v194, v11
v_lshrrev_b32_e32 v8, 16, v8
v_and_b32_e32 v9, 0xffff0000, v9
v_or_b32_e32 v8, v8, v9
v_lshrrev_b32_e32 v10, 16, v10
v_and_b32_e32 v11, 0xffff0000, v11
v_or_b32_e32 v9, v10, v11
global_store_dwordx2 v[221:222], v[8:9], off offset:64 
v_cvt_f32_i32 v12, v12
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v12, v194, v12
v_lshrrev_b32_e32 v194, 16, v12
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v12, 0x7fff, v12
v_add_u32_e32 v12, v194, v12
v_cvt_f32_i32 v13, v13
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v13, v194, v13
v_lshrrev_b32_e32 v194, 16, v13
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v13, 0x7fff, v13
v_add_u32_e32 v13, v194, v13
v_cvt_f32_i32 v14, v14
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v14, v194, v14
v_lshrrev_b32_e32 v194, 16, v14
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v14, 0x7fff, v14
v_add_u32_e32 v14, v194, v14
v_cvt_f32_i32 v15, v15
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v15, v194, v15
v_lshrrev_b32_e32 v194, 16, v15
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v15, 0x7fff, v15
v_add_u32_e32 v15, v194, v15
v_lshrrev_b32_e32 v12, 16, v12
v_and_b32_e32 v13, 0xffff0000, v13
v_or_b32_e32 v12, v12, v13
v_lshrrev_b32_e32 v14, 16, v14
v_and_b32_e32 v15, 0xffff0000, v15
v_or_b32_e32 v13, v14, v15
global_store_dwordx2 v[221:222], v[12:13], off offset:96 
.L_store_skip_0:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 16, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_1
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v16, v16
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v16, v194, v16
v_lshrrev_b32_e32 v194, 16, v16
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v16, 0x7fff, v16
v_add_u32_e32 v16, v194, v16
v_cvt_f32_i32 v17, v17
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v17, v194, v17
v_lshrrev_b32_e32 v194, 16, v17
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v17, 0x7fff, v17
v_add_u32_e32 v17, v194, v17
v_cvt_f32_i32 v18, v18
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v18, v194, v18
v_lshrrev_b32_e32 v194, 16, v18
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v18, 0x7fff, v18
v_add_u32_e32 v18, v194, v18
v_cvt_f32_i32 v19, v19
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v19, v194, v19
v_lshrrev_b32_e32 v194, 16, v19
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v19, 0x7fff, v19
v_add_u32_e32 v19, v194, v19
v_lshrrev_b32_e32 v16, 16, v16
v_and_b32_e32 v17, 0xffff0000, v17
v_or_b32_e32 v16, v16, v17
v_lshrrev_b32_e32 v18, 16, v18
v_and_b32_e32 v19, 0xffff0000, v19
v_or_b32_e32 v17, v18, v19
global_store_dwordx2 v[221:222], v[16:17], off offset:0 
v_cvt_f32_i32 v20, v20
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v20, v194, v20
v_lshrrev_b32_e32 v194, 16, v20
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v20, 0x7fff, v20
v_add_u32_e32 v20, v194, v20
v_cvt_f32_i32 v21, v21
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v21, v194, v21
v_lshrrev_b32_e32 v194, 16, v21
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v21, 0x7fff, v21
v_add_u32_e32 v21, v194, v21
v_cvt_f32_i32 v22, v22
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v22, v194, v22
v_lshrrev_b32_e32 v194, 16, v22
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v22, 0x7fff, v22
v_add_u32_e32 v22, v194, v22
v_cvt_f32_i32 v23, v23
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v23, v194, v23
v_lshrrev_b32_e32 v194, 16, v23
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v23, 0x7fff, v23
v_add_u32_e32 v23, v194, v23
v_lshrrev_b32_e32 v20, 16, v20
v_and_b32_e32 v21, 0xffff0000, v21
v_or_b32_e32 v20, v20, v21
v_lshrrev_b32_e32 v22, 16, v22
v_and_b32_e32 v23, 0xffff0000, v23
v_or_b32_e32 v21, v22, v23
global_store_dwordx2 v[221:222], v[20:21], off offset:32 
v_cvt_f32_i32 v24, v24
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v24, v194, v24
v_lshrrev_b32_e32 v194, 16, v24
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v24, 0x7fff, v24
v_add_u32_e32 v24, v194, v24
v_cvt_f32_i32 v25, v25
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v25, v194, v25
v_lshrrev_b32_e32 v194, 16, v25
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v25, 0x7fff, v25
v_add_u32_e32 v25, v194, v25
v_cvt_f32_i32 v26, v26
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v26, v194, v26
v_lshrrev_b32_e32 v194, 16, v26
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v26, 0x7fff, v26
v_add_u32_e32 v26, v194, v26
v_cvt_f32_i32 v27, v27
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v27, v194, v27
v_lshrrev_b32_e32 v194, 16, v27
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v27, 0x7fff, v27
v_add_u32_e32 v27, v194, v27
v_lshrrev_b32_e32 v24, 16, v24
v_and_b32_e32 v25, 0xffff0000, v25
v_or_b32_e32 v24, v24, v25
v_lshrrev_b32_e32 v26, 16, v26
v_and_b32_e32 v27, 0xffff0000, v27
v_or_b32_e32 v25, v26, v27
global_store_dwordx2 v[221:222], v[24:25], off offset:64 
v_cvt_f32_i32 v28, v28
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v28, v194, v28
v_lshrrev_b32_e32 v194, 16, v28
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v28, 0x7fff, v28
v_add_u32_e32 v28, v194, v28
v_cvt_f32_i32 v29, v29
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v29, v194, v29
v_lshrrev_b32_e32 v194, 16, v29
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v29, 0x7fff, v29
v_add_u32_e32 v29, v194, v29
v_cvt_f32_i32 v30, v30
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v30, v194, v30
v_lshrrev_b32_e32 v194, 16, v30
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v30, 0x7fff, v30
v_add_u32_e32 v30, v194, v30
v_cvt_f32_i32 v31, v31
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v31, v194, v31
v_lshrrev_b32_e32 v194, 16, v31
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v31, 0x7fff, v31
v_add_u32_e32 v31, v194, v31
v_lshrrev_b32_e32 v28, 16, v28
v_and_b32_e32 v29, 0xffff0000, v29
v_or_b32_e32 v28, v28, v29
v_lshrrev_b32_e32 v30, 16, v30
v_and_b32_e32 v31, 0xffff0000, v31
v_or_b32_e32 v29, v30, v31
global_store_dwordx2 v[221:222], v[28:29], off offset:96 
.L_store_skip_1:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 32, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_2
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v32, v32
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v32, v194, v32
v_lshrrev_b32_e32 v194, 16, v32
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v32, 0x7fff, v32
v_add_u32_e32 v32, v194, v32
v_cvt_f32_i32 v33, v33
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v33, v194, v33
v_lshrrev_b32_e32 v194, 16, v33
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v33, 0x7fff, v33
v_add_u32_e32 v33, v194, v33
v_cvt_f32_i32 v34, v34
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v34, v194, v34
v_lshrrev_b32_e32 v194, 16, v34
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v34, 0x7fff, v34
v_add_u32_e32 v34, v194, v34
v_cvt_f32_i32 v35, v35
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v35, v194, v35
v_lshrrev_b32_e32 v194, 16, v35
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v35, 0x7fff, v35
v_add_u32_e32 v35, v194, v35
v_lshrrev_b32_e32 v32, 16, v32
v_and_b32_e32 v33, 0xffff0000, v33
v_or_b32_e32 v32, v32, v33
v_lshrrev_b32_e32 v34, 16, v34
v_and_b32_e32 v35, 0xffff0000, v35
v_or_b32_e32 v33, v34, v35
global_store_dwordx2 v[221:222], v[32:33], off offset:0 
v_cvt_f32_i32 v36, v36
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v36, v194, v36
v_lshrrev_b32_e32 v194, 16, v36
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v36, 0x7fff, v36
v_add_u32_e32 v36, v194, v36
v_cvt_f32_i32 v37, v37
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v37, v194, v37
v_lshrrev_b32_e32 v194, 16, v37
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v37, 0x7fff, v37
v_add_u32_e32 v37, v194, v37
v_cvt_f32_i32 v38, v38
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v38, v194, v38
v_lshrrev_b32_e32 v194, 16, v38
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v38, 0x7fff, v38
v_add_u32_e32 v38, v194, v38
v_cvt_f32_i32 v39, v39
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v39, v194, v39
v_lshrrev_b32_e32 v194, 16, v39
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v39, 0x7fff, v39
v_add_u32_e32 v39, v194, v39
v_lshrrev_b32_e32 v36, 16, v36
v_and_b32_e32 v37, 0xffff0000, v37
v_or_b32_e32 v36, v36, v37
v_lshrrev_b32_e32 v38, 16, v38
v_and_b32_e32 v39, 0xffff0000, v39
v_or_b32_e32 v37, v38, v39
global_store_dwordx2 v[221:222], v[36:37], off offset:32 
v_cvt_f32_i32 v40, v40
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v40, v194, v40
v_lshrrev_b32_e32 v194, 16, v40
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v40, 0x7fff, v40
v_add_u32_e32 v40, v194, v40
v_cvt_f32_i32 v41, v41
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v41, v194, v41
v_lshrrev_b32_e32 v194, 16, v41
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v41, 0x7fff, v41
v_add_u32_e32 v41, v194, v41
v_cvt_f32_i32 v42, v42
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v42, v194, v42
v_lshrrev_b32_e32 v194, 16, v42
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v42, 0x7fff, v42
v_add_u32_e32 v42, v194, v42
v_cvt_f32_i32 v43, v43
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v43, v194, v43
v_lshrrev_b32_e32 v194, 16, v43
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v43, 0x7fff, v43
v_add_u32_e32 v43, v194, v43
v_lshrrev_b32_e32 v40, 16, v40
v_and_b32_e32 v41, 0xffff0000, v41
v_or_b32_e32 v40, v40, v41
v_lshrrev_b32_e32 v42, 16, v42
v_and_b32_e32 v43, 0xffff0000, v43
v_or_b32_e32 v41, v42, v43
global_store_dwordx2 v[221:222], v[40:41], off offset:64 
v_cvt_f32_i32 v44, v44
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v44, v194, v44
v_lshrrev_b32_e32 v194, 16, v44
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v44, 0x7fff, v44
v_add_u32_e32 v44, v194, v44
v_cvt_f32_i32 v45, v45
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v45, v194, v45
v_lshrrev_b32_e32 v194, 16, v45
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v45, 0x7fff, v45
v_add_u32_e32 v45, v194, v45
v_cvt_f32_i32 v46, v46
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v46, v194, v46
v_lshrrev_b32_e32 v194, 16, v46
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v46, 0x7fff, v46
v_add_u32_e32 v46, v194, v46
v_cvt_f32_i32 v47, v47
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v47, v194, v47
v_lshrrev_b32_e32 v194, 16, v47
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v47, 0x7fff, v47
v_add_u32_e32 v47, v194, v47
v_lshrrev_b32_e32 v44, 16, v44
v_and_b32_e32 v45, 0xffff0000, v45
v_or_b32_e32 v44, v44, v45
v_lshrrev_b32_e32 v46, 16, v46
v_and_b32_e32 v47, 0xffff0000, v47
v_or_b32_e32 v45, v46, v47
global_store_dwordx2 v[221:222], v[44:45], off offset:96 
.L_store_skip_2:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 48, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_3
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v48, v48
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v48, v194, v48
v_lshrrev_b32_e32 v194, 16, v48
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v48, 0x7fff, v48
v_add_u32_e32 v48, v194, v48
v_cvt_f32_i32 v49, v49
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v49, v194, v49
v_lshrrev_b32_e32 v194, 16, v49
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v49, 0x7fff, v49
v_add_u32_e32 v49, v194, v49
v_cvt_f32_i32 v50, v50
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v50, v194, v50
v_lshrrev_b32_e32 v194, 16, v50
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v50, 0x7fff, v50
v_add_u32_e32 v50, v194, v50
v_cvt_f32_i32 v51, v51
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v51, v194, v51
v_lshrrev_b32_e32 v194, 16, v51
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v51, 0x7fff, v51
v_add_u32_e32 v51, v194, v51
v_lshrrev_b32_e32 v48, 16, v48
v_and_b32_e32 v49, 0xffff0000, v49
v_or_b32_e32 v48, v48, v49
v_lshrrev_b32_e32 v50, 16, v50
v_and_b32_e32 v51, 0xffff0000, v51
v_or_b32_e32 v49, v50, v51
global_store_dwordx2 v[221:222], v[48:49], off offset:0 
v_cvt_f32_i32 v52, v52
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v52, v194, v52
v_lshrrev_b32_e32 v194, 16, v52
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v52, 0x7fff, v52
v_add_u32_e32 v52, v194, v52
v_cvt_f32_i32 v53, v53
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v53, v194, v53
v_lshrrev_b32_e32 v194, 16, v53
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v53, 0x7fff, v53
v_add_u32_e32 v53, v194, v53
v_cvt_f32_i32 v54, v54
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v54, v194, v54
v_lshrrev_b32_e32 v194, 16, v54
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v54, 0x7fff, v54
v_add_u32_e32 v54, v194, v54
v_cvt_f32_i32 v55, v55
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v55, v194, v55
v_lshrrev_b32_e32 v194, 16, v55
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v55, 0x7fff, v55
v_add_u32_e32 v55, v194, v55
v_lshrrev_b32_e32 v52, 16, v52
v_and_b32_e32 v53, 0xffff0000, v53
v_or_b32_e32 v52, v52, v53
v_lshrrev_b32_e32 v54, 16, v54
v_and_b32_e32 v55, 0xffff0000, v55
v_or_b32_e32 v53, v54, v55
global_store_dwordx2 v[221:222], v[52:53], off offset:32 
v_cvt_f32_i32 v56, v56
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v56, v194, v56
v_lshrrev_b32_e32 v194, 16, v56
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v56, 0x7fff, v56
v_add_u32_e32 v56, v194, v56
v_cvt_f32_i32 v57, v57
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v57, v194, v57
v_lshrrev_b32_e32 v194, 16, v57
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v57, 0x7fff, v57
v_add_u32_e32 v57, v194, v57
v_cvt_f32_i32 v58, v58
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v58, v194, v58
v_lshrrev_b32_e32 v194, 16, v58
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v58, 0x7fff, v58
v_add_u32_e32 v58, v194, v58
v_cvt_f32_i32 v59, v59
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v59, v194, v59
v_lshrrev_b32_e32 v194, 16, v59
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v59, 0x7fff, v59
v_add_u32_e32 v59, v194, v59
v_lshrrev_b32_e32 v56, 16, v56
v_and_b32_e32 v57, 0xffff0000, v57
v_or_b32_e32 v56, v56, v57
v_lshrrev_b32_e32 v58, 16, v58
v_and_b32_e32 v59, 0xffff0000, v59
v_or_b32_e32 v57, v58, v59
global_store_dwordx2 v[221:222], v[56:57], off offset:64 
v_cvt_f32_i32 v60, v60
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v60, v194, v60
v_lshrrev_b32_e32 v194, 16, v60
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v60, 0x7fff, v60
v_add_u32_e32 v60, v194, v60
v_cvt_f32_i32 v61, v61
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v61, v194, v61
v_lshrrev_b32_e32 v194, 16, v61
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v61, 0x7fff, v61
v_add_u32_e32 v61, v194, v61
v_cvt_f32_i32 v62, v62
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v62, v194, v62
v_lshrrev_b32_e32 v194, 16, v62
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v62, 0x7fff, v62
v_add_u32_e32 v62, v194, v62
v_cvt_f32_i32 v63, v63
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v63, v194, v63
v_lshrrev_b32_e32 v194, 16, v63
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v63, 0x7fff, v63
v_add_u32_e32 v63, v194, v63
v_lshrrev_b32_e32 v60, 16, v60
v_and_b32_e32 v61, 0xffff0000, v61
v_or_b32_e32 v60, v60, v61
v_lshrrev_b32_e32 v62, 16, v62
v_and_b32_e32 v63, 0xffff0000, v63
v_or_b32_e32 v61, v62, v63
global_store_dwordx2 v[221:222], v[60:61], off offset:96 
.L_store_skip_3:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 64, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_4
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v64, v64
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v64, v194, v64
v_lshrrev_b32_e32 v194, 16, v64
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v64, 0x7fff, v64
v_add_u32_e32 v64, v194, v64
v_cvt_f32_i32 v65, v65
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v65, v194, v65
v_lshrrev_b32_e32 v194, 16, v65
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v65, 0x7fff, v65
v_add_u32_e32 v65, v194, v65
v_cvt_f32_i32 v66, v66
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v66, v194, v66
v_lshrrev_b32_e32 v194, 16, v66
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v66, 0x7fff, v66
v_add_u32_e32 v66, v194, v66
v_cvt_f32_i32 v67, v67
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v67, v194, v67
v_lshrrev_b32_e32 v194, 16, v67
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v67, 0x7fff, v67
v_add_u32_e32 v67, v194, v67
v_lshrrev_b32_e32 v64, 16, v64
v_and_b32_e32 v65, 0xffff0000, v65
v_or_b32_e32 v64, v64, v65
v_lshrrev_b32_e32 v66, 16, v66
v_and_b32_e32 v67, 0xffff0000, v67
v_or_b32_e32 v65, v66, v67
global_store_dwordx2 v[221:222], v[64:65], off offset:0 
v_cvt_f32_i32 v68, v68
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v68, v194, v68
v_lshrrev_b32_e32 v194, 16, v68
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v68, 0x7fff, v68
v_add_u32_e32 v68, v194, v68
v_cvt_f32_i32 v69, v69
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v69, v194, v69
v_lshrrev_b32_e32 v194, 16, v69
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v69, 0x7fff, v69
v_add_u32_e32 v69, v194, v69
v_cvt_f32_i32 v70, v70
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v70, v194, v70
v_lshrrev_b32_e32 v194, 16, v70
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v70, 0x7fff, v70
v_add_u32_e32 v70, v194, v70
v_cvt_f32_i32 v71, v71
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v71, v194, v71
v_lshrrev_b32_e32 v194, 16, v71
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v71, 0x7fff, v71
v_add_u32_e32 v71, v194, v71
v_lshrrev_b32_e32 v68, 16, v68
v_and_b32_e32 v69, 0xffff0000, v69
v_or_b32_e32 v68, v68, v69
v_lshrrev_b32_e32 v70, 16, v70
v_and_b32_e32 v71, 0xffff0000, v71
v_or_b32_e32 v69, v70, v71
global_store_dwordx2 v[221:222], v[68:69], off offset:32 
v_cvt_f32_i32 v72, v72
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v72, v194, v72
v_lshrrev_b32_e32 v194, 16, v72
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v72, 0x7fff, v72
v_add_u32_e32 v72, v194, v72
v_cvt_f32_i32 v73, v73
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v73, v194, v73
v_lshrrev_b32_e32 v194, 16, v73
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v73, 0x7fff, v73
v_add_u32_e32 v73, v194, v73
v_cvt_f32_i32 v74, v74
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v74, v194, v74
v_lshrrev_b32_e32 v194, 16, v74
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v74, 0x7fff, v74
v_add_u32_e32 v74, v194, v74
v_cvt_f32_i32 v75, v75
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v75, v194, v75
v_lshrrev_b32_e32 v194, 16, v75
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v75, 0x7fff, v75
v_add_u32_e32 v75, v194, v75
v_lshrrev_b32_e32 v72, 16, v72
v_and_b32_e32 v73, 0xffff0000, v73
v_or_b32_e32 v72, v72, v73
v_lshrrev_b32_e32 v74, 16, v74
v_and_b32_e32 v75, 0xffff0000, v75
v_or_b32_e32 v73, v74, v75
global_store_dwordx2 v[221:222], v[72:73], off offset:64 
v_cvt_f32_i32 v76, v76
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v76, v194, v76
v_lshrrev_b32_e32 v194, 16, v76
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v76, 0x7fff, v76
v_add_u32_e32 v76, v194, v76
v_cvt_f32_i32 v77, v77
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v77, v194, v77
v_lshrrev_b32_e32 v194, 16, v77
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v77, 0x7fff, v77
v_add_u32_e32 v77, v194, v77
v_cvt_f32_i32 v78, v78
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v78, v194, v78
v_lshrrev_b32_e32 v194, 16, v78
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v78, 0x7fff, v78
v_add_u32_e32 v78, v194, v78
v_cvt_f32_i32 v79, v79
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v79, v194, v79
v_lshrrev_b32_e32 v194, 16, v79
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v79, 0x7fff, v79
v_add_u32_e32 v79, v194, v79
v_lshrrev_b32_e32 v76, 16, v76
v_and_b32_e32 v77, 0xffff0000, v77
v_or_b32_e32 v76, v76, v77
v_lshrrev_b32_e32 v78, 16, v78
v_and_b32_e32 v79, 0xffff0000, v79
v_or_b32_e32 v77, v78, v79
global_store_dwordx2 v[221:222], v[76:77], off offset:96 
.L_store_skip_4:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 80, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_5
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v80, v80
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v80, v194, v80
v_lshrrev_b32_e32 v194, 16, v80
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v80, 0x7fff, v80
v_add_u32_e32 v80, v194, v80
v_cvt_f32_i32 v81, v81
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v81, v194, v81
v_lshrrev_b32_e32 v194, 16, v81
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v81, 0x7fff, v81
v_add_u32_e32 v81, v194, v81
v_cvt_f32_i32 v82, v82
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v82, v194, v82
v_lshrrev_b32_e32 v194, 16, v82
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v82, 0x7fff, v82
v_add_u32_e32 v82, v194, v82
v_cvt_f32_i32 v83, v83
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v83, v194, v83
v_lshrrev_b32_e32 v194, 16, v83
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v83, 0x7fff, v83
v_add_u32_e32 v83, v194, v83
v_lshrrev_b32_e32 v80, 16, v80
v_and_b32_e32 v81, 0xffff0000, v81
v_or_b32_e32 v80, v80, v81
v_lshrrev_b32_e32 v82, 16, v82
v_and_b32_e32 v83, 0xffff0000, v83
v_or_b32_e32 v81, v82, v83
global_store_dwordx2 v[221:222], v[80:81], off offset:0 
v_cvt_f32_i32 v84, v84
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v84, v194, v84
v_lshrrev_b32_e32 v194, 16, v84
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v84, 0x7fff, v84
v_add_u32_e32 v84, v194, v84
v_cvt_f32_i32 v85, v85
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v85, v194, v85
v_lshrrev_b32_e32 v194, 16, v85
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v85, 0x7fff, v85
v_add_u32_e32 v85, v194, v85
v_cvt_f32_i32 v86, v86
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v86, v194, v86
v_lshrrev_b32_e32 v194, 16, v86
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v86, 0x7fff, v86
v_add_u32_e32 v86, v194, v86
v_cvt_f32_i32 v87, v87
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v87, v194, v87
v_lshrrev_b32_e32 v194, 16, v87
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v87, 0x7fff, v87
v_add_u32_e32 v87, v194, v87
v_lshrrev_b32_e32 v84, 16, v84
v_and_b32_e32 v85, 0xffff0000, v85
v_or_b32_e32 v84, v84, v85
v_lshrrev_b32_e32 v86, 16, v86
v_and_b32_e32 v87, 0xffff0000, v87
v_or_b32_e32 v85, v86, v87
global_store_dwordx2 v[221:222], v[84:85], off offset:32 
v_cvt_f32_i32 v88, v88
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v88, v194, v88
v_lshrrev_b32_e32 v194, 16, v88
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v88, 0x7fff, v88
v_add_u32_e32 v88, v194, v88
v_cvt_f32_i32 v89, v89
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v89, v194, v89
v_lshrrev_b32_e32 v194, 16, v89
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v89, 0x7fff, v89
v_add_u32_e32 v89, v194, v89
v_cvt_f32_i32 v90, v90
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v90, v194, v90
v_lshrrev_b32_e32 v194, 16, v90
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v90, 0x7fff, v90
v_add_u32_e32 v90, v194, v90
v_cvt_f32_i32 v91, v91
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v91, v194, v91
v_lshrrev_b32_e32 v194, 16, v91
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v91, 0x7fff, v91
v_add_u32_e32 v91, v194, v91
v_lshrrev_b32_e32 v88, 16, v88
v_and_b32_e32 v89, 0xffff0000, v89
v_or_b32_e32 v88, v88, v89
v_lshrrev_b32_e32 v90, 16, v90
v_and_b32_e32 v91, 0xffff0000, v91
v_or_b32_e32 v89, v90, v91
global_store_dwordx2 v[221:222], v[88:89], off offset:64 
v_cvt_f32_i32 v92, v92
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v92, v194, v92
v_lshrrev_b32_e32 v194, 16, v92
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v92, 0x7fff, v92
v_add_u32_e32 v92, v194, v92
v_cvt_f32_i32 v93, v93
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v93, v194, v93
v_lshrrev_b32_e32 v194, 16, v93
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v93, 0x7fff, v93
v_add_u32_e32 v93, v194, v93
v_cvt_f32_i32 v94, v94
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v94, v194, v94
v_lshrrev_b32_e32 v194, 16, v94
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v94, 0x7fff, v94
v_add_u32_e32 v94, v194, v94
v_cvt_f32_i32 v95, v95
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v95, v194, v95
v_lshrrev_b32_e32 v194, 16, v95
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v95, 0x7fff, v95
v_add_u32_e32 v95, v194, v95
v_lshrrev_b32_e32 v92, 16, v92
v_and_b32_e32 v93, 0xffff0000, v93
v_or_b32_e32 v92, v92, v93
v_lshrrev_b32_e32 v94, 16, v94
v_and_b32_e32 v95, 0xffff0000, v95
v_or_b32_e32 v93, v94, v95
global_store_dwordx2 v[221:222], v[92:93], off offset:96 
.L_store_skip_5:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 96, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_6
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v96, v96
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v96, v194, v96
v_lshrrev_b32_e32 v194, 16, v96
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v96, 0x7fff, v96
v_add_u32_e32 v96, v194, v96
v_cvt_f32_i32 v97, v97
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v97, v194, v97
v_lshrrev_b32_e32 v194, 16, v97
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v97, 0x7fff, v97
v_add_u32_e32 v97, v194, v97
v_cvt_f32_i32 v98, v98
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v98, v194, v98
v_lshrrev_b32_e32 v194, 16, v98
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v98, 0x7fff, v98
v_add_u32_e32 v98, v194, v98
v_cvt_f32_i32 v99, v99
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v99, v194, v99
v_lshrrev_b32_e32 v194, 16, v99
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v99, 0x7fff, v99
v_add_u32_e32 v99, v194, v99
v_lshrrev_b32_e32 v96, 16, v96
v_and_b32_e32 v97, 0xffff0000, v97
v_or_b32_e32 v96, v96, v97
v_lshrrev_b32_e32 v98, 16, v98
v_and_b32_e32 v99, 0xffff0000, v99
v_or_b32_e32 v97, v98, v99
global_store_dwordx2 v[221:222], v[96:97], off offset:0 
v_cvt_f32_i32 v100, v100
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v100, v194, v100
v_lshrrev_b32_e32 v194, 16, v100
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v100, 0x7fff, v100
v_add_u32_e32 v100, v194, v100
v_cvt_f32_i32 v101, v101
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v101, v194, v101
v_lshrrev_b32_e32 v194, 16, v101
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v101, 0x7fff, v101
v_add_u32_e32 v101, v194, v101
v_cvt_f32_i32 v102, v102
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v102, v194, v102
v_lshrrev_b32_e32 v194, 16, v102
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v102, 0x7fff, v102
v_add_u32_e32 v102, v194, v102
v_cvt_f32_i32 v103, v103
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v103, v194, v103
v_lshrrev_b32_e32 v194, 16, v103
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v103, 0x7fff, v103
v_add_u32_e32 v103, v194, v103
v_lshrrev_b32_e32 v100, 16, v100
v_and_b32_e32 v101, 0xffff0000, v101
v_or_b32_e32 v100, v100, v101
v_lshrrev_b32_e32 v102, 16, v102
v_and_b32_e32 v103, 0xffff0000, v103
v_or_b32_e32 v101, v102, v103
global_store_dwordx2 v[221:222], v[100:101], off offset:32 
v_cvt_f32_i32 v104, v104
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v104, v194, v104
v_lshrrev_b32_e32 v194, 16, v104
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v104, 0x7fff, v104
v_add_u32_e32 v104, v194, v104
v_cvt_f32_i32 v105, v105
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v105, v194, v105
v_lshrrev_b32_e32 v194, 16, v105
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v105, 0x7fff, v105
v_add_u32_e32 v105, v194, v105
v_cvt_f32_i32 v106, v106
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v106, v194, v106
v_lshrrev_b32_e32 v194, 16, v106
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v106, 0x7fff, v106
v_add_u32_e32 v106, v194, v106
v_cvt_f32_i32 v107, v107
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v107, v194, v107
v_lshrrev_b32_e32 v194, 16, v107
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v107, 0x7fff, v107
v_add_u32_e32 v107, v194, v107
v_lshrrev_b32_e32 v104, 16, v104
v_and_b32_e32 v105, 0xffff0000, v105
v_or_b32_e32 v104, v104, v105
v_lshrrev_b32_e32 v106, 16, v106
v_and_b32_e32 v107, 0xffff0000, v107
v_or_b32_e32 v105, v106, v107
global_store_dwordx2 v[221:222], v[104:105], off offset:64 
v_cvt_f32_i32 v108, v108
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v108, v194, v108
v_lshrrev_b32_e32 v194, 16, v108
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v108, 0x7fff, v108
v_add_u32_e32 v108, v194, v108
v_cvt_f32_i32 v109, v109
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v109, v194, v109
v_lshrrev_b32_e32 v194, 16, v109
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v109, 0x7fff, v109
v_add_u32_e32 v109, v194, v109
v_cvt_f32_i32 v110, v110
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v110, v194, v110
v_lshrrev_b32_e32 v194, 16, v110
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v110, 0x7fff, v110
v_add_u32_e32 v110, v194, v110
v_cvt_f32_i32 v111, v111
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v111, v194, v111
v_lshrrev_b32_e32 v194, 16, v111
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v111, 0x7fff, v111
v_add_u32_e32 v111, v194, v111
v_lshrrev_b32_e32 v108, 16, v108
v_and_b32_e32 v109, 0xffff0000, v109
v_or_b32_e32 v108, v108, v109
v_lshrrev_b32_e32 v110, 16, v110
v_and_b32_e32 v111, 0xffff0000, v111
v_or_b32_e32 v109, v110, v111
global_store_dwordx2 v[221:222], v[108:109], off offset:96 
.L_store_skip_6:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 112, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_7
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v112, v112
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v112, v194, v112
v_lshrrev_b32_e32 v194, 16, v112
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v112, 0x7fff, v112
v_add_u32_e32 v112, v194, v112
v_cvt_f32_i32 v113, v113
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v113, v194, v113
v_lshrrev_b32_e32 v194, 16, v113
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v113, 0x7fff, v113
v_add_u32_e32 v113, v194, v113
v_cvt_f32_i32 v114, v114
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v114, v194, v114
v_lshrrev_b32_e32 v194, 16, v114
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v114, 0x7fff, v114
v_add_u32_e32 v114, v194, v114
v_cvt_f32_i32 v115, v115
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v115, v194, v115
v_lshrrev_b32_e32 v194, 16, v115
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v115, 0x7fff, v115
v_add_u32_e32 v115, v194, v115
v_lshrrev_b32_e32 v112, 16, v112
v_and_b32_e32 v113, 0xffff0000, v113
v_or_b32_e32 v112, v112, v113
v_lshrrev_b32_e32 v114, 16, v114
v_and_b32_e32 v115, 0xffff0000, v115
v_or_b32_e32 v113, v114, v115
global_store_dwordx2 v[221:222], v[112:113], off offset:0 
v_cvt_f32_i32 v116, v116
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v116, v194, v116
v_lshrrev_b32_e32 v194, 16, v116
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v116, 0x7fff, v116
v_add_u32_e32 v116, v194, v116
v_cvt_f32_i32 v117, v117
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v117, v194, v117
v_lshrrev_b32_e32 v194, 16, v117
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v117, 0x7fff, v117
v_add_u32_e32 v117, v194, v117
v_cvt_f32_i32 v118, v118
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v118, v194, v118
v_lshrrev_b32_e32 v194, 16, v118
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v118, 0x7fff, v118
v_add_u32_e32 v118, v194, v118
v_cvt_f32_i32 v119, v119
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v119, v194, v119
v_lshrrev_b32_e32 v194, 16, v119
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v119, 0x7fff, v119
v_add_u32_e32 v119, v194, v119
v_lshrrev_b32_e32 v116, 16, v116
v_and_b32_e32 v117, 0xffff0000, v117
v_or_b32_e32 v116, v116, v117
v_lshrrev_b32_e32 v118, 16, v118
v_and_b32_e32 v119, 0xffff0000, v119
v_or_b32_e32 v117, v118, v119
global_store_dwordx2 v[221:222], v[116:117], off offset:32 
v_cvt_f32_i32 v120, v120
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v120, v194, v120
v_lshrrev_b32_e32 v194, 16, v120
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v120, 0x7fff, v120
v_add_u32_e32 v120, v194, v120
v_cvt_f32_i32 v121, v121
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v121, v194, v121
v_lshrrev_b32_e32 v194, 16, v121
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v121, 0x7fff, v121
v_add_u32_e32 v121, v194, v121
v_cvt_f32_i32 v122, v122
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v122, v194, v122
v_lshrrev_b32_e32 v194, 16, v122
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v122, 0x7fff, v122
v_add_u32_e32 v122, v194, v122
v_cvt_f32_i32 v123, v123
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v123, v194, v123
v_lshrrev_b32_e32 v194, 16, v123
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v123, 0x7fff, v123
v_add_u32_e32 v123, v194, v123
v_lshrrev_b32_e32 v120, 16, v120
v_and_b32_e32 v121, 0xffff0000, v121
v_or_b32_e32 v120, v120, v121
v_lshrrev_b32_e32 v122, 16, v122
v_and_b32_e32 v123, 0xffff0000, v123
v_or_b32_e32 v121, v122, v123
global_store_dwordx2 v[221:222], v[120:121], off offset:64 
v_cvt_f32_i32 v124, v124
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v124, v194, v124
v_lshrrev_b32_e32 v194, 16, v124
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v124, 0x7fff, v124
v_add_u32_e32 v124, v194, v124
v_cvt_f32_i32 v125, v125
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v125, v194, v125
v_lshrrev_b32_e32 v194, 16, v125
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v125, 0x7fff, v125
v_add_u32_e32 v125, v194, v125
v_cvt_f32_i32 v126, v126
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v126, v194, v126
v_lshrrev_b32_e32 v194, 16, v126
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v126, 0x7fff, v126
v_add_u32_e32 v126, v194, v126
v_cvt_f32_i32 v127, v127
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v127, v194, v127
v_lshrrev_b32_e32 v194, 16, v127
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v127, 0x7fff, v127
v_add_u32_e32 v127, v194, v127
v_lshrrev_b32_e32 v124, 16, v124
v_and_b32_e32 v125, 0xffff0000, v125
v_or_b32_e32 v124, v124, v125
v_lshrrev_b32_e32 v126, 16, v126
v_and_b32_e32 v127, 0xffff0000, v127
v_or_b32_e32 v125, v126, v127
global_store_dwordx2 v[221:222], v[124:125], off offset:96 
.L_store_skip_7:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 128, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_8
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v128, v128
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v128, v194, v128
v_lshrrev_b32_e32 v194, 16, v128
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v128, 0x7fff, v128
v_add_u32_e32 v128, v194, v128
v_cvt_f32_i32 v129, v129
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v129, v194, v129
v_lshrrev_b32_e32 v194, 16, v129
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v129, 0x7fff, v129
v_add_u32_e32 v129, v194, v129
v_cvt_f32_i32 v130, v130
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v130, v194, v130
v_lshrrev_b32_e32 v194, 16, v130
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v130, 0x7fff, v130
v_add_u32_e32 v130, v194, v130
v_cvt_f32_i32 v131, v131
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v131, v194, v131
v_lshrrev_b32_e32 v194, 16, v131
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v131, 0x7fff, v131
v_add_u32_e32 v131, v194, v131
v_lshrrev_b32_e32 v128, 16, v128
v_and_b32_e32 v129, 0xffff0000, v129
v_or_b32_e32 v128, v128, v129
v_lshrrev_b32_e32 v130, 16, v130
v_and_b32_e32 v131, 0xffff0000, v131
v_or_b32_e32 v129, v130, v131
global_store_dwordx2 v[221:222], v[128:129], off offset:0 
v_cvt_f32_i32 v132, v132
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v132, v194, v132
v_lshrrev_b32_e32 v194, 16, v132
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v132, 0x7fff, v132
v_add_u32_e32 v132, v194, v132
v_cvt_f32_i32 v133, v133
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v133, v194, v133
v_lshrrev_b32_e32 v194, 16, v133
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v133, 0x7fff, v133
v_add_u32_e32 v133, v194, v133
v_cvt_f32_i32 v134, v134
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v134, v194, v134
v_lshrrev_b32_e32 v194, 16, v134
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v134, 0x7fff, v134
v_add_u32_e32 v134, v194, v134
v_cvt_f32_i32 v135, v135
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v135, v194, v135
v_lshrrev_b32_e32 v194, 16, v135
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v135, 0x7fff, v135
v_add_u32_e32 v135, v194, v135
v_lshrrev_b32_e32 v132, 16, v132
v_and_b32_e32 v133, 0xffff0000, v133
v_or_b32_e32 v132, v132, v133
v_lshrrev_b32_e32 v134, 16, v134
v_and_b32_e32 v135, 0xffff0000, v135
v_or_b32_e32 v133, v134, v135
global_store_dwordx2 v[221:222], v[132:133], off offset:32 
v_cvt_f32_i32 v136, v136
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v136, v194, v136
v_lshrrev_b32_e32 v194, 16, v136
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v136, 0x7fff, v136
v_add_u32_e32 v136, v194, v136
v_cvt_f32_i32 v137, v137
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v137, v194, v137
v_lshrrev_b32_e32 v194, 16, v137
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v137, 0x7fff, v137
v_add_u32_e32 v137, v194, v137
v_cvt_f32_i32 v138, v138
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v138, v194, v138
v_lshrrev_b32_e32 v194, 16, v138
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v138, 0x7fff, v138
v_add_u32_e32 v138, v194, v138
v_cvt_f32_i32 v139, v139
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v139, v194, v139
v_lshrrev_b32_e32 v194, 16, v139
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v139, 0x7fff, v139
v_add_u32_e32 v139, v194, v139
v_lshrrev_b32_e32 v136, 16, v136
v_and_b32_e32 v137, 0xffff0000, v137
v_or_b32_e32 v136, v136, v137
v_lshrrev_b32_e32 v138, 16, v138
v_and_b32_e32 v139, 0xffff0000, v139
v_or_b32_e32 v137, v138, v139
global_store_dwordx2 v[221:222], v[136:137], off offset:64 
v_cvt_f32_i32 v140, v140
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v140, v194, v140
v_lshrrev_b32_e32 v194, 16, v140
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v140, 0x7fff, v140
v_add_u32_e32 v140, v194, v140
v_cvt_f32_i32 v141, v141
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v141, v194, v141
v_lshrrev_b32_e32 v194, 16, v141
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v141, 0x7fff, v141
v_add_u32_e32 v141, v194, v141
v_cvt_f32_i32 v142, v142
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v142, v194, v142
v_lshrrev_b32_e32 v194, 16, v142
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v142, 0x7fff, v142
v_add_u32_e32 v142, v194, v142
v_cvt_f32_i32 v143, v143
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v143, v194, v143
v_lshrrev_b32_e32 v194, 16, v143
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v143, 0x7fff, v143
v_add_u32_e32 v143, v194, v143
v_lshrrev_b32_e32 v140, 16, v140
v_and_b32_e32 v141, 0xffff0000, v141
v_or_b32_e32 v140, v140, v141
v_lshrrev_b32_e32 v142, 16, v142
v_and_b32_e32 v143, 0xffff0000, v143
v_or_b32_e32 v141, v142, v143
global_store_dwordx2 v[221:222], v[140:141], off offset:96 
.L_store_skip_8:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 144, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_9
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v144, v144
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v144, v194, v144
v_lshrrev_b32_e32 v194, 16, v144
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v144, 0x7fff, v144
v_add_u32_e32 v144, v194, v144
v_cvt_f32_i32 v145, v145
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v145, v194, v145
v_lshrrev_b32_e32 v194, 16, v145
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v145, 0x7fff, v145
v_add_u32_e32 v145, v194, v145
v_cvt_f32_i32 v146, v146
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v146, v194, v146
v_lshrrev_b32_e32 v194, 16, v146
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v146, 0x7fff, v146
v_add_u32_e32 v146, v194, v146
v_cvt_f32_i32 v147, v147
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v147, v194, v147
v_lshrrev_b32_e32 v194, 16, v147
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v147, 0x7fff, v147
v_add_u32_e32 v147, v194, v147
v_lshrrev_b32_e32 v144, 16, v144
v_and_b32_e32 v145, 0xffff0000, v145
v_or_b32_e32 v144, v144, v145
v_lshrrev_b32_e32 v146, 16, v146
v_and_b32_e32 v147, 0xffff0000, v147
v_or_b32_e32 v145, v146, v147
global_store_dwordx2 v[221:222], v[144:145], off offset:0 
v_cvt_f32_i32 v148, v148
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v148, v194, v148
v_lshrrev_b32_e32 v194, 16, v148
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v148, 0x7fff, v148
v_add_u32_e32 v148, v194, v148
v_cvt_f32_i32 v149, v149
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v149, v194, v149
v_lshrrev_b32_e32 v194, 16, v149
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v149, 0x7fff, v149
v_add_u32_e32 v149, v194, v149
v_cvt_f32_i32 v150, v150
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v150, v194, v150
v_lshrrev_b32_e32 v194, 16, v150
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v150, 0x7fff, v150
v_add_u32_e32 v150, v194, v150
v_cvt_f32_i32 v151, v151
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v151, v194, v151
v_lshrrev_b32_e32 v194, 16, v151
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v151, 0x7fff, v151
v_add_u32_e32 v151, v194, v151
v_lshrrev_b32_e32 v148, 16, v148
v_and_b32_e32 v149, 0xffff0000, v149
v_or_b32_e32 v148, v148, v149
v_lshrrev_b32_e32 v150, 16, v150
v_and_b32_e32 v151, 0xffff0000, v151
v_or_b32_e32 v149, v150, v151
global_store_dwordx2 v[221:222], v[148:149], off offset:32 
v_cvt_f32_i32 v152, v152
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v152, v194, v152
v_lshrrev_b32_e32 v194, 16, v152
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v152, 0x7fff, v152
v_add_u32_e32 v152, v194, v152
v_cvt_f32_i32 v153, v153
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v153, v194, v153
v_lshrrev_b32_e32 v194, 16, v153
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v153, 0x7fff, v153
v_add_u32_e32 v153, v194, v153
v_cvt_f32_i32 v154, v154
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v154, v194, v154
v_lshrrev_b32_e32 v194, 16, v154
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v154, 0x7fff, v154
v_add_u32_e32 v154, v194, v154
v_cvt_f32_i32 v155, v155
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v155, v194, v155
v_lshrrev_b32_e32 v194, 16, v155
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v155, 0x7fff, v155
v_add_u32_e32 v155, v194, v155
v_lshrrev_b32_e32 v152, 16, v152
v_and_b32_e32 v153, 0xffff0000, v153
v_or_b32_e32 v152, v152, v153
v_lshrrev_b32_e32 v154, 16, v154
v_and_b32_e32 v155, 0xffff0000, v155
v_or_b32_e32 v153, v154, v155
global_store_dwordx2 v[221:222], v[152:153], off offset:64 
v_cvt_f32_i32 v156, v156
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v156, v194, v156
v_lshrrev_b32_e32 v194, 16, v156
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v156, 0x7fff, v156
v_add_u32_e32 v156, v194, v156
v_cvt_f32_i32 v157, v157
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v157, v194, v157
v_lshrrev_b32_e32 v194, 16, v157
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v157, 0x7fff, v157
v_add_u32_e32 v157, v194, v157
v_cvt_f32_i32 v158, v158
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v158, v194, v158
v_lshrrev_b32_e32 v194, 16, v158
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v158, 0x7fff, v158
v_add_u32_e32 v158, v194, v158
v_cvt_f32_i32 v159, v159
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v159, v194, v159
v_lshrrev_b32_e32 v194, 16, v159
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v159, 0x7fff, v159
v_add_u32_e32 v159, v194, v159
v_lshrrev_b32_e32 v156, 16, v156
v_and_b32_e32 v157, 0xffff0000, v157
v_or_b32_e32 v156, v156, v157
v_lshrrev_b32_e32 v158, 16, v158
v_and_b32_e32 v159, 0xffff0000, v159
v_or_b32_e32 v157, v158, v159
global_store_dwordx2 v[221:222], v[156:157], off offset:96 
.L_store_skip_9:
s_or_b64 exec, exec, s[28:29]
v_add_u32_e32 v223, 160, v218
v_cmp_gt_u32_e32 vcc, s14, v223
s_and_saveexec_b64 s[28:29], vcc
s_cbranch_execz .L_store_skip_10
v_lshlrev_b32_e32 v193, 2, v223
global_load_dword v192, v193, s[0:1]
v_mul_u32_u24_e32 v224, 28672, v223
v_add_u32_e32 v224, v219, v224
v_lshrrev_b32_e32 v224, 1, v224
v_add_co_u32_e32 v221, vcc, s12, v224
v_addc_co_u32_e32 v222, vcc, 0, v227, vcc
GEMM_WAIT_VM 0
v_cvt_f32_i32 v160, v160
v_mul_f32_e32 v194, v192, v176
v_mul_f32_e32 v160, v194, v160
v_lshrrev_b32_e32 v194, 16, v160
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v160, 0x7fff, v160
v_add_u32_e32 v160, v194, v160
v_cvt_f32_i32 v161, v161
v_mul_f32_e32 v194, v192, v177
v_mul_f32_e32 v161, v194, v161
v_lshrrev_b32_e32 v194, 16, v161
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v161, 0x7fff, v161
v_add_u32_e32 v161, v194, v161
v_cvt_f32_i32 v162, v162
v_mul_f32_e32 v194, v192, v178
v_mul_f32_e32 v162, v194, v162
v_lshrrev_b32_e32 v194, 16, v162
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v162, 0x7fff, v162
v_add_u32_e32 v162, v194, v162
v_cvt_f32_i32 v163, v163
v_mul_f32_e32 v194, v192, v179
v_mul_f32_e32 v163, v194, v163
v_lshrrev_b32_e32 v194, 16, v163
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v163, 0x7fff, v163
v_add_u32_e32 v163, v194, v163
v_lshrrev_b32_e32 v160, 16, v160
v_and_b32_e32 v161, 0xffff0000, v161
v_or_b32_e32 v160, v160, v161
v_lshrrev_b32_e32 v162, 16, v162
v_and_b32_e32 v163, 0xffff0000, v163
v_or_b32_e32 v161, v162, v163
global_store_dwordx2 v[221:222], v[160:161], off offset:0 
v_cvt_f32_i32 v164, v164
v_mul_f32_e32 v194, v192, v180
v_mul_f32_e32 v164, v194, v164
v_lshrrev_b32_e32 v194, 16, v164
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v164, 0x7fff, v164
v_add_u32_e32 v164, v194, v164
v_cvt_f32_i32 v165, v165
v_mul_f32_e32 v194, v192, v181
v_mul_f32_e32 v165, v194, v165
v_lshrrev_b32_e32 v194, 16, v165
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v165, 0x7fff, v165
v_add_u32_e32 v165, v194, v165
v_cvt_f32_i32 v166, v166
v_mul_f32_e32 v194, v192, v182
v_mul_f32_e32 v166, v194, v166
v_lshrrev_b32_e32 v194, 16, v166
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v166, 0x7fff, v166
v_add_u32_e32 v166, v194, v166
v_cvt_f32_i32 v167, v167
v_mul_f32_e32 v194, v192, v183
v_mul_f32_e32 v167, v194, v167
v_lshrrev_b32_e32 v194, 16, v167
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v167, 0x7fff, v167
v_add_u32_e32 v167, v194, v167
v_lshrrev_b32_e32 v164, 16, v164
v_and_b32_e32 v165, 0xffff0000, v165
v_or_b32_e32 v164, v164, v165
v_lshrrev_b32_e32 v166, 16, v166
v_and_b32_e32 v167, 0xffff0000, v167
v_or_b32_e32 v165, v166, v167
global_store_dwordx2 v[221:222], v[164:165], off offset:32 
v_cvt_f32_i32 v168, v168
v_mul_f32_e32 v194, v192, v184
v_mul_f32_e32 v168, v194, v168
v_lshrrev_b32_e32 v194, 16, v168
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v168, 0x7fff, v168
v_add_u32_e32 v168, v194, v168
v_cvt_f32_i32 v169, v169
v_mul_f32_e32 v194, v192, v185
v_mul_f32_e32 v169, v194, v169
v_lshrrev_b32_e32 v194, 16, v169
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v169, 0x7fff, v169
v_add_u32_e32 v169, v194, v169
v_cvt_f32_i32 v170, v170
v_mul_f32_e32 v194, v192, v186
v_mul_f32_e32 v170, v194, v170
v_lshrrev_b32_e32 v194, 16, v170
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v170, 0x7fff, v170
v_add_u32_e32 v170, v194, v170
v_cvt_f32_i32 v171, v171
v_mul_f32_e32 v194, v192, v187
v_mul_f32_e32 v171, v194, v171
v_lshrrev_b32_e32 v194, 16, v171
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v171, 0x7fff, v171
v_add_u32_e32 v171, v194, v171
v_lshrrev_b32_e32 v168, 16, v168
v_and_b32_e32 v169, 0xffff0000, v169
v_or_b32_e32 v168, v168, v169
v_lshrrev_b32_e32 v170, 16, v170
v_and_b32_e32 v171, 0xffff0000, v171
v_or_b32_e32 v169, v170, v171
global_store_dwordx2 v[221:222], v[168:169], off offset:64 
v_cvt_f32_i32 v172, v172
v_mul_f32_e32 v194, v192, v188
v_mul_f32_e32 v172, v194, v172
v_lshrrev_b32_e32 v194, 16, v172
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v172, 0x7fff, v172
v_add_u32_e32 v172, v194, v172
v_cvt_f32_i32 v173, v173
v_mul_f32_e32 v194, v192, v189
v_mul_f32_e32 v173, v194, v173
v_lshrrev_b32_e32 v194, 16, v173
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v173, 0x7fff, v173
v_add_u32_e32 v173, v194, v173
v_cvt_f32_i32 v174, v174
v_mul_f32_e32 v194, v192, v190
v_mul_f32_e32 v174, v194, v174
v_lshrrev_b32_e32 v194, 16, v174
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v174, 0x7fff, v174
v_add_u32_e32 v174, v194, v174
v_cvt_f32_i32 v175, v175
v_mul_f32_e32 v194, v192, v191
v_mul_f32_e32 v175, v194, v175
v_lshrrev_b32_e32 v194, 16, v175
v_and_b32_e32 v194, 1, v194
v_add_u32_e32 v175, 0x7fff, v175
v_add_u32_e32 v175, v194, v175
v_lshrrev_b32_e32 v172, 16, v172
v_and_b32_e32 v173, 0xffff0000, v173
v_or_b32_e32 v172, v172, v173
v_lshrrev_b32_e32 v174, 16, v174
v_and_b32_e32 v175, 0xffff0000, v175
v_or_b32_e32 v173, v174, v175
global_store_dwordx2 v[221:222], v[172:173], off offset:96 
.L_store_skip_10:
s_or_b64 exec, exec, s[28:29]
s_endpgm
.L_func_end:
.size geo176x512w8_m_w2, .L_func_end-geo176x512w8_m_w2
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel geo176x512w8_m_w2
.amdhsa_group_segment_fixed_size 22528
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
.amdhsa_next_free_vgpr 228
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
  .group_segment_fixed_size: 22528
  .kernarg_segment_align: 8
  .kernarg_segment_size: 56
  .language: OpenCL C
  .language_version:
  - 2
  - 0
  .max_flat_workgroup_size: 512
  .name: geo176x512w8_m_w2
  .private_segment_fixed_size: 0
  .sgpr_count: 36
  .sgpr_spill_count: 0
  .symbol: geo176x512w8_m_w2.kd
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
  .vgpr_count: 228
  .vgpr_spill_count: 0
  .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx936:sramecc+
amdhsa.version:
- 1
- 2
...
.end_amdgpu_metadata
