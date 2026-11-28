	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:xnack-"

	.text
	.globl	_gemm_kn                        ; -- Begin function _gemm_kn
	.p2align	8
	.type	_gemm_kn,@function
_gemm_kn:                               ; @_gemm_kn
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0:                                ; %.peel.begin
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; 
	.cfi_undefined 16
	.file	1 "triton_kn.py" "transposed_w.py"
	.loc	1 76 24 prologue_end            ; transposed_w.py:76:24
	s_mul_hi_i32 s0, s6, 0x92492493
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_load_dword s24, s[4:5], 0x28
	s_add_i32 s0, s0, s6
	s_lshr_b32 s1, s0, 31
	s_ashr_i32 s25, s0, 5
	s_add_i32 s25, s25, s1
	.loc	1 87 38                         ; transposed_w.py:87:38
	v_lshlrev_b32_e32 v17, 4, v0
	.loc	1 77 23                         ; transposed_w.py:77:23
	s_mul_i32 s0, s25, 0xffffffc8
	.loc	1 86 20                         ; transposed_w.py:86:20
	s_lshl_b32 s27, s25, 5
	.loc	1 86 38 is_stmt 0               ; transposed_w.py:86:38
	v_lshrrev_b32_e32 v31, 3, v0
	.loc	1 87 38 is_stmt 1               ; transposed_w.py:87:38
	v_and_b32_e32 v19, 0x70, v17
	.loc	1 89 13                         ; transposed_w.py:89:13
	s_mul_i32 s28, s25, 0x28000
	.loc	1 77 23                         ; transposed_w.py:77:23
	s_add_i32 s0, s0, s6
	.loc	1 86 25                         ; transposed_w.py:86:25
	v_or_b32_e32 v1, s27, v31
	.loc	1 89 33                         ; transposed_w.py:89:33
	v_or_b32_e32 v2, s28, v19
	s_movk_i32 s7, 0x1400
	.loc	1 90 19                         ; transposed_w.py:90:19
	v_or_b32_e32 v30, 0x60, v31
	.loc	1 90 34 is_stmt 0               ; transposed_w.py:90:34
	v_mul_u32_u24_e32 v5, 0x1c00, v31
	.loc	1 87 20 is_stmt 1               ; transposed_w.py:87:20
	s_lshl_b32 s26, s0, 7
	.loc	1 89 33                         ; transposed_w.py:89:33
	v_mad_u32_u24 v27, v31, s7, v2
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_waitcnt lgkmcnt(0)
	s_and_b32 s9, s9, 0xffff
	s_mov_b32 s19, 0x27000
	s_mov_b32 s18, -8
	.loc	1 93 57 is_stmt 0               ; transposed_w.py:93:57
	v_cmp_gt_i32_e32 vcc, s24, v1
	.loc	1 90 34 is_stmt 1               ; transposed_w.py:90:34
	v_mul_u32_u24_e32 v6, 0x1c00, v30
	v_or_b32_e32 v5, v5, v19
	.loc	1 94 20                         ; transposed_w.py:94:20
	s_and_b32 s11, s11, 0xffff
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_mov_b32 s16, s8
	s_mov_b32 s17, s9
	v_cndmask_b32_e32 v1, -8, v27, vcc
	.loc	1 90 34                         ; transposed_w.py:90:34
	v_or_b32_e32 v6, v6, v19
	v_add_u32_e32 v28, s26, v5
	.loc	1 94 20                         ; transposed_w.py:94:20
	s_mov_b32 s0, s10
	s_mov_b32 s1, s11
	s_mov_b32 s2, s18
	s_mov_b32 s3, s19
	.loc	1 93 20                         ; transposed_w.py:93:20
	buffer_load_dwordx4 v[1:4], v1, s[16:19], 0 offen
	.loc	1 90 34                         ; transposed_w.py:90:34
	v_add_u32_e32 v29, 0x38000, v28
	v_add_u32_e32 v32, 0x70000, v28
	v_add_u32_e32 v33, s26, v6
	.loc	1 94 20                         ; transposed_w.py:94:20
	buffer_load_dwordx4 v[5:8], v28, s[0:3], 0 offen
	buffer_load_dwordx4 v[9:12], v29, s[0:3], 0 offen
	buffer_load_dwordx4 v[13:16], v32, s[0:3], 0 offen
	buffer_load_dwordx4 v[23:26], v33, s[0:3], 0 offen
	.loc	1 86 38                         ; transposed_w.py:86:38
	v_and_b32_e32 v18, 0xf0, v0
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_and_b32_e32 v20, 0x78, v0
	.loc	1 94 20                         ; transposed_w.py:94:20
	v_bfe_i32 v21, v0, 3, 1
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_xor_b32_e32 v22, v17, v20
	.loc	1 94 20                         ; transposed_w.py:94:20
	v_lshl_or_b32 v17, v0, 11, v17
	v_lshlrev_b32_e32 v34, 2, v18
	v_and_b32_e32 v17, 0x3070, v17
	v_and_or_b32 v34, v21, 48, v34
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v20, 0, v22
	v_xor_b32_e32 v22, 8, v22
	.loc	1 94 20                         ; transposed_w.py:94:20
	v_xor_b32_e32 v17, v34, v17
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v21, 0, v22
	.loc	1 94 20                         ; transposed_w.py:94:20
	v_add_u32_e32 v22, 0, v17
	.loc	1 93 25                         ; transposed_w.py:93:25
	v_or_b32_e32 v17, 0x80, v27
	.loc	1 93 20 is_stmt 0               ; transposed_w.py:93:20
	v_cndmask_b32_e32 v17, -8, v17, vcc
	.loc	1 94 25 is_stmt 1               ; transposed_w.py:94:25
	v_add_u32_e32 v27, 0xe0000, v28
	v_add_u32_e32 v28, 0xe0000, v33
	.loc	1 93 20                         ; transposed_w.py:93:20
	buffer_load_dwordx4 v[33:36], v17, s[16:19], 0 offen
	.loc	1 94 25                         ; transposed_w.py:94:25
	v_add_u32_e32 v17, 0xe0000, v29
	v_add_u32_e32 v29, 0xe0000, v32
	s_mov_b32 s20, 0
	.loc	1 95 27                         ; transposed_w.py:95:27
	s_mov_b32 s21, s20
	s_mov_b32 s22, s20
	s_mov_b32 s23, s20
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_waitcnt vmcnt(5)
	ds_write_b64 v20, v[1:2] offset:16384
	ds_write_b64 v21, v[3:4] offset:16384
	.loc	1 94 20                         ; transposed_w.py:94:20
	s_waitcnt vmcnt(4)
	ds_write_b128 v22, v[5:8]
	s_waitcnt vmcnt(3)
	ds_write_b128 v22, v[9:12] offset:1024
	s_waitcnt vmcnt(2)
	ds_write_b128 v22, v[13:16] offset:2048
	s_waitcnt vmcnt(1)
	ds_write_b128 v22, v[23:26] offset:3072
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	.loc	1 94 20                         ; transposed_w.py:94:20
	buffer_load_dwordx4 v[37:40], v27, s[0:3], 0 offen
	buffer_load_dwordx4 v[41:44], v17, s[0:3], 0 offen
	buffer_load_dwordx4 v[45:48], v29, s[0:3], 0 offen
	buffer_load_dwordx4 v[49:52], v28, s[0:3], 0 offen
	.loc	1 86 38                         ; transposed_w.py:86:38
	v_and_b32_e32 v17, 15, v0
	.loc	1 87 38                         ; transposed_w.py:87:38
	v_and_b32_e32 v28, 48, v0
	v_lshrrev_b32_e32 v29, 1, v0
	.loc	1 86 38                         ; transposed_w.py:86:38
	v_lshrrev_b32_e32 v1, 6, v0
	v_bfe_u32 v2, v0, 1, 5
	v_lshrrev_b32_e32 v5, 1, v28
	v_mul_u32_u24_e32 v6, 0x88, v17
	v_xor_b32_e32 v7, v29, v0
	v_xor_b32_e32 v8, v2, v1
	v_xor_b32_e32 v5, v6, v5
	v_lshlrev_b32_e32 v6, 4, v7
	v_lshlrev_b32_e32 v9, 12, v1
	v_lshl_add_u32 v7, v8, 5, 0
	v_xor_b32_e32 v11, 32, v5
	v_and_b32_e32 v6, 16, v6
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v24, 0, v5
	s_load_dwordx2 s[0:1], s[4:5], 0x20
	.loc	1 92 22                         ; transposed_w.py:92:22
	s_lshl_b32 s4, s6, 7
	v_add3_u32 v23, v7, v6, v9
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v25, 0, v11
	ds_read2st64_b64 v[53:56], v24 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[57:60], v23
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[61:64], v25 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[65:68], v23 offset:1024
	s_movk_i32 s3, 0x1c00
	v_mov_b64_e32 v[1:2], s[20:21]
	.loc	1 92 22                         ; transposed_w.py:92:22
	v_mov_b32_e32 v10, s4
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mov_b64_e32 v[3:4], s[22:23]
	.loc	1 92 22                         ; transposed_w.py:92:22
	v_mad_u32_u24 v8, v30, s3, v10
	v_mad_u32_u24 v10, v31, s3, v10
	v_xor_b32_e32 v12, 64, v5
	v_xor_b32_e32 v13, 0x60, v5
	s_mul_i32 s3, s25, 0x1c00
	v_mov_b32_e32 v5, s28
	v_subrev_u32_e32 v6, s3, v8
	v_mad_u32_u24 v5, v31, s7, v5
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v26, 0, v12
	v_add_u32_e32 v27, 0, v13
	.loc	1 92 22                         ; transposed_w.py:92:22
	v_subrev_u32_e32 v30, s3, v10
	v_add_u32_e32 v31, 0x1c0000, v6
	v_or_b32_e32 v32, 0x100, v5
	.loc	1 95 27                         ; transposed_w.py:95:27
	s_waitcnt lgkmcnt(0)
	v_mmac_i32_16x16x32_i8 v[13:16], v[53:54], v[57:58], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[53:54], v[59:60], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[55:56], v[57:58], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[55:56], v[59:60], v[1:4]   
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[53:56], v26 offset0:32 offset1:36
	ds_read2st64_b64 v[57:60], v27 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mmac_i32_16x16x32_i8 v[13:16], v[61:62], v[65:66], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[61:62], v[67:68], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[63:64], v[65:66], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[63:64], v[67:68], v[1:4]   
	ds_read_m32x32_b8 v[61:64], v23 offset:2048
	ds_read_m32x32_b8 v[65:68], v23 offset:3072
	s_mov_b32 s2, 38
	s_mov_b32 s6, s18
	s_mov_b32 s4, s10
	s_waitcnt lgkmcnt(1)
	v_mmac_i32_16x16x32_i8 v[13:16], v[53:54], v[61:62], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[53:54], v[63:64], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[55:56], v[61:62], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[55:56], v[63:64], v[1:4]   
	s_mov_b32 s5, s11
	s_waitcnt lgkmcnt(0)
	v_mmac_i32_16x16x32_i8 v[13:16], v[57:58], v[65:66], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[57:58], v[67:68], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[59:60], v[65:66], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[59:60], v[67:68], v[1:4]   
	s_mov_b32 s7, s19
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt vmcnt(4)
	ds_write_b64 v20, v[33:34] offset:16384
	ds_write_b64 v21, v[35:36] offset:16384
	.loc	1 94 20                         ; transposed_w.py:94:20
	s_waitcnt vmcnt(3)
	ds_write_b128 v22, v[37:40]
	s_waitcnt vmcnt(2)
	ds_write_b128 v22, v[41:44] offset:1024
	s_waitcnt vmcnt(1)
	ds_write_b128 v22, v[45:48] offset:2048
	s_waitcnt vmcnt(0)
	ds_write_b128 v22, v[49:52] offset:3072
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 93 20                         ; transposed_w.py:93:20
	v_add_u32_e32 v33, v19, v32
	.loc	1 94 25                         ; transposed_w.py:94:25
	v_add_u32_e32 v34, v19, v30
	.loc	1 94 20 is_stmt 0               ; transposed_w.py:94:20
	v_add_u32_e32 v49, v19, v31
	.loc	1 93 20 is_stmt 1               ; transposed_w.py:93:20
	v_cndmask_b32_e32 v33, -8, v33, vcc
	.loc	1 94 25                         ; transposed_w.py:94:25
	v_add_u32_e32 v37, 0x1c0000, v34
	v_add_u32_e32 v41, 0x1f8000, v34
	v_add_u32_e32 v45, 0x230000, v34
	.loc	1 93 20                         ; transposed_w.py:93:20
	buffer_load_dwordx4 v[33:36], v33, s[16:19], 0 offen
	buffer_load_dwordx4 v[37:40], v37, s[4:7], 0 offen
	buffer_load_dwordx4 v[41:44], v41, s[4:7], 0 offen
	buffer_load_dwordx4 v[45:48], v45, s[4:7], 0 offen
	buffer_load_dwordx4 v[49:52], v49, s[4:7], 0 offen
	s_waitcnt lgkmcnt(0)
	s_barrier
	.loc	1 94 20                         ; transposed_w.py:94:20
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[53:56], v24 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[57:60], v23
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[61:64], v25 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[65:68], v23 offset:1024
	.loc	1 92 22                         ; transposed_w.py:92:22
	s_add_i32 s2, s2, -1
	v_add_u32_e32 v32, 0x80, v32
	.loc	1 95 27                         ; transposed_w.py:95:27
	s_waitcnt lgkmcnt(2)
	v_mmac_i32_16x16x32_i8 v[13:16], v[53:54], v[57:58], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[53:54], v[59:60], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[55:56], v[57:58], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[55:56], v[59:60], v[1:4]   
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[53:56], v26 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[57:60], v23 offset:2048
	s_waitcnt lgkmcnt(2)
	v_mmac_i32_16x16x32_i8 v[13:16], v[61:62], v[65:66], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[61:62], v[67:68], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[63:64], v[65:66], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[63:64], v[67:68], v[1:4]   
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[61:64], v27 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[65:68], v23 offset:3072
	s_waitcnt lgkmcnt(2)
	v_mmac_i32_16x16x32_i8 v[13:16], v[53:54], v[57:58], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[53:54], v[59:60], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[55:56], v[57:58], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[55:56], v[59:60], v[1:4]   
	.loc	1 92 22                         ; transposed_w.py:92:22
	v_add_u32_e32 v31, 0xe0000, v31
	v_add_u32_e32 v30, 0xe0000, v30
	s_cmp_lg_u32 s2, 0
	.loc	1 95 27                         ; transposed_w.py:95:27
	s_waitcnt lgkmcnt(0)
	v_mmac_i32_16x16x32_i8 v[13:16], v[61:62], v[65:66], v[13:16]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[61:62], v[67:68], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[63:64], v[65:66], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[63:64], v[67:68], v[1:4]   
	.loc	1 93 20                         ; transposed_w.py:93:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt vmcnt(4)
	ds_write_b64 v20, v[33:34] offset:16384
	ds_write_b64 v21, v[35:36] offset:16384
	.loc	1 94 20                         ; transposed_w.py:94:20
	s_waitcnt vmcnt(3)
	ds_write_b128 v22, v[37:40]
	s_waitcnt vmcnt(2)
	ds_write_b128 v22, v[41:44] offset:1024
	s_waitcnt vmcnt(1)
	ds_write_b128 v22, v[45:48] offset:2048
	s_waitcnt vmcnt(0)
	ds_write_b128 v22, v[49:52] offset:3072
	.loc	1 92 22                         ; transposed_w.py:92:22
	s_cbranch_scc1 .LBB0_1
; %bb.2:                                ; %.loopexit
	.loc	1 86 38                         ; transposed_w.py:86:38
	v_or_b32_e32 v20, s27, v17
	.loc	1 86 25 is_stmt 0               ; transposed_w.py:86:25
	v_or_b32_e32 v21, 16, v20
	.loc	1 97 17 is_stmt 1               ; transposed_w.py:97:17
	v_lshlrev_b32_e32 v22, 2, v20
	.loc	1 97 40 is_stmt 0               ; transposed_w.py:97:40
	v_cmp_gt_i32_e32 vcc, s24, v20
	.loc	1 97 17                         ; transposed_w.py:97:17
	s_and_b32 s5, s13, 0xffff
	s_mov_b32 s7, 0x27000
	s_mov_b32 s6, -8
	s_mov_b32 s4, s12
	v_cndmask_b32_e32 v20, -8, v22, vcc
	v_lshlrev_b32_e32 v22, 2, v21
	.loc	1 97 40                         ; transposed_w.py:97:40
	v_cmp_gt_i32_e32 vcc, s24, v21
	.loc	1 93 20 is_stmt 1               ; transposed_w.py:93:20
	s_waitcnt lgkmcnt(0)
	s_barrier
	.loc	1 97 17                         ; transposed_w.py:97:17
	v_cndmask_b32_e32 v21, -8, v22, vcc
	buffer_load_dword v22, v20, s[4:7], 0 offen
	buffer_load_dword v52, v21, s[4:7], 0 offen
	.loc	1 87 38                         ; transposed_w.py:87:38
	v_and_b32_e32 v62, 0x60, v29
	v_lshrrev_b32_e32 v19, 4, v28
	.loc	1 98 22                         ; transposed_w.py:98:22
	v_or3_b32 v19, v62, v19, s26
	.loc	1 98 17 is_stmt 0               ; transposed_w.py:98:17
	s_and_b32 s5, s15, 0xffff
	s_mov_b32 s4, s14
	v_lshlrev_b32_e32 v19, 2, v19
	buffer_load_dword v54, v19, s[4:7], 0 offen
	buffer_load_dword v55, v19, s[4:7], 0 offen offset:16
	buffer_load_dword v56, v19, s[4:7], 0 offen offset:32
	buffer_load_dword v57, v19, s[4:7], 0 offen offset:48
	buffer_load_dword v58, v19, s[4:7], 0 offen offset:64
	buffer_load_dword v59, v19, s[4:7], 0 offen offset:80
	buffer_load_dword v60, v19, s[4:7], 0 offen offset:96
	buffer_load_dword v61, v19, s[4:7], 0 offen offset:112
	.loc	1 86 38 is_stmt 1               ; transposed_w.py:86:38
	v_lshrrev_b32_e32 v63, 4, v18
	.loc	1 93 20                         ; transposed_w.py:93:20
	ds_read2st64_b64 v[18:21], v24 offset0:32 offset1:36
	ds_read2st64_b64 v[28:31], v25 offset0:32 offset1:36
	ds_read2st64_b64 v[32:35], v26 offset0:32 offset1:36
	ds_read2st64_b64 v[24:27], v27 offset0:32 offset1:36
	.loc	1 95 27                         ; transposed_w.py:95:27
	ds_read_m32x32_b8 v[36:39], v23
	ds_read_m32x32_b8 v[40:43], v23 offset:1024
	ds_read_m32x32_b8 v[44:47], v23 offset:2048
	ds_read_m32x32_b8 v[48:51], v23 offset:3072
	s_movk_i32 s3, 0x7fff
	s_waitcnt lgkmcnt(3)
	v_mmac_i32_16x16x32_i8 v[13:16], v[18:19], v[36:37], v[13:16]   
	s_waitcnt lgkmcnt(2)
	v_mmac_i32_16x16x32_i8 v[13:16], v[28:29], v[40:41], v[13:16]   
	s_waitcnt lgkmcnt(1)
	v_mmac_i32_16x16x32_i8 v[13:16], v[32:33], v[44:45], v[13:16]   
	s_waitcnt lgkmcnt(0)
	v_mmac_i32_16x16x32_i8 v[13:16], v[24:25], v[48:49], v[13:16]   
	.loc	1 100 18                        ; transposed_w.py:100:18
	s_nop 2
	v_cvt_f32_i32_e32 v14, v14
	v_cvt_f32_i32_e32 v13, v13
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mmac_i32_16x16x32_i8 v[9:12], v[18:19], v[38:39], v[9:12]   
	.loc	1 100 18                        ; transposed_w.py:100:18
	v_cvt_f32_i32_e32 v16, v16
	v_cvt_f32_i32_e32 v15, v15
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mmac_i32_16x16x32_i8 v[9:12], v[28:29], v[42:43], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[32:33], v[46:47], v[9:12]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[20:21], v[36:37], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[20:21], v[38:39], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[9:12], v[24:25], v[50:51], v[9:12]   
	.loc	1 100 18                        ; transposed_w.py:100:18
	s_nop 2
	v_cvt_f32_i32_e32 v10, v10
	v_cvt_f32_i32_e32 v9, v9
	s_mov_b32 s4, 0x7060302
	v_cvt_f32_i32_e32 v12, v12
	v_cvt_f32_i32_e32 v11, v11
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mmac_i32_16x16x32_i8 v[5:8], v[30:31], v[40:41], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[34:35], v[44:45], v[5:8]   
	v_mmac_i32_16x16x32_i8 v[5:8], v[26:27], v[48:49], v[5:8]   
	.loc	1 100 18                        ; transposed_w.py:100:18
	s_nop 2
	v_cvt_f32_i32_e32 v6, v6
	v_cvt_f32_i32_e32 v5, v5
	.loc	1 95 27                         ; transposed_w.py:95:27
	v_mmac_i32_16x16x32_i8 v[1:4], v[30:31], v[42:43], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[34:35], v[46:47], v[1:4]   
	v_mmac_i32_16x16x32_i8 v[1:4], v[26:27], v[50:51], v[1:4]   
	.loc	1 100 18                        ; transposed_w.py:100:18
	v_cvt_f32_i32_e32 v8, v8
	v_cvt_f32_i32_e32 v7, v7
	s_nop 0
	v_cvt_f32_i32_e32 v2, v2
	v_cvt_f32_i32_e32 v1, v1
	v_cvt_f32_i32_e32 v4, v4
	v_cvt_f32_i32_e32 v3, v3
	s_movk_i32 s5, 0x600
	.loc	1 101 52                        ; transposed_w.py:101:52
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_movk_i32 s2, 0x60
	.loc	1 101 17 is_stmt 0              ; transposed_w.py:101:17
	s_mul_i32 s25, s25, 0x38000
	.loc	1 86 25 is_stmt 1               ; transposed_w.py:86:25
	v_or_b32_e32 v64, s27, v63
	.loc	1 101 37                        ; transposed_w.py:101:37
	s_add_i32 s26, s26, s25
	.loc	1 86 25                         ; transposed_w.py:86:25
	v_or_b32_e32 v65, 16, v64
	.loc	1 101 52                        ; transposed_w.py:101:52
	s_and_b32 s1, s1, 0xffff
	.loc	1 99 27                         ; transposed_w.py:99:27
	s_waitcnt vmcnt(9)
	v_mov_b32_e32 v23, v22
	s_waitcnt vmcnt(8)
	v_mov_b32_e32 v53, v52
	s_waitcnt vmcnt(6)
	v_pk_mul_f32 v[18:19], v[22:23], v[54:55]
	.loc	1 100 32                        ; transposed_w.py:100:32
	v_pk_mul_f32 v[13:14], v[18:19], v[13:14]
	.loc	1 100 43 is_stmt 0              ; transposed_w.py:100:43
	v_bfe_u32 v18, v13, 16, 1
	v_add3_u32 v18, v13, v18, s3
	v_mov_b32_e32 v19, 0x7fff0000
	v_cmp_o_f32_e32 vcc, v13, v13
	v_cndmask_b32_e32 v13, v19, v18, vcc
	v_bfe_u32 v18, v14, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	s_waitcnt vmcnt(4)
	v_pk_mul_f32 v[20:21], v[22:23], v[56:57]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_add3_u32 v18, v14, v18, s3
	v_cmp_o_f32_e32 vcc, v14, v14
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[15:16], v[20:21], v[15:16]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v14, v19, v18, vcc
	v_perm_b32 v13, v14, v13, s4
	v_bfe_u32 v14, v15, 16, 1
	v_add3_u32 v14, v15, v14, s3
	v_cmp_o_f32_e32 vcc, v15, v15
	v_bfe_u32 v15, v16, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	s_waitcnt vmcnt(2)
	v_pk_mul_f32 v[24:25], v[22:23], v[58:59]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v14, v19, v14, vcc
	v_add3_u32 v15, v16, v15, s3
	v_cmp_o_f32_e32 vcc, v16, v16
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[9:10], v[24:25], v[9:10]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v15, v19, v15, vcc
	v_perm_b32 v15, v15, v14, s4
	v_bfe_u32 v14, v9, 16, 1
	v_add3_u32 v14, v9, v14, s3
	v_cmp_o_f32_e32 vcc, v9, v9
	v_cndmask_b32_e32 v9, v19, v14, vcc
	v_bfe_u32 v14, v10, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	s_waitcnt vmcnt(0)
	v_pk_mul_f32 v[22:23], v[22:23], v[60:61]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_add3_u32 v14, v10, v14, s3
	v_cmp_o_f32_e32 vcc, v10, v10
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[11:12], v[22:23], v[11:12]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v10, v19, v14, vcc
	v_perm_b32 v9, v10, v9, s4
	v_bfe_u32 v10, v11, 16, 1
	v_add3_u32 v10, v11, v10, s3
	v_cmp_o_f32_e32 vcc, v11, v11
	v_bfe_u32 v11, v12, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	v_pk_mul_f32 v[26:27], v[52:53], v[54:55]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v10, v19, v10, vcc
	v_add3_u32 v11, v12, v11, s3
	v_cmp_o_f32_e32 vcc, v12, v12
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[5:6], v[26:27], v[5:6]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v11, v19, v11, vcc
	v_perm_b32 v11, v11, v10, s4
	v_bfe_u32 v10, v5, 16, 1
	v_add3_u32 v10, v5, v10, s3
	v_cmp_o_f32_e32 vcc, v5, v5
	v_cndmask_b32_e32 v5, v19, v10, vcc
	v_bfe_u32 v10, v6, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	v_pk_mul_f32 v[28:29], v[52:53], v[56:57]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_add3_u32 v10, v6, v10, s3
	v_cmp_o_f32_e32 vcc, v6, v6
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[7:8], v[28:29], v[7:8]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v6, v19, v10, vcc
	v_perm_b32 v14, v6, v5, s4
	v_bfe_u32 v5, v7, 16, 1
	v_add3_u32 v5, v7, v5, s3
	v_cmp_o_f32_e32 vcc, v7, v7
	v_bfe_u32 v6, v8, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	v_pk_mul_f32 v[30:31], v[52:53], v[58:59]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v5, v19, v5, vcc
	v_add3_u32 v6, v8, v6, s3
	v_cmp_o_f32_e32 vcc, v8, v8
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[1:2], v[30:31], v[1:2]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v6, v19, v6, vcc
	v_perm_b32 v16, v6, v5, s4
	v_bfe_u32 v5, v1, 16, 1
	v_add3_u32 v5, v1, v5, s3
	v_cmp_o_f32_e32 vcc, v1, v1
	v_cndmask_b32_e32 v1, v19, v5, vcc
	v_bfe_u32 v5, v2, 16, 1
	.loc	1 99 27 is_stmt 1               ; transposed_w.py:99:27
	v_pk_mul_f32 v[32:33], v[52:53], v[60:61]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_add3_u32 v5, v2, v5, s3
	v_cmp_o_f32_e32 vcc, v2, v2
	.loc	1 100 32 is_stmt 0              ; transposed_w.py:100:32
	v_pk_mul_f32 v[3:4], v[32:33], v[3:4]
	.loc	1 100 43                        ; transposed_w.py:100:43
	v_cndmask_b32_e32 v2, v19, v5, vcc
	v_perm_b32 v10, v2, v1, s4
	v_bfe_u32 v1, v3, 16, 1
	v_add3_u32 v1, v3, v1, s3
	v_cmp_o_f32_e32 vcc, v3, v3
	v_bfe_u32 v2, v4, 16, 1
	v_cndmask_b32_e32 v1, v19, v1, vcc
	v_add3_u32 v2, v4, v2, s3
	v_cmp_o_f32_e32 vcc, v4, v4
	v_cndmask_b32_e32 v2, v19, v2, vcc
	v_perm_b32 v12, v2, v1, s4
	.loc	1 101 37 is_stmt 1              ; transposed_w.py:101:37
	v_mul_u32_u24_e32 v1, 0x1c00, v63
	.loc	1 101 52 is_stmt 0              ; transposed_w.py:101:52
	v_lshlrev_b32_e32 v2, 2, v0
	.loc	1 101 37                        ; transposed_w.py:101:37
	v_lshl_or_b32 v17, v17, 3, v1
	.loc	1 101 52                        ; transposed_w.py:101:52
	v_lshlrev_b32_e32 v1, 6, v0
	v_and_b32_e32 v2, 0xe0, v2
	v_and_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 1, v0
	v_lshlrev_b32_e32 v5, 10, v4
	v_bfe_i32 v6, v0, 2, 1
	v_and_or_b32 v2, v1, s5, v2
	v_and_b32_e32 v6, 0x108, v6
	v_lshl_or_b32 v5, v3, 4, v5
	v_xor_b32_e32 v2, v2, v62
	v_or3_b32 v2, v5, v6, v2
	v_add_u32_e32 v5, 0, v2
	v_xad_u32 v2, v2, 8, 0
	ds_write2st64_b64 v5, v[13:14], v[15:16] offset1:8
	ds_write2st64_b64 v2, v[9:10], v[11:12] offset1:8
	v_lshlrev_b32_e32 v2, 3, v0
	v_and_b32_e32 v5, 16, v0
	v_bfe_i32 v6, v0, 6, 1
	v_bfe_i32 v0, v0, 7, 1
	s_movk_i32 s3, 0x108
	v_lshlrev_b32_e32 v4, 2, v4
	v_and_b32_e32 v0, 0x220, v0
	v_and_or_b32 v2, v2, s2, v4
	v_and_or_b32 v0, v6, s3, v0
	v_and_b32_e32 v1, 0x800, v1
	v_lshl_or_b32 v3, v3, 12, v5
	v_xor_b32_e32 v0, v0, v2
	v_or3_b32 v4, v3, v1, v0
	v_add_u32_e32 v0, 0, v4
	v_xad_u32 v4, v4, 64, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read2_b64 v[0:3], v0 offset1:16
	ds_read2_b64 v[4:7], v4 offset0:128 offset1:144
	s_mov_b32 s5, 0x5040100
	.loc	1 101 78                        ; transposed_w.py:101:78
	v_cmp_gt_i32_e32 vcc, s24, v64
	.loc	1 101 52                        ; transposed_w.py:101:52
	s_mov_b32 s2, s6
	s_mov_b32 s3, s7
	s_waitcnt lgkmcnt(0)
	v_perm_b32 v8, v4, v0, s5
	v_perm_b32 v10, v4, v0, s4
	v_add_lshl_u32 v0, v17, s26, 1
	v_perm_b32 v9, v6, v2, s5
	v_perm_b32 v11, v6, v2, s4
	v_cndmask_b32_e32 v2, -8, v0, vcc
	v_add_u32_e32 v0, 0x38000, v0
	.loc	1 101 78                        ; transposed_w.py:101:78
	v_cmp_gt_i32_e32 vcc, s24, v65
	.loc	1 101 52                        ; transposed_w.py:101:52
	buffer_store_dwordx4 v[8:11], v2, s[0:3], 0 offen
	v_cndmask_b32_e32 v0, -8, v0, vcc
	s_nop 0
	v_perm_b32 v8, v5, v1, s5
	v_perm_b32 v9, v7, v3, s5
	v_perm_b32 v10, v5, v1, s4
	v_perm_b32 v11, v7, v3, s4
	buffer_store_dwordx4 v[8:11], v0, s[0:3], 0 offen
	.loc	1 101 4                         ; transposed_w.py:101:4
	s_endpgm
.Ltmp0:
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _gemm_kn
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 64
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
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 69
		.amdhsa_next_free_sgpr 29
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_reserve_xnack_mask 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0



		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	_gemm_kn, .Lfunc_end0-_gemm_kn
	.cfi_endproc
                                        ; -- End function
	.set _gemm_kn.num_vgpr, 69
	.set _gemm_kn.num_agpr, 0
	.set _gemm_kn.numbered_sgpr, 29
	.set _gemm_kn.num_named_barrier, 0
	.set _gemm_kn.private_seg_size, 0
	.set _gemm_kn.uses_vcc, 1
	.set _gemm_kn.uses_flat_scratch, 0
	.set _gemm_kn.has_dyn_sized_stack, 0
	.set _gemm_kn.has_recursion, 0
	.set _gemm_kn.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 2940
; TotalNumSgprs: 31
; NumVgprs: 69
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 3
; VGPRBlocks: 17
; NumSGPRsForWavesPerEU: 31
; NumVGPRsForWavesPerEU: 69
; Occupancy: 10
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.section	.AMDGPU.csdata,"",@progbits
	.section	.debug_abbrev,"",@progbits
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	0                               ; DW_CHILDREN_no
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x1f DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
.Ldebug_info_end0:
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0
.Linfo_string1:
	.asciz	"transposed_w.py"               ; string offset=7
.Linfo_string2:
	.asciz	"triton_kn.py" ; string offset=23
	.ident	"clang version 17.0.0 (http://10.16.1.181/dcutoolkit/driverruntime/llvm-project.git b8c5e6d901d63a10d73acf48579414a1ea463c62)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym global_smem
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _gemm_kn
    .private_segment_fixed_size: 0
    .sgpr_count:     31
    .sgpr_spill_count: 0
    .symbol:         _gemm_kn.kd
    .unfolded_args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     69
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:xnack-'
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line,"",@progbits
.Lline_table_start0:
