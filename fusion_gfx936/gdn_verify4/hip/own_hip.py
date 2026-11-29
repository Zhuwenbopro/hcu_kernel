"""Experimental gfx936 GDN VERIFY4 HIP operator. Inference only."""
from pathlib import Path
import ctypes as ct
import os
import torch

class Arguments(ct.Structure):
    _fields_ = [(n,ct.c_void_p) for n in (
        "q","k","v","a","b","a_log","dt_bias","live","windows","slots",
        "scratch_slots","cu","inv_q","inv_k","beta","out"
    )] + [(n,ct.c_int) for n in (
        "q_stride","k_stride","v_stride","a_stride","b_stride","bias_is_fp32",
        "total_tokens","live_capacity","scratch_capacity"
    )] + [("scale",ct.c_float)]

_lib = ct.CDLL(str(Path(__file__).with_name("own_gdn.so")))
_launch = _lib.launch_verify4
_launch.argtypes = [ct.POINTER(Arguments),ct.c_int,ct.c_void_p,ct.c_int]
_launch.restype=ct.c_int
VALUE_ROWS=int(os.getenv("OWN_HIP_ROWS", "2"))

def update(*,q,k,v,a,b,A_log,dt_bias,initial_state_source,initial_state_indices,
           intermediate_states_buffer,intermediate_state_indices,cu_seqlens,
           inv_q=None,inv_k=None,beta=None,scale=None,**opt):
    """Linear VERIFY with up to four positions per request and contiguous FP32 state pools."""
    if (not opt.get("disable_state_update",False) or not opt.get("use_qk_l2norm_in_kernel",True)
        or opt.get("is_kda",False) or opt.get("retrieve_parent_token") is not None
        or opt.get("lower_bound") is not None or opt.get("cache_replayssm_inputs", False)
        or opt.get("cache_steps",4)!=4 or opt.get("softplus_beta",1.)!=1.
        or opt.get("softplus_threshold",20.)!=20. or opt.get("beta_scale",1.)!=1.):
        raise ValueError("HIP experiment requires normalized linear VERIFY4 with snapshots")
    rows=q.shape[1]
    n=cu_seqlens.numel()-1
    if tuple(q.shape)!=(1,rows,8,128) or k.shape!=q.shape or tuple(v.shape)!=(1,rows,24,128):
        raise ValueError("expected TP2 H8/HV24, 128 channels")
    if not (q.dtype==k.dtype==v.dtype==a.dtype==b.dtype==torch.bfloat16):
        raise ValueError("the HIP specialization uses BF16 projection and gates")
    if not (A_log.dtype==initial_state_source.dtype==intermediate_states_buffer.dtype==torch.float32
            and initial_state_indices.dtype==intermediate_state_indices.dtype==cu_seqlens.dtype==torch.int32
            and dt_bias.dtype in (torch.float32,torch.bfloat16)):
        raise ValueError("unexpected parameters, indices or state dtype")
    if any(x.stride(-2)!=128 or x.stride(-1)!=1 for x in (q,k,v)):
        raise ValueError("HIP expects packed channels within each head")
    if any(not x.is_contiguous() for x in (A_log,dt_bias,initial_state_source,intermediate_states_buffer,
                                            initial_state_indices,intermediate_state_indices,cu_seqlens)):
        raise ValueError("expected contiguous state and metadata")
    if A_log.numel()!=24 or dt_bias.numel()!=24 or initial_state_source.data_ptr()%16 or intermediate_states_buffer.data_ptr()%16:
        raise ValueError("expected 24 bias entries and 16-byte aligned state/scratch")
    all_inputs=(k,v,a,b,A_log,dt_bias,initial_state_source,initial_state_indices,
                intermediate_state_indices,intermediate_states_buffer,cu_seqlens,inv_q,inv_k,beta)
    if not q.is_cuda or any(x is not None and x.device != q.device for x in all_inputs):
        raise ValueError("all tensors must be on the same HCU")
    if a.shape[-1]!=24 or a.numel()!=rows*24 or b.shape!=a.shape or a.stride(-1)!=1 or b.stride(-1)!=1:
        raise ValueError("invalid a/b shape or stride")
    if (inv_q is None)!=(inv_k is None):
        raise ValueError("pass both inverse norms together")
    for x,width in ((inv_q,8),(inv_k,8),(beta,24)):
        if x is not None and (x.dtype!=torch.float32 or x.numel()!=rows*width or not x.is_contiguous()):
            raise ValueError("invalid precalculated metadata")
    if initial_state_indices.numel()!=n or intermediate_state_indices.numel()!=n or cu_seqlens.numel()!=n+1:
        raise ValueError("expected one row index per request")
    if (tuple(initial_state_source.shape[1:])!=(24,128,128)
        or tuple(intermediate_states_buffer.shape[1:])!=(4,24,128,128)):
        raise ValueError("invalid persistent or scratch state layout")
    out=torch.empty((1,rows,24,128),device=v.device,dtype=v.dtype)
    def ptr(x):
        return None if x is None else x.data_ptr()
    args=Arguments(*map(ptr,(q,k,v,a,b,A_log,dt_bias,initial_state_source,intermediate_states_buffer,
                              initial_state_indices,intermediate_state_indices,cu_seqlens,inv_q,inv_k,beta,out)),
                   q.stride(1),k.stride(1),v.stride(1),a.stride(-2),b.stride(-2),
                   int(dt_bias.dtype==torch.float32),rows,initial_state_source.shape[0],intermediate_states_buffer.shape[0],128**-0.5 if scale is None else scale)
    if n==0:
        return out
    with torch.cuda.device(q.device):
        rc=_launch(ct.byref(args),n,torch.cuda.current_stream(q.device).cuda_stream,VALUE_ROWS)
    if rc:
        raise RuntimeError(f"own HIP launch error {rc}")
    return out
