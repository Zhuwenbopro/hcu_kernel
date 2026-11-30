"""Native FP32 GDN log4 recurrence and batched all-layer commit for gfx936."""
import ctypes as ct
import fcntl
import functools
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import torch
import triton
import triton.language as tl


def pointer_fields(names):
    return [(name, ct.c_void_p) for name in names.split()]


def integer_fields(names):
    return [(name, ct.c_int) for name in names.split()]


class Verify(ct.Structure):
    _fields_ = (pointer_fields("q k v a b a_log dt_bias live keys deltas decays slots inv_q inv_k beta out")
                + integer_fields("q_stride k_stride v_stride a_stride b_stride bias_is_fp32 live_capacity slots_i64")
                + [("scale", ct.c_float)])


class Commit(ct.Structure):
    _fields_ = (pointer_fields("states keys deltas decays slots last track_ids track_steps")
                + integer_fields("batch capacity scratch_capacity slots_i64 last_i64 track_ids_i64 track_steps_i64"))


@functools.lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("csrc") / "gdn_log4.hip"
    compiler = os.environ.get("HIPCC") or shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
    flags = ["--offload-arch=gfx936", "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared", "-x", "hip"]
    key = hashlib.sha256(source.read_bytes() + repr((compiler, flags, torch.version.hip)).encode()).hexdigest()[:20]
    build = Path(os.environ.get("SGLANG_HCU_LOG4_BUILD_DIR", Path.home()/".cache/sglang/gdn_log4")) / key
    build.mkdir(parents=True, exist_ok=True)
    binary = build / "log4.so"
    with (build/"build.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not binary.is_file():
            temporary = binary.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([compiler, *flags, str(source), "-o", str(temporary)], check=True)
            temporary.replace(binary)
    lib = ct.CDLL(str(binary))
    for fn, args in ((lib.launch_log4,Verify), (lib.commit_log4_layers,Commit)):
        fn.argtypes = [ct.POINTER(args),ct.c_int,ct.c_void_p]
        fn.restype = ct.c_int
    return lib


def ptr(tensor):
    return tensor.data_ptr() if tensor is not None else None


def is_i64(tensor):
    if tensor is None:
        return 0
    if tensor.dtype not in (torch.int32,torch.int64) or not tensor.is_contiguous():
        raise ValueError("log4 slot and step maps must be contiguous int32 or int64")
    return int(tensor.dtype == torch.int64)


def launch(fn, args, count, device):
    status = fn(ct.byref(args), count, torch.cuda.current_stream(device).cuda_stream)
    if status:
        raise RuntimeError(f"GDN log4 {fn.__name__} failed: HIP {status}")


def update(front, state, slots, layer):
    q,k,v,_,b,a,iq,ik,beta = front
    live = state.temporal
    n = slots.numel()
    if n>state.log4_k.shape[0] or q.shape != (1,4*n,8,128) or v.shape != (1,4*n,24,128):
        raise ValueError("log4 needs four positions/request and TP2 (8 K heads, 24 V heads, D128)")
    if live.shape[1:]!=(24,128,128) or live.dtype!=torch.float32 or not live.is_contiguous():
        raise ValueError(f"log4 needs contiguous FP32 temporal state, got {live.shape}/{live.stride()}/{live.dtype}")
    if layer.A_log.dtype != torch.float32 or layer.dt_bias.dtype not in (torch.bfloat16,torch.float32):
        raise ValueError("log4 requires FP32 A_log and BF16/FP32 dt_bias")
    out = torch.empty_like(v)
    tensors=(q,k,v,a,b,layer.A_log,layer.dt_bias,live,state.log4_k,state.log4_delta,state.log4_decay,slots,iq,ik,beta,out)
    args=Verify(*map(ptr,tensors),q.stride(1),k.stride(1),v.stride(1),a.stride(0),b.stride(0),
                int(layer.dt_bias.dtype==torch.float32),live.shape[0],is_i64(slots),128**-0.5)
    if n:
        launch(library().launch_log4,args,n,live.device)
    return out


@triton.jit
def _commit_conv(windows, hist, slots, accepted, ids, steps,
                 s0:tl.constexpr,s1:tl.constexpr,s2:tl.constexpr,s3:tl.constexpr,
                 CAP:tl.constexpr,SCRATCH:tl.constexpr,TRACK:tl.constexpr,BLOCK:tl.constexpr):
    row, layer = tl.program_id(0), tl.program_id(2)
    c=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    live=tl.load(slots+row).to(tl.int64)
    last=tl.load(accepted+row)
    if live<0 or live>=CAP or last<0 or last>=4:
        return
    win=windows+((layer.to(tl.int64)*SCRATCH+row)*5120+c)*6
    base=hist+layer.to(tl.int64)*s0+c*s2
    for j in tl.static_range(3):
        val=tl.load(win+last+j)
        tl.store(base+live*s1+j*s3,val)
    if TRACK:
        dst=tl.load(ids+row).to(tl.int64)
        t=tl.load(steps+row)
        if dst>=0 and dst<CAP and t>=0 and t<=last:
            for j in tl.static_range(3):
                checkpoint=tl.load(win+t+j)
                tl.store(base+dst*s1+j*s3,checkpoint)


def commit(pool, slots, accepted, ids, steps):
    state=pool.mamba_cache
    live=state.temporal
    n=slots.numel()
    if not n:
        return
    track=ids is not None and steps is not None
    ids,steps=(ids[:n],steps[:n]) if track else (None,None)
    layers,capacity=live.shape[:2]
    if live.ndim!=5 or not live.is_contiguous() or n>pool.log4_k.shape[1]:
        raise ValueError("incompatible live pool or scratch capacity for GDN log4 commit")
    tensors=(live,pool.log4_k,pool.log4_delta,pool.log4_decay,slots,accepted,ids,steps)
    args=Commit(*map(ptr,tensors),n,capacity,pool.log4_k.shape[1],*map(is_i64,(slots,accepted,ids,steps)))
    launch(library().commit_log4_layers,args,layers,live.device)
    hist=state.conv[0]
    _commit_conv[(n,20,layers)](pool.log4_conv,hist,slots,accepted,ids,steps,
                               *hist.stride(),capacity,pool.log4_k.shape[1],track,256)
