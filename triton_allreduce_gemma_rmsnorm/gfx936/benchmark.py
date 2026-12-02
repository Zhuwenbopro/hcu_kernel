"""TP2 AR + residual + Gemma RMSNorm + per-token INT8 on two gfx936 HCU devices."""
import argparse
import csv
import datetime
import json
import os
import random
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from tp2_ar import TunedOneShotAllreduce, fused_grid
from tp2_gluon import GluonOneShotAllreduce, _fused_int8

from tp2_gluon_tuned import TunedGluonInt8

WIDTH = 5120
EPS = 1e-6
METHODS = ("hip_fused", "gluon16_fused", "gluon_tuned", "aiter_model", "hip_norm_quant")
CHECKS = (1, 8, 32, 65, 128, 129, 512, 1024, 2048, 4096, 4097, 6144, 6553, 6554, 8191, 8192)

def real_weight(path, norm, device):
    key = "model.language_model.layers.0.post_attention_layernorm.weight"
    with (path / "model.safetensors.index.json").open() as index:
        shard = json.load(index)["weight_map"][key]
    with safe_open(path / shard, framework="pt") as file:
        values = file.get_tensor(key).to(device)
        assert values.shape == (WIDTH,), values.shape
        norm._weight_loader(norm.weight, values)
    return norm.weight

def verify(got, expected):
    if [x.shape for x in got] != [x.shape for x in expected]:
        raise AssertionError([x.shape for x in got])
    if [x.dtype for x in got] != [x.dtype for x in expected]:
        raise AssertionError([x.dtype for x in got])
    return tuple(int((a.view(bits)!=b.view(bits)).count_nonzero().item())
                 for a,b,bits in zip(got,expected,(torch.int8,torch.int32,torch.int16)))

def parsed():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--sizes",nargs="+",type=int)
    p.add_argument("--first",type=int,default=1)
    p.add_argument("--last",type=int,default=8192)
    p.add_argument("--max-rows",type=int,default=8192)
    p.add_argument("--rounds",type=int,default=9)
    p.add_argument("--seed",type=int,default=514284)
    return p.parse_args()

def ratio_progress(rank,index,count,rows,results):
    if rank==0 and (index < 8 or (index+1)%64 == 0 or index+1==count):
        print(f"PROGRESS {index+1}/{count} M={rows} local_us={results}",flush=True)

def benchmark(args):
    os.environ.setdefault("HCU_ADAPTER_HOST", "sglang")
    os.environ.setdefault("SGLANG_PLUGINS", "hcu")
    os.environ.setdefault("AITER_AR_TRANSPORT", "auto")
    os.environ.setdefault("AITER_AR_MAX_SIZE_MB", "128")
    os.environ.setdefault("AITER_AR_SMALL_MESSAGE", "off")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    dist.init_process_group("gloo",timeout=datetime.timedelta(seconds=240))

    from sglang.srt.plugins import load_plugins
    load_plugins()
    from hcu_sglang.distributed_aiter import dispatch_custom_allreduce
    from lightop.quant import per_token_quant_int8
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    order = list(args.sizes or range(args.first,args.last+1))
    assert len(order)==len(set(order)) and 1<=min(order)<=max(order)<=args.max_rows<=8192
    rng = random.Random(args.seed)
    rng.shuffle(order)
    shape = (args.max_rows, WIDTH)
    window_bytes = args.max_rows*WIDTH*2
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        aiter = dispatch_custom_allreduce(dist.group.WORLD,device,backend="aiter")(group=dist.group.WORLD,device=device)
        cleanup.callback(aiter.close)
        if aiter.disabled or aiter.transport != "ipc" or aiter.enable_register_for_capturing:
            raise RuntimeError("AITER baseline requires IPC copy-in on both ranks")
        from sgl_kernel.layernorm import _resolve_fused_add_impl
        rccl = PyNcclCommunicator(group=dist.group.WORLD, device=device)
        if not rccl.available:
            raise RuntimeError("SGLang PyNcclCommunicator could not load RCCL")
        print(f"BASELINE aiter_ar_limit={getattr(aiter, '_all_reduce_max_size', 'unknown')} gemma_impl={_resolve_fused_add_impl()} " f" {rank=} {aiter.transport=} {aiter.enable_register_for_capturing=} "
              f"max_message={getattr(aiter,'max_size','unknown')} norm={GemmaRMSNorm.__module__} "
              f"quant={per_token_quant_int8.__module__}",flush=True)
        hip = TunedOneShotAllreduce(dist.group.WORLD,device,max_size=window_bytes)
        split = TunedOneShotAllreduce(dist.group.WORLD,device,max_size=window_bytes)
        gluon = GluonOneShotAllreduce(dist.group.WORLD,device,max_size=window_bytes)
        tuned = TunedGluonInt8(dist.group.WORLD,device,max_size=window_bytes)
        for comm in (hip,split,gluon,tuned):
            cleanup.callback(comm.close)
        norm = GemmaRMSNorm(WIDTH,eps=EPS).to(device=device,dtype=torch.bfloat16)
        weight = real_weight(args.model,norm,device)
        native_int8 = hip._osar.run_fused_int8
        native_norm = split._osar.lib.osar_run_fused_grid

        gen = torch.Generator(device=device).manual_seed(46609+rank)
        full_x = torch.randn(shape,device=device,dtype=torch.bfloat16,generator=gen)
        full_r = torch.randn(shape,device=device,dtype=torch.bfloat16,generator=gen)
        ar_out = torch.empty_like(full_x)
        aiter_r = torch.empty_like(full_r)
        r_mid = torch.empty_like(full_r)
        y_mid = torch.empty_like(full_x)
        outputs = {}
        for name in ("hip_fused","gluon16_fused","gluon_tuned"):
            outputs[name] = (torch.empty_like(full_x,dtype=torch.int8),
                             torch.empty((shape[0],1),device=device,dtype=torch.float32),
                             torch.empty_like(full_r))

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        cleanup.enter_context(torch.cuda.stream(stream))
        timing_file=cleanup.enter_context((args.output/f"timing-rank{rank}.csv").open("w",newline=""))
        writer=csv.writer(timing_file)
        writer.writerow(("M","method","round","calls","us","ar_route"))
        check_file=cleanup.enter_context((args.output/f"checks-rank{rank}.csv").open("w",newline=""))
        checks=csv.writer(check_file)
        checks.writerow(("M","method","q_diff","scale_diff","residual_diff","q_abs_max"))
        for idx,rows in enumerate(order):
            x, residual = full_x[:rows], full_r[:rows]
            cap = fused_grid(rows)
            grid = min(rows,cap)
            calls = 8 if rows<=128 else 4 if rows<=1024 else 2
            dst={key: tuple(t[:rows] for t in val) for key,val in outputs.items()}
            args_hip=(hip._ctx,x.data_ptr(),residual.data_ptr(),weight.data_ptr(),
                      *(t.data_ptr() for t in dst["hip_fused"]),
                      rows,WIDTH,2,EPS,stream.cuda_stream,cap,0)
            args_gluon=gluon._arguments(x,residual,weight,EPS,dst["gluon16_fused"])
            kernel, newgrid, waves, options = tuned._launch_config(rows)
            if newgrid > tuned._gluon_limits[weight.dtype]: raise RuntimeError(("occupancy",rows,newgrid))
            argnew=tuned._arguments(x,residual,weight,EPS,dst["gluon_tuned"])
            aiter_selected = aiter.should_custom_ar(x)
            ar_route = "aiter_ipc" if aiter_selected else "rccl"
            args_split=(split._ctx,x.data_ptr(),residual.data_ptr(),weight.data_ptr(),
                        y_mid.data_ptr(),r_mid.data_ptr(),rows,WIDTH,2,EPS,stream.cuda_stream,cap)

            def launch(name):
                if name=="hip_fused":
                    rc=native_int8(*args_hip)
                    if rc:
                        raise RuntimeError(f"HIP INT8 launch failed {rows=} {rc=}")
                    return dst[name]
                if name=="gluon16_fused":
                    _fused_int8[(grid,)](*args_gluon,num_warps=16,enable_fp_fusion=False)
                    return dst[name]
                if name=="gluon_tuned":
                    kernel[(newgrid,)](*argnew, *options, num_warps=waves, enable_fp_fusion=False)
                    return dst[name]
                if name=="aiter_model":
                    if aiter_selected:
                        out=aiter.all_reduce(x,out=ar_out[:rows],registered_input=False)
                    else:
                        with rccl.change_state(enable=True):
                            out=rccl.outplace_all_reduce(x,out_tensor=ar_out[:rows])
                    y,r=norm(out,aiter_r[:rows])
                    return (*per_token_quant_int8(y),r)
                rc=native_norm(*args_split)
                if rc:
                    raise RuntimeError(f"HIP BF16 launch failed {rows=} {rc=}")
                return (*per_token_quant_int8(y_mid[:rows]),r_mid[:rows])

            # Do the first JIT compilation for every path before capturing.
            if idx==0 or rows<=512 or rows % 128 in (0,1,127) or rows in CHECKS:
                output_checks={}
                for name in METHODS:
                    if name=="aiter_model":
                        aiter_r[:rows].copy_(residual)
                    stream.synchronize()
                    dist.barrier()
                    output_checks[name]=launch(name)
                    stream.synchronize()
                ref=output_checks["hip_fused"]
                for name in METHODS[1:]:
                    out=output_checks[name]
                    q,scale,resbit=verify(out,ref)
                    delta=int((out[0].to(torch.int16)-ref[0].to(torch.int16)).abs().max().item()) if q else 0
                    checks.writerow((rows,name,q,scale,resbit,delta))
                    statuses = [None, None]
                    dist.all_gather_object(statuses,(q,scale,resbit,delta))
                    if name in ("gluon16_fused","gluon_tuned","hip_norm_quant") and any(any(values) for values in statuses):
                        raise AssertionError((rows,name,statuses))
                    if any(values[2] for values in statuses):
                        raise AssertionError((rows,name,"residual mismatch",statuses))
                gluon.check_int8_status()
                tuned.check_int8_status()
                check_file.flush()
                if rank==0:
                    print(f"VERIFIED {rows=} {grid=}",flush=True)

            graphs = {}
            # Keep quant and in-place norm tensors alive up to the last replay.
            graph_outputs = {}
            for name in METHODS:
                graphs[name] = torch.cuda.CUDAGraph()
                ctx = aiter.capture() if name=="aiter_model" and aiter_selected else nullcontext()
                with ctx, torch.cuda.graph(graphs[name],stream=stream):
                    for _ in range(calls):
                        graph_outputs[name]=launch(name)
            events={name: [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                          for _ in range(args.rounds)] for name in METHODS}
            sequence=list(METHODS)
            aiter_r[:rows].copy_(residual)
            dist.barrier()
            for graph in graphs.values():
                graph.replay()
            stream.synchronize()
            for trial in range(args.rounds):
                rng.shuffle(sequence)
                for name in sequence:
                    if name=="aiter_model":
                        aiter_r[:rows].copy_(residual)
                    begin,end=events[name][trial]
                    begin.record(stream)
                    graphs[name].replay()
                    end.record(stream)
            stream.synchronize()
            for name in METHODS:
                for trial,(begin,end) in enumerate(events[name]):
                    writer.writerow((rows,name,trial,calls,f"{begin.elapsed_time(end)*1000/calls:.6f}",
                                     ar_route if name == "aiter_model" else ""))
            if (idx+1)%32==0 or idx+1==len(order):
                timing_file.flush()
                gluon.check_int8_status()
                tuned.check_int8_status()
            ratio_progress(rank,idx,len(order),rows,
                           {name:round(events[name][-1][0].elapsed_time(events[name][-1][1])*1000/calls,2)
                            for name in METHODS} if rank==0 and (idx<8 or (idx+1)%64==0 or idx+1==len(order)) else {})

if __name__=="__main__":
    benchmark(parsed())
