"""Two-rank HIP Graph comparison for BF16 [M,5120] on gfx938. From the gfx938 directory."""

import argparse, csv, json, os, random, ctypes
from contextlib import ExitStack, nullcontext
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors import safe_open
from tp2_ar import TunedOneShotAllreduce, fused_grid
from tp2_gluon_tuned import TunedGluonInt8
from lightop.quant import per_token_quant_int8, per_token_quant_fp8
from validate_release import compare
from quant938_release import (
    Gfx938QuantAllreduce as Release,
    configuration as select,
    _fused_gfx938,
    occupancy,
)

H = 5120


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", required=True)
    p.add_argument("--methods", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=17344)
    p.add_argument(
        "--model", default="/models/qwen3.8/Qwen3.8-27B-Channel-INT8-w8a8", type=Path
    )
    return p.parse_args()


def test(args):
    sizes = []
    for piece in args.sizes.split(","):
        a, *b = map(int, piece.split("-"))
        sizes.extend(range(a, b[0] + 1) if b else [a])
    assert len(sizes) == len(set(sizes)) and 1 <= min(sizes) <= max(sizes) <= 8192
    methods = args.methods.split(",")
    rng = random.Random(args.seed)
    rng.shuffle(sizes)
    fp8s = sorted({name[:1] == "f" for name in methods})
    args.out.mkdir(exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    dist.init_process_group("gloo")
    with ExitStack() as stack:
        stack.callback(dist.destroy_process_group)
        kw = dict(group=dist.group.WORLD, device=device, max_size=8192 * H * 2)
        hip = TunedOneShotAllreduce(**kw)
        stack.callback(hip.close)
        split = TunedOneShotAllreduce(**kw)
        stack.callback(split.close)
        glu = Release(**kw)
        stack.callback(glu.close)
        if any(n.endswith(".stack") for n in methods):
            from sglang.srt.plugins import load_plugins

            load_plugins()
            from hcu_sglang.distributed_aiter import dispatch_custom_allreduce
            from sglang.srt.layers.layernorm import GemmaRMSNorm
            from sglang.srt.distributed.device_communicators.pynccl import (
                PyNcclCommunicator,
            )

            aiter = dispatch_custom_allreduce(
                dist.group.WORLD, device, backend="aiter"
            )(group=dist.group.WORLD, device=device)
            stack.callback(aiter.close)
            assert not aiter.disabled and not aiter.enable_register_for_capturing
            print(
                "AITERMETA",
                rank,
                aiter.transport,
                getattr(aiter, "_all_reduce_max_size", None),
                flush=True,
            )
            rccl = PyNcclCommunicator(group=dist.group.WORLD, device=device)
            assert rccl.available
            norm_layer = GemmaRMSNorm(H, eps=1e-6).to(
                device=device, dtype=torch.bfloat16
            )
        key = "model.language_model.layers.0.post_attention_layernorm.weight"
        shard = json.loads((args.model / "model.safetensors.index.json").read_text())[
            "weight_map"
        ][key]
        with safe_open(args.model / shard, framework="pt") as f:
            w = f.get_tensor(key).to(device=device, dtype=torch.bfloat16).contiguous()
        if any(n.endswith(".stack") for n in methods):
            norm_layer._weight_loader(norm_layer.weight, w)
            w = norm_layer.weight
        gen = torch.Generator(device=device).manual_seed(232 + rank + args.seed)
        xall = torch.randn(
            (max(sizes), H), device=device, dtype=torch.bfloat16, generator=gen
        )
        rall = torch.randn(xall.shape, device=device, dtype=xall.dtype, generator=gen)
        tmp = torch.empty_like(xall)
        rtmp = torch.empty_like(xall)
        ar = torch.empty_like(xall)
        sr = torch.empty_like(xall)
        dst = {
            fp: (
                torch.empty_like(xall, dtype=torch.float8_e4m3fn if fp else torch.int8),
                torch.empty(max(sizes), 1, device=device),
                torch.empty_like(xall),
            )
            for fp in fp8s
        }
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        stack.enter_context(torch.cuda.stream(stream))
        fh = stack.enter_context(
            (args.out / f"timing-{rank}.csv").open("w", newline="")
        )
        writer = csv.writer(fh)
        writer.writerow(("M", "method", "round", "calls", "us", "route"))
        ckf = stack.enter_context(
            (args.out / f"check-{rank}.csv").open("w", newline="")
        )
        ck = csv.writer(ckf)
        ck.writerow(("M", "method", "q", "scale", "residual"))
        cached = {}

        def make(m, name):
            pref, fmt = name.split(".")
            fp = pref == "f"
            x = xall[:m]
            r = rall[:m]
            out = tuple(z[:m] for z in dst[fp])
            cap = fused_grid(m)
            quant = per_token_quant_fp8 if fp else per_token_quant_int8
            if fmt == "split":
                a = (
                    split._ctx,
                    x.data_ptr(),
                    r.data_ptr(),
                    w.data_ptr(),
                    tmp.data_ptr(),
                    rtmp.data_ptr(),
                    m,
                    H,
                    2,
                    1e-6,
                    stream.cuda_stream,
                    cap,
                )

                def call():
                    if split._osar.lib.osar_run_fused_grid(*a):
                        raise RuntimeError("HIP BF16 split launch")
                    return (*quant(tmp[:m]), rtmp[:m])

                return call, "hip+lightop"
            if fmt == "stack":
                custom = aiter.should_custom_ar(x)

                def call():
                    if custom:
                        y = aiter.all_reduce(x, out=ar[:m], registered_input=False)
                    else:
                        with rccl.change_state(enable=True):
                            y = rccl.outplace_all_reduce(x, out_tensor=ar[:m])
                    norm, res = norm_layer(y, sr[:m])
                    return (*quant(norm), res)

                return call, ("aiter_" + str(aiter.transport)) if custom else "rccl"
            if fmt == "hip":
                a = (
                    hip._ctx,
                    x.data_ptr(),
                    r.data_ptr(),
                    w.data_ptr(),
                    *(t.data_ptr() for t in out),
                    m,
                    H,
                    2,
                    1e-6,
                    stream.cuda_stream,
                    cap,
                    2 if fp else 0,
                )

                def call():
                    if hip._osar.run_fused_int8(*a):
                        raise RuntimeError(f"HIP {name} launch failed")
                    return out

                return call, "hip"
            targets = (out[0].view(torch.uint8) if fp else out[0], *out[1:])
            a = glu._arguments(x, r, w, 1e-6, targets)
            if fmt == "port":
                assert not fp
                k, grid, waves, options = TunedGluonInt8._launch_config(m)
            elif fmt == "final":
                grid, waves, pack, cache_w, first, direct_max = select(m, fp)
                options = (waves, grid == m, fp, cache_w, first, pack, direct_max)
                k = _fused_gfx938
            else:
                raise ValueError(f"unknown benchmark method {name}")
            cachekey = (k.__name__, waves, options, fp)
            if cachekey not in cached:
                binary = k.warmup(
                    *a, *options, grid=(1,), num_warps=waves, enable_fp_fusion=False
                )
                cached[cachekey] = occupancy(binary, device, waves)
                if rank == 0:
                    print(
                        "CODE",
                        cachekey,
                        "limit",
                        cached[cachekey],
                        "lds",
                        binary.metadata.shared,
                        flush=True,
                    )
            if grid > cached[cachekey]:
                return None, "nonresident"

            def call():
                k[(grid,)](*a, *options, num_warps=waves, enable_fp_fusion=False)
                return out

            return call, f"{grid}x{waves}"

        for idx, m in enumerate(sizes):
            jobs = {k: make(m, k) for k in methods}
            names = [k for k in methods if jobs[k][0]]
            verify = (
                idx == 0
                or len(sizes) < 128
                or m
                in (
                    1,
                    8,
                    32,
                    64,
                    65,
                    128,
                    129,
                    256,
                    257,
                    512,
                    513,
                    640,
                    641,
                    1024,
                    2048,
                    2049,
                    4096,
                    6553,
                    6554,
                    8192,
                )
                or m % 128 == 1
            )
            if verify:
                for fp in fp8s:
                    prefix = "f." if fp else "i."
                    gold = make(m, prefix + "split")[0]()
                    stream.synchronize()
                    ref = tuple(t.clone() for t in gold)
                    for name in names:
                        if (
                            not name.startswith(prefix)
                            or name.endswith("_mw")
                            or name.endswith("_m")
                            or name.endswith("_mwl")
                        ):
                            continue
                        if name.endswith(".stack"):
                            sr[:m].copy_(rall[:m])
                        stream.synchronize()
                        dist.barrier()
                        out = jobs[name][0]()
                        stream.synchronize()
                        d = compare(out, ref)
                        ck.writerow((m, name, *d))
                        bad = any(d) if not name.endswith(".stack") else d[-1] != 0
                        flags = [None, None]
                        dist.all_gather_object(flags, bad)
                        if any(flags):
                            raise RuntimeError((m, name, rank, d))
                ckf.flush()
                glu.check_int8_status()
            calls = 8 if m <= 128 else 4 if m <= 1024 else 2
            graphs = {}
            keep = {}
            for name in names:
                graph = torch.cuda.CUDAGraph()
                ctx = (
                    aiter.capture()
                    if jobs[name][1].startswith("aiter_")
                    else nullcontext()
                )
                with ctx, torch.cuda.graph(graph, stream=stream):
                    for j in range(calls):
                        keep[name] = jobs[name][0]()
                graphs[name] = graph
            sr[:m].copy_(rall[:m])
            for g in graphs.values():
                g.replay()
            stream.synchronize()
            dist.barrier()
            ev = []
            for repeat in range(args.rounds):
                order = names[:]
                rng.shuffle(order)
                for name in order:
                    if name.endswith(".stack"):
                        sr[:m].copy_(rall[:m])
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record(stream)
                    graphs[name].replay()
                    end.record(stream)
                    ev.append((repeat, name, start, end))
            stream.synchronize()
            for rep, name, start, end in ev:
                writer.writerow(
                    (
                        m,
                        name,
                        rep,
                        calls,
                        start.elapsed_time(end) * 1000 / calls,
                        jobs[name][1],
                    )
                )
            if (idx + 1) % 32 == 0 or idx + 1 == len(sizes):
                fh.flush()
                glu.check_int8_status()
            if rank == 0 and (idx < 2 or (idx + 1) % 256 == 0 or idx + 1 == len(sizes)):
                print("PROGRESS", idx + 1, len(sizes), m, flush=True)


if __name__ == "__main__":
    test(parse())
