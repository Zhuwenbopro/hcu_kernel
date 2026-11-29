#!/usr/bin/env python3
"""VERIFY4 chain benchmark on gfx936. Each provider sees the same weights and slots."""
import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "front", ROOT / "update", ROOT / "hip"):
    sys.path.insert(0, str(path))

from aiter.ops.fla import sglang_fused_sigmoid_gating_delta_rule_update as aiter_hip
from aiter.ops.triton.fla.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update as aiter_triton,
)
from hcu_adapter.fla_hcu.conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkvzba_split_reshape_cat_contiguous as original_split,
)

QH, VH, D, W, T = 8, 24, 128, 5120, 4
BF, FP = torch.bfloat16, torch.float32


def tensor(shape, scale=1., dtype=BF):
    return torch.randn(shape, device="cuda", dtype=dtype).mul_(scale)


def fixture(batch, seed):
    torch.manual_seed(seed)
    rows = T * batch
    slots = batch + 4
    order = torch.randperm(slots, device="cuda", dtype=torch.int64)
    live = order[:batch].to(torch.int32)
    mids = order.roll(-1)[:batch].to(torch.int32)
    history0 = tensor((slots, W, 3))
    initial = tensor((slots, VH, D, D), .03, FP)
    return SimpleNamespace(
        batch=batch, rows=rows, slots=slots, live=live, mids=mids,
        x=tensor((rows, 8192)), y=tensor((rows, VH * 2)),
        weight=tensor((W, T), .4), history0=history0, history=history0.clone(),
        conv_window=torch.empty((slots, T, W, 3), dtype=BF, device="cuda"),
        initial=initial, snapshot=torch.empty((slots, T, VH, D, D), dtype=FP, device="cuda"),
        alog=tensor((VH,), .18, FP), dt=tensor((VH,), .18),
        cu=torch.arange(0, rows + 1, T, dtype=torch.int32, device="cuda"),
    )


def reset(c):
    c.history.copy_(c.history0)
    c.conv_window.fill_(-7)
    c.snapshot.fill_(-9)


def packed_front(c):
    pre, z, b, a = original_split(c.x, c.y, QH, VH, D, D)
    out = causal_conv1d_update(
        pre.view(c.batch, T, W).transpose(1, 2), c.history, c.weight, None, "silu",
        conv_state_indices=c.live, intermediate_conv_window=c.conv_window,
        intermediate_state_indices=c.mids,
    )
    parts = out.transpose(1, 2).reshape(c.rows, W).split((QH * D, QH * D, VH * D), -1)
    q, k, v = [x.view(1, c.rows, -1, D) for x in parts]
    return q, k, v, z, b, a, None, None, None


def prepare(c, arm):
    if arm.endswith("_packed"):
        return packed_front(c)
    import front
    return front.launch(
        c.x, c.y, c.history, c.conv_window, c.weight, c.live, c.mids,
        with_norm="_inv" in arm, with_beta="beta" in arm,
    )


def update(c, front_out, arm):
    q, k, v, _z, b, a, iq, ik, beta = front_out
    extra = {}
    if arm.startswith("aiter_hip"):
        fn = aiter_hip
    elif arm.startswith("aiter_triton"):
        fn = aiter_triton
    elif arm.startswith("own_hip"):
        from own_hip import update as fn
        extra = dict(inv_q=iq, inv_k=ik, beta=beta)
    else:
        from my_update import update as fn
        extra = dict(inv_q=iq, inv_k=ik, beta=beta)
    result = fn(
        q=q, k=k, v=v, a=a, b=b, dt_bias=c.dt, A_log=c.alog, softplus_beta=1.,
        softplus_threshold=20., is_kda=False, initial_state_source=c.initial,
        initial_state_indices=c.live, intermediate_state_indices=c.mids,
        intermediate_states_buffer=c.snapshot, cu_seqlens=c.cu, cache_steps=T,
        use_qk_l2norm_in_kernel=True, disable_state_update=True, **extra,
    )
    return result[0] if isinstance(result, (tuple, list)) else result


def full(c, arm):
    return update(c, prepare(c, arm), arm)


def viewbits(x):
    assert x.dtype in (BF, FP), x.dtype
    return x.view(torch.int16 if x.dtype == BF else torch.int32)


def diff(ref, got):
    if ref.shape != got.shape or ref.dtype != got.dtype:
        raise AssertionError((ref.shape, got.shape, ref.dtype, got.dtype))
    mask = viewbits(ref) != viewbits(got)
    count = int(mask.sum())
    result = {"elements": ref.numel(), "unequal_bits": count, "max_abs": 0.0}
    if count:
        # Locate the first difference without materializing all differing coordinates.
        flat = int(mask.reshape(-1).to(torch.uint8).argmax())
        coords = []
        for dim in reversed(ref.shape):
            coords.append(flat % dim)
            flat //= dim
        key = tuple(reversed(coords))
        result.update(first_index=key, expected=float(ref[key]), observed=float(got[key]),
                      max_abs=float((ref.float() - got.float()).abs().max()))
    return result


def steps_diff(c, y_ref, y):
    active = c.live >= 0
    lhs, rhs = (v.reshape(c.batch, T, VH, D)[active] for v in (y_ref, y))
    return [diff(lhs[:, t], rhs[:, t]) for t in range(T)]


def front_diff(c, pre, out):
    active = (c.live >= 0).repeat_interleave(T)
    result = {}
    for i, name in enumerate(("q", "k", "v", "z", "b", "a")):
        lhs, rhs = pre[i], out[i]
        if i < 3:
            # Negative conv slots leave q/k/v unspecified for those token rows.
            lhs, rhs = lhs[:, active], rhs[:, active]
        result[name] = diff(lhs, rhs)
    return result


def check(c, arms):
    reset(c)
    initial0 = c.initial.clone()
    pre = packed_front(c)
    # Ref recurrence consumes the original strided split+conv outputs.
    ref_y = update(c, pre, "aiter_triton_packed").clone()
    ref_states = c.snapshot.clone()
    conv_h, conv_w = c.history.clone(), c.conv_window.clone()
    inactive = torch.ones(c.slots, device="cuda", dtype=torch.bool)
    inactive[c.mids[c.mids >= 0].long()] = False
    result = {}
    for arm in arms:
        reset(c)
        front_out = prepare(c, arm)
        y = update(c, front_out, arm)
        row = {"front": front_diff(c, pre, front_out),
               "qkv_contiguous": [t.is_contiguous() for t in front_out[:3]],
               "conv_history": diff(conv_h, c.history), "conv_windows": diff(conv_w, c.conv_window),
               "output": steps_diff(c, ref_y, y),
               "snapshot": [diff(ref_states[:, t], c.snapshot[:, t]) for t in range(T)],
               "inactive_scratch_intact": bool((c.snapshot[inactive] == -9.).all()),
               "live_ssm": diff(initial0, c.initial)}
        row["all_bits"] = (row["inactive_scratch_intact"] and
                           all(z["unequal_bits"] == 0 for z in (
                               *row["front"].values(), row["conv_history"], row["conv_windows"],
                               *row["output"], *row["snapshot"], row["live_ssm"])))
        if row["live_ssm"]["unequal_bits"]:
            c.initial.copy_(initial0)
        result[arm] = row
        print("CHECK", c.batch, arm, row["all_bits"],
              [s["unequal_bits"] for s in row["output"]],
              [s["unequal_bits"] for s in row["snapshot"]], flush=True)
    return result


def perf(c, arms, stages, rounds, repeats, inner):
    # Fix conv history at the state produced at step 4. Every replay then starts from
    # the same history without timing a memcpy. Correctness tests use random history.
    tails = c.x.view(c.batch, T, -1)[:, 1:, :W].transpose(1, 2)
    c.history0[c.live.long()] = tails
    reset(c)
    graphs = {}
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for arm in arms:
            for stage in stages:
                if stage == "update":
                    inputs = prepare(c, arm)
                    def fn():
                        return update(c, inputs, arm)
                elif stage == "chain":
                    def fn():
                        return full(c, arm)
                else:
                    def fn():
                        return prepare(c, arm)
                # Keep update-only graph inputs alive outside capture.
                for _ in range(3):
                    fn()
                warm.synchronize()
                if not torch.equal(c.history, c.history0):
                    raise RuntimeError(f"{arm}/{stage} changed the fixed-point conv history")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=warm):
                    for _ in range(inner):
                        out = fn()
                graphs[(stage, arm)] = (graph, inputs if stage == "update" else None, out)
                del out
    torch.cuda.current_stream().wait_stream(warm)
    sync = torch.cuda.synchronize
    samples = {k: [] for k in graphs}
    keys = list(graphs)
    rs = random.Random(701)
    for key in keys:
        graphs[key][0].replay()
    sync()
    for _ in range(rounds):
        rs.shuffle(keys)
        for key in keys:
            g = graphs[key][0]
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                g.replay()
            stop.record()
            stop.synchronize()
            samples[key].append(start.elapsed_time(stop) * 1e3 / (repeats * inner))
    stats = {}
    for (stage, arm), times in samples.items():
        stats.setdefault(stage, {})[arm] = {"median_us": statistics.median(times), "samples_us": times}
        print("TIMING", c.batch, stage, arm, round(statistics.median(times), 3), flush=True)
    return stats


def int_list(s):
    return [int(k) for k in s.split(",")]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--mode", choices=("check","perf"), required=True)
    cli.add_argument("--batches", type=int_list, default=[1,16,32,48])
    cli.add_argument("--seeds", type=int_list, default=[37])
    cli.add_argument("--arms", help="Comma-separated subset of runner arms")
    cli.add_argument("--with-own-hip", action="store_true")
    cli.add_argument("--pad-last", action="store_true", help="Mark last request as padding for correctness tests")
    cli.add_argument("--stages", default="update,chain")
    cli.add_argument("--rounds", type=int, default=9)
    cli.add_argument("--repeats", type=int, default=7)
    cli.add_argument("--inner", type=int, default=3)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.pad_last and args.mode != "check":
        cli.error("--pad-last is supported for correctness only")
    variants = ["dense","inv","beta","inv_beta"]
    arms = ["aiter_triton_packed","aiter_triton_dense","aiter_hip_packed","aiter_hip_dense"]
    arms += ["own_" + suffix for suffix in variants]
    if args.with_own_hip:
        arms += ["own_hip_" + suffix for suffix in variants]
    if args.arms:
        chosen = args.arms.split(",")
        if set(chosen) - set(arms):
            raise ValueError(f"unknown arm, available: {arms}")
        arms = chosen
    stages = args.stages.split(",")
    if set(stages) - {"front","update","chain"}:
        raise ValueError("stages must be front,update,chain")
    result = {"mode": args.mode, "torch": str(torch.__version__), "hip": torch.version.hip,
              "device": torch.cuda.get_device_name(), "arch": torch.cuda.get_device_properties(0).gcnArchName,
              "arms": arms, "stages": stages, "pad_last":args.pad_last, "inner":args.inner, "rounds":args.rounds, "repeats":args.repeats,
              "records":[]}
    print("BEGIN", args.mode, arms, flush=True)
    for batch in args.batches:
        for seed in args.seeds:
            c = fixture(batch, seed)
            if args.pad_last:
                c.live[-1] = -1
                c.mids[-1] = -1
            t0 = time.monotonic()
            if args.mode == "check":
                results = check(c, arms)
            else:
                results = perf(c, arms, stages, args.rounds, args.repeats, args.inner)
            result["records"].append({"batch":batch, "seed":seed, "elapsed_s":time.monotonic()-t0,
                                      "live":c.live.tolist(), "scratch":c.mids.tolist(), "results":results})
            save(args.output, result)
            del c, results
            gc.collect()
            torch.cuda.empty_cache()
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    main()



