#!/usr/bin/env python3
"""Profile one warm eager VERIFY4 call per provider. Timings use bench/run.py instead."""
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import run

DEFAULT_ARMS = "aiter_hip_packed,aiter_hip_dense,own_hip_dense,own_hip_inv_beta"


def summarize(path, arm):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    names = {f"gdn/{arm}/{label}": label for label in ("front", "update")}
    scopes = [e for e in events if e.get("name") in names and e.get("cat") == "user_annotation"
              and e.get("ph") == "X"]
    launches = {}
    for ev in events:
        if ev.get("cat") not in ("cuda_runtime", "hip_runtime", "cuda_driver"):
            continue
        corr = ev.get("args", {}).get("correlation")
        if corr is None:
            continue
        for scope in scopes:
            if (scope["pid"], scope["tid"]) == (ev["pid"], ev["tid"]) and (
                    scope["ts"] <= ev["ts"] <= scope["ts"] + scope["dur"]):
                launches[corr] = names[scope["name"]]
                break
    gpu = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    records = []
    for e in gpu:
        name = e["name"]
        corr = e.get("args", {}).get("correlation")
        scope = launches.get(corr, "unmapped")
        if "bfloat16_to_float_copy_kernel_cuda" in name:
            kind = "bf16_to_fp32"
        elif "direct_copy_kernel_cuda" in name:
            kind = "direct_copy"
        elif "fused_qkvzba_split_reshape_cat_contiguous_kernel" in name:
            kind = "original_split"
        elif "_causal_conv1d_update_kernel" in name:
            kind = "original_conv"
        elif "sglang_fused_sigmoid_gating_delta_rule_update_kernel" in name:
            kind = "aiter_hip_update"
        elif scope == "front":
            kind = "front_other"
        elif scope == "update":
            kind = "update_other"
        else:
            kind = "other"
        records.append({"stage": scope, "family": kind, "name": name,
                        "duration_us": e.get("dur"), "stream": e.get("args", {}).get("stream"),
                        "correlation": corr})
    by_stage = {stage:dict(collections.Counter(r["family"] for r in records if r["stage"] == stage))
                for stage in ("front", "update", "unmapped")}
    return {"raw_trace": path.name, "gpu_kernel_count": len(records),
            "matched_host_scopes": [s["name"] for s in scopes],
            "families": dict(collections.Counter(r["family"] for r in records)),
            "families_by_stage": by_stage,
            "gpu_runtime_coverage": f"{sum(r['stage'] != 'unmapped' for r in records)}/{len(records)}",
            "gpu_memory_activities": dict(collections.Counter(e.get("cat") for e in events
                            if e.get("cat") in ("gpu_memcpy","gpu_memset"))), "kernels": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--arms", default=DEFAULT_ARMS)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--out-dir", required=True, type=Path)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    c = run.fixture(a.batch, a.seed)
    report = {"mode":"warmed_eager_one_chain", "batch":a.batch, "seed":a.seed,
              "warmups":a.warmups,"live":c.live.tolist(), "scratch":c.mids.tolist(), "arms":{}}
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    for arm in a.arms.split(","):
        run.reset(c)
        for _ in range(a.warmups):
            run.full(c, arm)
        torch.cuda.synchronize()
        run.reset(c)
        torch.cuda.synchronize()
        with profile(activities=activities, record_shapes=True) as prof:
            with record_function(f"gdn/{arm}/chain"):
                with record_function(f"gdn/{arm}/front"):
                    prepared = run.prepare(c, arm)
                with record_function(f"gdn/{arm}/update"):
                    output = run.update(c, prepared, arm)
            torch.cuda.synchronize()
        path = a.out_dir / f"bs{a.batch}-{arm}.trace.json.gz"
        prof.export_chrome_trace(str(path))
        entry = summarize(path, arm)
        entry["qkv_contiguous"] = [t.is_contiguous() for t in prepared[:3]]
        entry["output_shape"] = list(output.shape)
        report["arms"][arm] = entry
        run.save(a.out_dir/"profile-summary.json", report)
        print("TRACE", arm, entry["gpu_kernel_count"], entry["families_by_stage"], entry["gpu_runtime_coverage"],
              flush=True)
        if not entry["gpu_kernel_count"]:
            raise RuntimeError(f"No kernel events for {arm}; counts do not establish coverage")
        del output, prepared, prof


if __name__ == "__main__":
    main()

