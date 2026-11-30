"""Bitwise tests for the standalone fused replay Radix switch."""
import argparse
import json
from pathlib import Path

import torch

from bench import compare, fixture, layer_state, make_pool, old_native, prepare, reset, update
from replay_triton import launch


ARMS = ("f-8-4", "fg-8-4")
LOG_NAMES = ("log4_k", "log4_delta", "log4_decay", "log4_conv")
CASES = (
    (1, 1, 71, False, "first"),
    (7, 2, 72, True, "mixed"),
    (32, 1, 73, False, "mixed"),
    (48, 4, 74, True, "terminal"),
)


def init_logs(pool, fixture_data):
    for layer, inputs in enumerate(fixture_data.inputs):
        state = layer_state(pool, layer)
        front = prepare(fixture_data, state, inputs, False)
        update(fixture_data, state, inputs, front, "language-8-1")


def snapshots(conv, temporal, slots):
    return temporal.index_select(1, slots), conv.index_select(1, slots)


def run_case(case, disable_radix_cache):
    batch, layers, seed, pad, mode = case
    f = fixture(batch, layers, seed, pad, i64=seed % 2 == 0, edge=True)
    live_mask = f.live >= 0
    if mode == "first":
        f.last[live_mask] = 0
    elif mode == "terminal":
        f.last[live_mask] = 3
    else:
        # Reject one request while retaining valid checkpoints for other requests.
        f.last[1] = -1
    f.track_steps.copy_(f.last.clamp_min(0) // 2)
    track_mask = live_mask & (f.last >= 0) & (f.track >= 0)
    checkpoint_slots = f.track[track_mask].to(torch.int64)
    assert checkpoint_slots.numel() > 0, "the fixture must request a real checkpoint"
    live_slots = f.live[live_mask & (f.last >= 0)].to(torch.int64)
    baseline, candidate = make_pool(f, sentinel=True), make_pool(f, sentinel=True)
    init_logs(baseline, f)
    for field in LOG_NAMES:
        getattr(candidate, field).copy_(getattr(baseline, field))

    ids, steps = (None, None) if disable_radix_cache else (f.track, f.track_steps)
    old_native.commit(baseline, f.live, f.last, ids, steps)
    first_state, first_conv = snapshots(f.history, f.initial, checkpoint_slots)
    initial_live_state, initial_live_conv = snapshots(f.history, f.initial, live_slots)

    results = []
    for arm in ARMS:
        reset(candidate, f)
        kernel = launch(candidate, f, arm, "commit", disable_radix_cache=disable_radix_cache)
        temporal, conv = candidate.mamba_cache.temporal, candidate.mamba_cache.conv[0]
        mismatches = {}
        compare("temporal", temporal, baseline.mamba_cache.temporal, mismatches)
        compare("conv", conv, baseline.mamba_cache.conv[0], mismatches)
        for field in LOG_NAMES:
            compare(field, getattr(candidate, field), getattr(baseline, field), mismatches)
        saved_state, saved_conv = snapshots(conv, temporal, checkpoint_slots)
        changes = {}
        compare("checkpoint_state", saved_state, first_state, changes)
        compare("checkpoint_conv", saved_conv, first_conv, changes)
        if disable_radix_cache:
            mismatches.update(changes)
        elif len(changes) != 2:
            mismatches["checkpoint_write"] = "expected both checkpoint tensors to change"
        live_state, live_conv = snapshots(conv, temporal, live_slots)
        live_changes = {}
        compare("live_state", live_state, initial_live_state, live_changes)
        compare("live_conv", live_conv, initial_live_conv, live_changes)
        if len(live_changes) != 2:
            mismatches["live_write"] = "expected both live tensors to change"

        if disable_radix_cache:
            reset(candidate, f)
            explicit_off = launch(candidate, f, arm, "commit", track=False)
            if kernel.hash != explicit_off.hash:
                mismatches["specialization"] = "Radix-off did not select the TRACK=False kernel"

        record = dict(
            arm=arm, batch=batch, layers=layers, padding=pad, mode=mode,
            index_bits=64 if seed % 2 == 0 else 32,
            disable_radix_cache=disable_radix_cache,
            requested_checkpoints=int(checkpoint_slots.numel()),
            checkpoint_written=bool(changes), kernel_hash=kernel.hash,
            passed=not mismatches, mismatches=mismatches)
        results.append(record)
        print(json.dumps(record), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disable-radix-cache", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = []
    for case in CASES:
        records.extend(run_case(case, args.disable_radix_cache))
    args.out.write_text(json.dumps(records, indent=2) + "\n")
    if not all(record["passed"] for record in records):
        raise SystemExit("bitwise Radix switch validation failed")


if __name__ == "__main__":
    main()
