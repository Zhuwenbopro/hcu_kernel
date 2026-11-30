"""Bitwise validation of front, VERIFY and fused commit against the pinned reference."""
import argparse
import json
from pathlib import Path

import torch

from bench import compare, fixture, layer_state, make_pool, old_native, prepare, update

from . import commit, front, verify


CASES = (
    (1, 1, 37, False, "first"),
    (1, 2, 52, False, "terminal"),
    (7, 2, 54, True, "mixed"),
    (16, 1, 37, False, "mixed"),
    (31, 3, 52, True, "normal"),
    (32, 2, 37, True, "mixed"),
    (32, 3, 52, False, "invalid-checkpoints"),
    (48, 4, 54, True, "terminal"),
)
LOGS = ("log4_k", "log4_delta", "log4_decay", "log4_conv")
FRONT_OUTPUTS = ((0, "q"), (1, "k"), (2, "v"), (3, "z"), (4, "b"), (8, "beta"))


def configure_acceptance(f, mode):
    if mode == "first":
        f.last.zero_()
    elif mode == "terminal":
        f.last.fill_(3)
    elif mode == "mixed":
        f.last[1] = -1
    f.last.masked_fill_(f.live < 0, -1)
    f.track_steps.copy_(f.last.clamp_min(0))
    if mode != "terminal":
        f.track_steps.floor_divide_(2)
    if mode == "invalid-checkpoints":
        f.track[0] = f.initial.shape[1]
        f.track_steps[1] = 5
        f.track_steps[3] = -1
        f.last[4] = 4
        f.last[5] = -1


def live_tensors(pool):
    return pool.mamba_cache.temporal, pool.mamba_cache.conv[0]


def run_case(case, disable_radix_cache):
    batch, layers, seed, pad, mode = case
    i64 = seed % 2 == 0
    f = fixture(batch, layers, seed, pad, i64=i64, edge=True)
    configure_acceptance(f, mode)
    baseline, candidate = make_pool(f, sentinel=True), make_pool(f, sentinel=True)
    valid = (f.live >= 0).repeat_interleave(4)
    mismatches = {}

    for layer, inputs in enumerate(f.inputs):
        ref_state = layer_state(baseline, layer)
        got_state = layer_state(candidate, layer)
        reference = prepare(f, ref_state, inputs, False)
        result = front.launch(
            inputs.x, inputs.ba, got_state.conv, got_state.window, inputs.weight,
            f.live, got_state.log4_k, got_state.log4_decay, inputs.A_log, inputs.dt_bias,
        )
        for index, name in FRONT_OUTPUTS:
            ref, got = reference[index], result[index]
            if index < 3:
                # Padded requests have unspecified temporary Q and V outputs.
                ref, got = ref[:, valid], got[:, valid]
            compare(f"layer{layer}.front.{name}", ref, got, mismatches)

        ref_y = update(f, ref_state, inputs, reference, False)
        got_y = verify.launch(result, got_state, f.live)
        compare(f"layer{layer}.verify.y", ref_y[:, valid], got_y[:, valid], mismatches)

    for label in LOGS:
        compare(f"verify.{label}", getattr(baseline, label), getattr(candidate, label), mismatches)
    for name, pool in (("reference", baseline), ("candidate", candidate)):
        state, history = live_tensors(pool)
        compare(f"{name}.verify.live_ssm", f.initial, state, mismatches)
        compare(f"{name}.verify.live_conv", f.history, history, mismatches)

    ids, steps = (None, None) if disable_radix_cache else (f.track, f.track_steps)
    old_native.commit(baseline, f.live, f.last, ids, steps)
    compiled = commit.launch(
        candidate, f.live, f.last, f.track, f.track_steps,
        disable_radix_cache=disable_radix_cache,
    )
    ref_ssm, ref_conv = live_tensors(baseline)
    got_ssm, got_conv = live_tensors(candidate)
    compare("commit.ssm_pool", ref_ssm, got_ssm, mismatches)
    compare("commit.conv_pool", ref_conv, got_conv, mismatches)
    for label in LOGS:
        compare(f"commit.{label}", getattr(baseline, label), getattr(candidate, label), mismatches)

    valid_checkpoints = (
        (f.live >= 0) & (f.last >= 0) & (f.last < 4)
        & (f.track >= 0) & (f.track < f.initial.shape[1])
        & (f.track_steps >= 0) & (f.track_steps <= f.last)
    )
    slots = f.track[valid_checkpoints].long()
    assert slots.numel() > 0, "test must supply at least one valid checkpoint"
    checkpoint_changes = {}
    compare("ssm", f.initial.index_select(1, slots), got_ssm.index_select(1, slots), checkpoint_changes)
    compare("conv", f.history.index_select(1, slots), got_conv.index_select(1, slots), checkpoint_changes)
    if disable_radix_cache and checkpoint_changes:
        mismatches["radix_off.checkpoint_write"] = checkpoint_changes
    elif not disable_radix_cache and set(checkpoint_changes) != {"ssm", "conv"}:
        mismatches["radix_on.checkpoint_write"] = "expected SSM and Conv checkpoints"

    return dict(
        batch=batch, layers=layers, seed=seed, padding=pad, index_bits=64 if i64 else 32,
        acceptance=mode, disable_radix_cache=disable_radix_cache,
        requested_checkpoints=slots.numel(), checkpoint_written=bool(checkpoint_changes),
        commit_kernel_hash=compiled.hash, passed=not mismatches, mismatches=mismatches,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    assert torch.cuda.is_available()
    for case in CASES:
        for disabled in (True, False):
            record = run_case(case, disabled)
            print(json.dumps(record), flush=True)
            results.append(record)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    if not all(record["passed"] for record in results):
        raise SystemExit("Log4 chain bitwise verification failed")


if __name__ == "__main__":
    main()
