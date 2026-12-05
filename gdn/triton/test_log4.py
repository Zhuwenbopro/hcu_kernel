"""Bitwise validation of front, VERIFY and fused commit against the pinned reference."""
import argparse
import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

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
COMPACT_FRONT_CASE = (9, 1, 37, True, "mixed")
QWEN4_BOUNDARY_CASES = (
    (8, 1, 52, True, "mixed"),
    COMPACT_FRONT_CASE,
    (17, 1, 52, False, "normal"),
    (39, 1, 37, True, "mixed"),
    (40, 1, 52, False, "normal"),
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


def qwen4_case(f, baseline, strided_history):
    # Keep the first two of every three V heads so each retained head still reads
    # the same K head in the frozen 24-head HIP reference.
    device = f.initial.device
    heads = torch.arange(24, device=device).view(8, 3)[:, :2].reshape(-1)
    value_channels = (heads[:, None] * 128 + torch.arange(128, device=device)).flatten()
    conv_channels = torch.cat((torch.arange(2048, device=device), 2048 + value_channels))
    qkvz_channels = torch.cat((conv_channels, 5120 + value_channels))
    ba_channels = torch.cat((heads, 24 + heads))
    history = f.history.index_select(-2, conv_channels)
    if strided_history:
        history = history.transpose(-1, -2).contiguous().transpose(-1, -2)
    state = f.initial.index_select(-3, heads)
    pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=state, conv=[history]),
        log4_k=baseline.log4_k.clone(),
        log4_delta=baseline.log4_delta.index_select(-2, heads),
        log4_decay=baseline.log4_decay.index_select(-1, heads),
        log4_conv=baseline.log4_conv.index_select(-2, conv_channels),
    )
    inputs = []
    for source in f.inputs:
        x = source.x.index_select(-1, qkvz_channels)
        ba = source.ba.index_select(-1, ba_channels)
        # The production fused projection can pass column slices with larger row strides.
        x, ba = torch.cat((x, ba), dim=-1).split((x.shape[-1], ba.shape[-1]), dim=-1)
        inputs.append(SimpleNamespace(
            x=x, ba=ba, weight=source.weight.index_select(0, conv_channels),
            A_log=source.A_log.index_select(0, heads), dt_bias=source.dt_bias.index_select(0, heads),
        ))
    return pool, inputs, heads, conv_channels


def candidate_layer_state(pool, layer):
    conv_log = pool.log4_conv[layer]
    scratch, width, _ = conv_log.shape
    window = conv_log.as_strided((scratch, 4, width, 3), (width * 6, 1, 6, 1))
    return SimpleNamespace(
        temporal=pool.mamba_cache.temporal[layer], conv=pool.mamba_cache.conv[0][layer],
        window=window, log4_k=pool.log4_k[layer], log4_delta=pool.log4_delta[layer],
        log4_decay=pool.log4_decay[layer],
    )


def selected(tensor, indices, dim):
    return tensor.index_select(dim, indices) if indices is not None else tensor


def run_case(case, disable_radix_cache, value_heads=24, verify_reference=None, *, return_raw_b=True):
    batch, layers, seed, pad, mode = case
    i64 = seed % 2 == 0
    f = fixture(batch, layers, seed, pad, i64=i64, edge=True)
    configure_acceptance(f, mode)
    baseline = make_pool(f, sentinel=True)
    if value_heads == 16:
        candidate, candidate_inputs, heads, channels = qwen4_case(f, baseline, i64)
    else:
        candidate, candidate_inputs = make_pool(f, sentinel=True), f.inputs
        heads = channels = None
    log_projections = {
        "log4_k": (None, -2), "log4_delta": (heads, -2),
        "log4_decay": (heads, -1), "log4_conv": (channels, -2),
    }
    valid = (f.live >= 0).repeat_interleave(4)
    mismatches = {}
    front_kwargs = {} if return_raw_b else {"return_raw_b": False}
    fields = FRONT_OUTPUTS if return_raw_b else (*FRONT_OUTPUTS[:4], FRONT_OUTPUTS[-1])

    for layer, (inputs, got_inputs) in enumerate(zip(f.inputs, candidate_inputs, strict=True)):
        ref_state = layer_state(baseline, layer)
        got_state = candidate_layer_state(candidate, layer)
        reference = prepare(f, ref_state, inputs, False)
        result = front.launch(
            got_inputs.x, got_inputs.ba, got_state.conv, got_state.window, got_inputs.weight,
            f.live, got_state.log4_k, got_state.log4_decay, got_inputs.A_log, got_inputs.dt_bias,
            **front_kwargs,
        )
        assert len(result) == (9 if return_raw_b else 5)
        for compact_index, (index, name) in enumerate(fields):
            ref, got = reference[index], result[index if return_raw_b else compact_index]
            if index < 3:
                # Padded requests have unspecified temporary Q and V outputs.
                ref, got = ref[:, valid], got[:, valid]
            if index in (2, 3, 4, 8):
                ref = selected(ref, heads, -2 if index in (2, 3) else -1)
            compare(f"layer{layer}.front.{name}", ref, got, mismatches)

        if verify_reference is None:
            ref_y = update(f, ref_state, inputs, reference, False)
        else:
            ref_y = verify_reference(reference, ref_state, f.live)
        got_y = verify.launch(result, got_state, f.live)
        compare(f"layer{layer}.verify.y", selected(ref_y[:, valid], heads, -2), got_y[:, valid], mismatches)

    for label in LOGS:
        indices, axis = log_projections[label]
        compare(f"verify.{label}", selected(getattr(baseline, label), indices, axis),
                getattr(candidate, label), mismatches)
    initial, history = selected(f.initial, heads, -3), selected(f.history, channels, -2)
    ref_ssm, ref_conv = live_tensors(baseline)
    got_ssm, got_conv = live_tensors(candidate)
    compare("reference.verify.live_ssm", f.initial, ref_ssm, mismatches)
    compare("reference.verify.live_conv", f.history, ref_conv, mismatches)
    compare("candidate.verify.live_ssm", initial, got_ssm, mismatches)
    compare("candidate.verify.live_conv", history, got_conv, mismatches)

    ids, steps = (None, None) if disable_radix_cache else (f.track, f.track_steps)
    old_native.commit(baseline, f.live, f.last, ids, steps)
    compiled = commit.launch(
        candidate, f.live, f.last, f.track, f.track_steps,
        disable_radix_cache=disable_radix_cache,
    )
    compare("commit.ssm_pool", selected(ref_ssm, heads, -3), got_ssm, mismatches)
    compare("commit.conv_pool", selected(ref_conv, channels, -2), got_conv, mismatches)
    for label in LOGS:
        indices, axis = log_projections[label]
        compare(f"commit.{label}", selected(getattr(baseline, label), indices, axis),
                getattr(candidate, label), mismatches)

    valid_checkpoints = (
        (f.live >= 0) & (f.last >= 0) & (f.last < 4)
        & (f.track >= 0) & (f.track < f.initial.shape[1])
        & (f.track_steps >= 0) & (f.track_steps <= f.last)
    )
    slots = f.track[valid_checkpoints].long()
    assert slots.numel() > 0, "test must supply at least one valid checkpoint"
    checkpoint_changes = {}
    compare("ssm", initial.index_select(1, slots), got_ssm.index_select(1, slots), checkpoint_changes)
    compare("conv", history.index_select(1, slots), got_conv.index_select(1, slots), checkpoint_changes)
    if disable_radix_cache and checkpoint_changes:
        mismatches["radix_off.checkpoint_write"] = checkpoint_changes
    elif not disable_radix_cache and set(checkpoint_changes) != {"ssm", "conv"}:
        mismatches["radix_on.checkpoint_write"] = "expected SSM and Conv checkpoints"

    return dict(
        batch=batch, layers=layers, value_heads=value_heads, seed=seed, padding=pad,
        index_bits=64 if i64 else 32, return_raw_b=return_raw_b,
        acceptance=mode, disable_radix_cache=disable_radix_cache,
        requested_checkpoints=slots.numel(), checkpoint_written=bool(checkpoint_changes),
        commit_kernel_hash=compiled.hash, passed=not mismatches, mismatches=mismatches,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value-heads", type=int, choices=(16, 24), default=24)
    parser.add_argument("--verify-reference", type=Path,
                        help="Use a frozen standalone verify.py as the reference")
    args = parser.parse_args()
    verify_reference = run_path(str(args.verify_reference))["launch"] if args.verify_reference else None
    assert torch.cuda.is_available()
    cases = CASES + QWEN4_BOUNDARY_CASES if args.value_heads == 16 else CASES
    variants = [(case, disabled, True) for case in cases for disabled in (True, False)]
    if args.value_heads == 16:
        variants.append((COMPACT_FRONT_CASE, False, False))
    results = []
    for case, disabled, return_raw_b in variants:
        record = run_case(case, disabled, args.value_heads, verify_reference, return_raw_b=return_raw_b)
        print(json.dumps(record), flush=True)
        results.append(record)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    if not all(record["passed"] for record in results):
        raise SystemExit("Log4 chain bitwise verification failed")


if __name__ == "__main__":
    main()
