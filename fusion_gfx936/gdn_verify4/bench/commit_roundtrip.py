#!/usr/bin/env python3
"""Two-round VERIFY4 test through real SGLang accept + checkpoint scatter."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import scatter_mamba_states_after_mtp_verify

import run


def commit(c, accepted, with_track):
    ref_history, ref_ssm = c.history.clone(), c.initial.clone()
    live, mids, steps = c.live.long(), c.mids.long(), accepted.long()
    ref_history[live] = c.conv_window[mids, steps]
    ref_ssm[live] = c.snapshot[mids, steps]
    track_ids = track_steps = None
    if with_track:
        # Use four otherwise unassigned persistent slots as radix checkpoints.
        # Pick only requests with an earlier valid checkpoint than their accepted step.
        inactive = torch.ones(c.slots, dtype=torch.bool, device="cuda")
        inactive[live] = False
        spare = torch.arange(c.slots, device="cuda", dtype=torch.long)[inactive]
        rows = (steps > 0).nonzero().flatten()[:len(spare)]
        track_ids, track_steps = torch.full_like(c.live, -1), torch.full_like(accepted, -1)
        track_ids[rows] = spare[:len(rows)].int()
        track_steps[rows] = accepted[rows] - 1
        destination, source, offset = track_ids[rows].long(), mids[rows], track_steps[rows].long()
        ref_history[destination] = c.conv_window[source, offset]
        ref_ssm[destination] = c.snapshot[source, offset]
    pool = SimpleNamespace(
        temporal=c.initial.unsqueeze(0), intermediate_ssm=c.snapshot.unsqueeze(0),
        conv=[c.history.unsqueeze(0)], intermediate_conv_window=[c.conv_window.unsqueeze(0)],
    )
    scatter_mamba_states_after_mtp_verify(pool, c.live, accepted, track_ids, track_steps, src_indices_raw=c.mids)
    return {"conv_vs_torch":run.diff(ref_history, c.history), "ssm_vs_torch":run.diff(ref_ssm, c.initial),
            "track_ids":track_ids.tolist() if with_track else None,
            "track_steps":track_steps.tolist() if with_track else None}


def good(node):
    if isinstance(node, dict):
        if "unequal_bits" in node:
            return node["unequal_bits"] == 0
        return all(good(value) for value in node.values())
    if isinstance(node, list):
        return all(good(value) for value in node)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=53)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate", default="own_hip_inv_beta")
    a = p.parse_args()
    baseline = "aiter_triton_packed"
    reference, candidate = [run.fixture(8, a.seed) for _ in range(2)]
    original_live, original_mids = reference.live.clone(), reference.mids.clone()
    permutation = torch.tensor([3, 5, 0, 7, 2, 6, 1, 4], device="cuda")
    accepted = torch.tensor([2, 0, 3, 1, 0, 3, 1, 2], dtype=torch.int32, device="cuda")
    torch.manual_seed(a.seed + 10009)
    x2, y2 = run.tensor(reference.x.shape), run.tensor(reference.y.shape)
    for c in (reference, candidate):
        run.reset(c)
    result = {"seed":a.seed, "batch":8, "ref":baseline, "candidate":a.candidate,
              "second_round_batch_order":permutation.tolist(), "rounds":[]}
    for i in range(2):
        if i:
            accepted = accepted[permutation].roll(1)
            for c in (reference, candidate):
                # Reuse the committed live state; allocate this round's independent inputs
                # in reordered batch position and remap temporary scratch rows.
                c.live = original_live[permutation]
                c.mids = original_mids.roll(2)
                c.x = x2.view(8, run.T, -1)[permutation].reshape_as(x2)
                c.y = y2.view(8, run.T, -1)[permutation].reshape_as(y2)
                c.conv_window.fill_(-7)
                c.snapshot.fill_(-9)
        state_before = [c.initial.clone() for c in (reference, candidate)]
        reference_y, candidate_y = run.full(reference, baseline), run.full(candidate, a.candidate)
        checks = {
            "y_each_step":run.steps_diff(reference, reference_y, candidate_y),
            "candidate_ssm_each_step":[run.diff(reference.snapshot[:,t], candidate.snapshot[:,t]) for t in range(run.T)],
            "conv_windows":run.diff(reference.conv_window, candidate.conv_window),
            "ssm_reference_before_commit":run.diff(state_before[0], reference.initial),
            "ssm_candidate_before_commit":run.diff(state_before[1], candidate.initial),
            "reference_commit":commit(reference, accepted, with_track=True),
            "candidate_commit":commit(candidate, accepted, with_track=True),
            "committed_conv":run.diff(reference.history, candidate.history),
            "committed_ssm":run.diff(reference.initial, candidate.initial),
        }
        row = {"round":i+1, "live":reference.live.tolist(), "scratch":reference.mids.tolist(),
               "accepted_step_zero_based":accepted.tolist(), "checks":checks, "all_bits":good(checks)}
        print("COMMIT", i+1, row["all_bits"], flush=True)
        result["rounds"].append(row)
    result["passed"] = all(r["all_bits"] for r in result["rounds"])
    run.save(a.output, result)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

