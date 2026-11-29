"""Read back the published VERIFY4 measurements. Requires only Python 3.8+."""
import csv
import gzip
import json
import math
import statistics
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / "run"
CANDIDATE = "own_hip_inv_beta"


def load(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_timings(summary):
    scan = load("bs1_48.json")
    records = scan["records"]
    batches = list(range(1, 49))
    arms = scan["arms"]
    check(len(set(arms)) == len(arms) == 8, "expected eight comparison arms")
    check([r["batch"] for r in records] == batches, "incomplete raw batch sweep")
    check((scan["rounds"], scan["repeats"], scan["inner"]) == (7, 5, 3), "graph timing settings")
    with (RUN / "chain_bs1_48.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    check([int(r["batch"]) for r in table] == batches, "incomplete CSV batch sweep")
    medians = {arm: [] for arm in arms}
    for record, row in zip(records, table):
        batch = record["batch"]
        chain = record["results"]["chain"]
        check(set(chain) == set(arms), f"BS{batch} arm list")
        for arm, data in chain.items():
            label = f"BS{batch} {arm}"
            samples = data["samples_us"]
            check(len(samples) == 7 and all(math.isfinite(t) and t > 0 for t in samples), label + " samples")
            median = statistics.median(samples)
            check(median == data["median_us"], label + " raw median")
            check(round(median, 4) == float(row[arm + "_us"]), label + " CSV")
            if str(batch) in summary["scan"]:
                check(round(median, 3) == summary["scan"][str(batch)][arm], label + " summary")
            medians[arm].append(median)
    own = [arm for arm in arms if arm.startswith("own_hip")]
    best = min(own, key=lambda arm: statistics.geometric_mean(medians[arm]))
    check(best == summary["best_fixed_own"] == CANDIDATE, "best fixed HIP arm")
    for pair, saved in summary["comparisons"].items():
        base, variant = pair.split(" -> ")
        ratios = [a / b for a, b in zip(medians[variant], medians[base])]
        check(saved["points"] == len(ratios) and saved["wins"] == sum(r < 1 for r in ratios), pair + " wins")
        for key, ratio in (("geometric_mean", statistics.geometric_mean(ratios)),
                           ("min", max(ratios)), ("max", min(ratios))):
            field = key + ("_latency_reduction_pct" if key == "geometric_mean" else "_reduction_pct")
            check(math.isclose(saved[field], 100 * (1 - ratio), abs_tol=1e-10), pair + " " + field)
    print("Timing: 48 batches x 8 arms x 7 samples verified against CSV and summary")


def check_bits(data, label):
    check(data["elements"] > 0 and data["unequal_bits"] == 0 and data["max_abs"] == 0, label)


def check_outputs(summary):
    for name, batches, seeds in (("final_check", (1, 7, 16, 31, 32, 48), (37, 53)),
                                 ("padded", (7, 32), (53,))):
        report = load(name + ".json")
        records = report["records"]
        expected = [(b, s) for b in batches for s in seeds]
        check(sorted((r["batch"], r["seed"]) for r in records) == expected, name + " fixtures")
        check(report["pad_last"] == (name == "padded"), name + " padding mode")
        for r in records:
            label = f"{name} BS{r['batch']} seed {r['seed']}"
            if report["pad_last"]:
                check(r["live"][-1] == r["scratch"][-1] == -1, label + " padding slot")
            result = r["results"][CANDIDATE]
            check(result["all_bits"] and result["inactive_scratch_intact"], label + " candidate scratch")
            check(result["qkv_contiguous"] == [True] * 3, label + " dense QKV")
            for key in ("q", "k", "v", "z", "b", "a"):
                check_bits(result["front"][key], label + " " + key)
            for key in ("conv_history", "conv_windows", "live_ssm"):
                check_bits(result[key], label + " " + key)
            for key in ("snapshot", "output"):
                check(len(result[key]) == 4, label + " " + key)
                for step, data in enumerate(result[key]):
                    check_bits(data, f"{label} {key} step {step}")
        totals = summary[name][CANDIDATE]
        check(totals["cases"] == totals["all_bits"] == len(expected), name + " summary")
    commit = load("commit_roundtrip.json")
    check(commit["passed"] and commit["candidate"] == CANDIDATE and len(commit["rounds"]) == 2, "scatter result")
    for row in commit["rounds"]:
        label = f"scatter round {row['round']}"
        check(row["all_bits"] and set(row["accepted_step_zero_based"]) == set(range(4)), label + " accept")
        for state in ("committed_conv", "committed_ssm"):
            check_bits(row["checks"][state], label + " " + state)
        for side in ("reference_commit", "candidate_commit"):
            for state in ("conv_vs_torch", "ssm_vs_torch"):
                check_bits(row["checks"][side][state], label + " " + side + " " + state)
    gates = load("check_gate_weights.json")
    check((gates["layers"], gates["ranks"]) == (48, 2) and CANDIDATE in gates["arms"], "gate coverage")
    check(not gates["mismatches"] and summary["real_weight_mismatches"] == 0, "gate weight differences")
    print("Correctness: 12 ordinary and 2 padded cases, 2 commits, 48 layers x 2 gate shards verified")


def check_traces():
    profile = load("profile32/profile-summary.json")
    counts = {"aiter_hip_packed": 7, "aiter_hip_dense": 3, "own_hip_dense": 2, CANDIDATE: 2}
    check(profile["batch"] == 32 and set(profile["arms"]) == set(counts), "trace arm coverage")
    for arm, count in counts.items():
        entry = profile["arms"][arm]
        with gzip.open(RUN / "profile32" / f"bs32-{arm}.trace.json.gz", "rt", encoding="utf-8") as stream:
            events = json.load(stream)["traceEvents"]
        kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
        check(len(entry["kernels"]) == entry["gpu_kernel_count"] == len(kernels) == count, arm + " kernel count")
        scopes = {e["name"]: e for e in events if e.get("cat") == "user_annotation" and e["ph"] == "X"}
        launches = {e["args"]["correlation"]: e for e in events
                    if e.get("cat") in ("cuda_runtime", "hip_runtime", "cuda_driver")
                    and "correlation" in e.get("args", {})}
        for kernel, saved in zip(kernels, entry["kernels"]):
            correlation = kernel["args"]["correlation"]
            check((correlation, kernel["name"], kernel["dur"]) ==
                  (saved["correlation"], saved["name"], saved["duration_us"]), arm + " kernel record")
            launch = launches[correlation]
            scope = scopes[f"gdn/{arm}/{saved['stage']}"]
            check((launch["pid"], launch["tid"]) == (scope["pid"], scope["tid"]) and
                  scope["ts"] <= launch["ts"] <= scope["ts"] + scope["dur"], arm + " host correlation")
    print("BS32 traces: 7 / 3 / 2 / 2 kernels verified with names, durations and host correlations")


if __name__ == "__main__":
    summary = load("summary.json")
    check_timings(summary)
    check_outputs(summary)
    check_traces()
