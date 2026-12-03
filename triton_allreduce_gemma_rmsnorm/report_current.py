"""Validate paired-rank samples and plot the current TP2 Gluon benchmark."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median


MODES = ("bf16", "int8", "int8_dual", "fp8", "fp8_dual")
MODE_LABELS = {
    "bf16": "BF16 norm",
    "int8": "INT8 quant",
    "int8_dual": "INT8 quant + BF16 norm",
    "fp8": "FP8 E4M3FN quant",
    "fp8_dual": "FP8 E4M3FN quant + BF16 norm",
}
IMPLEMENTATIONS = ("gluon", "aiter", "original")
COLORS = {"gluon": "#007d69", "aiter": "#b35915", "original": "#295e9b"}
POINTS = (1, 4, 11, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
BANDS = ((1, 64), (1, 256), (257, 2048), (2049, 8192), (1, 8192))
TIMING_COLUMNS = ("M", "method", "route", "round", "calls", "rank0_us", "rank1_us")
BENCHMARK_INPUTS = ("timing.csv", "metadata.jsonl", "checks.jsonl")


def input_path(root, name):
    path = root / name
    return path if path.is_file() else root / f"{name}.gz"


def open_input(root, name):
    path = input_path(root, name)
    if path.suffix != ".gz":
        return path.open(newline="", encoding="utf-8")
    return gzip.open(path, "rt", newline="", encoding="utf-8")


def input_sha256(root, name):
    digest = hashlib.sha256()
    with input_path(root, name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_lf_sha256(path, executed_hash):
    data = path.read_bytes()
    lf_data = data.replace(b"\r\n", b"\n")
    variants = (data, lf_data, lf_data.replace(b"\n", b"\r\n"))
    if executed_hash not in {hashlib.sha256(variant).hexdigest() for variant in variants}:
        raise ValueError(f"published source differs from executed file {path.name}")
    return hashlib.sha256(lf_data).hexdigest()


def read_metadata(root):
    with open_input(root, "metadata.jsonl") as source:
        runs = [json.loads(line) for line in source if line.strip()]
    if not runs:
        raise ValueError("metadata.jsonl is empty")
    reference = runs[0]
    for setting in (
        "arch", "devices", "modes", "rounds", "seed", "model", "weight_key", "torch",
        "hip", "aiter", "lightop", "triton", "aiter_transport", "aiter_ar_limit",
        "aiter_max_mib", "ar_backend", "calls", "source_sha256", "benchmark_sha256",
        "aiter_fused_limit_bytes",
    ):
        if any(run.get(setting) != reference.get(setting) for run in runs):
            raise ValueError(f"benchmark runs disagree on {setting}")
    modes = reference["modes"]
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError(f"invalid benchmark modes: {modes}")
    return reference


def read_timings(root, first, last, modes, rounds):
    required = {f"{impl}_{mode}" for mode in modes for impl in ("gluon", "original")}
    optional = {f"aiter_{mode}" for mode in modes}
    finished = {}
    pending = defaultdict(dict)
    with open_input(root, "timing.csv") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != TIMING_COLUMNS:
            raise ValueError("invalid timing.csv header")
        for record in reader:
            m = int(record["M"])
            if not first <= m <= last:
                continue
            label = record["method"]
            iteration = int(record["round"])
            calls = int(record["calls"])
            if m in finished or calls < 1:
                raise ValueError(f"duplicate complete row or invalid Graph calls at M={m}")
            if label == "__complete__":
                samples = pending.pop(m)
                if iteration != rounds or not required <= samples.keys():
                    raise ValueError(f"incomplete benchmark at M={m}")
                if samples.keys() & optional and not optional <= samples.keys():
                    raise ValueError(f"inconsistent AITER availability across output modes at M={m}")
                result = {}
                for method, (route, sample_calls, times) in samples.items():
                    if set(times) != set(range(rounds)) or sample_calls != calls:
                        raise ValueError(f"incomplete samples at M={m}, {method}")
                    result[method] = (median(times.values()), route)
                finished[m] = result
                continue
            if label not in required | optional or not 0 <= iteration < rounds:
                raise ValueError(f"invalid method or round at M={m}: {label}, {iteration}")
            durations = (float(record["rank0_us"]), float(record["rank1_us"]))
            if any(not math.isfinite(value) or value <= 0 for value in durations):
                raise ValueError(f"invalid rank timing at M={m}, {label}")
            route, previous_calls, times = pending[m].setdefault(
                label, (record["route"], calls, {})
            )
            if not route or route != record["route"] or previous_calls != calls or iteration in times:
                raise ValueError(f"inconsistent or duplicate sample at M={m}, {label}")
            times[iteration] = max(durations)
    for m in range(first, last + 1):
        if m not in finished:
            raise ValueError(f"missing a complete set of measurements at M={m}")
    return {m: finished[m] for m in range(first, last + 1)}


def read_checks(root, table):
    summaries = {}
    with open_input(root, "checks.jsonl") as source:
        for line in source:
            check = json.loads(line)
            if check["M"] not in table:
                continue
            if len(check["rank_checks"]) != 2:
                raise ValueError(f"incorrect number of ranks in check at M={check['M']}")
            for rank in check["rank_checks"]:
                if rank.keys() != table[check["M"]].keys():
                    raise ValueError(f"numerical checks disagree with timed paths at M={check['M']}")
                for method, metrics in rank.items():
                    summary = summaries.setdefault(method, {"rank_checks": 0, "max": {}})
                    summary["rank_checks"] += 1
                    for metric, value in metrics.items():
                        if not math.isfinite(value) or value < 0:
                            raise ValueError(f"invalid {metric} for {method} at M={check['M']}")
                        summary["max"][metric] = max(summary["max"].get(metric, 0), value)
    return summaries


def provenance(args, meta):
    software = {
        name: (meta.get(name) or {}).get("version")
        for name in ("torch", "aiter", "lightop", "triton", "sglang")
    }
    software["hip"] = meta.get("hip")
    workspace_mib = meta.get("aiter_max_mib")
    workspace_bytes = workspace_mib << 20 if workspace_mib else None
    source_digests = {}
    for name in BENCHMARK_INPUTS:
        source_digests[input_path(args.input, name).name] = input_sha256(args.input, name)
    benchmark_sha = meta.get("benchmark_sha256")
    if benchmark_sha and args.benchmark_sha256 and benchmark_sha != args.benchmark_sha256:
        raise ValueError("--benchmark-sha256 disagrees with recorded benchmark script")
    benchmark_sha = benchmark_sha or args.benchmark_sha256
    source_root = Path(__file__).resolve().parent
    benchmark_path = source_root / "benchmark_current.py"
    benchmark_lf_sha = (
        verified_lf_sha256(benchmark_path, benchmark_sha)
        if benchmark_sha and benchmark_path.is_file() else None
    )
    raw_sources = meta.get("source_sha256", {})
    source_lf_sha256 = {}
    source_dir = source_root / "tp2_gemma_quant"
    for name, executed_hash in raw_sources.items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError(f"invalid kernel source name {name}")
        path = source_dir / name
        if not path.is_file():
            continue
        source_lf_sha256[name] = verified_lf_sha256(path, executed_hash)
    aiter_fused_limit = meta.get("aiter_fused_limit_bytes")
    if aiter_fused_limit and args.aiter_fused_limit_bytes and aiter_fused_limit != args.aiter_fused_limit_bytes:
        raise ValueError("--aiter-fused-limit-bytes disagrees with recorded AITER limit")
    return {
        "benchmark_sha256": benchmark_sha,
        "benchmark_lf_sha256": benchmark_lf_sha,
        "kernel_sources_sha256": raw_sources,
        "source_lf_sha256": source_lf_sha256,
        "raw_inputs_sha256": source_digests,
        "software_versions": {name: value for name, value in software.items() if value is not None},
        "devices": [
            {name: device[name] for name in ("arch", "name", "cu_count")}
            for device in meta.get("devices") or ()
        ],
        "seed": meta.get("seed"),
        "gemma_weight_key": meta.get("weight_key"),
        "timing": {
            "raw_csv_columns": TIMING_COLUMNS,
            "complete_marker": "__complete__",
            "sample": "HIP Graph event duration in microseconds divided by Graph calls",
            "aggregate": "median across paired rounds of max(rank0_us, rank1_us)",
            "graph_calls": dict(zip(("1-256", "257-1024", "1025-8192"), meta.get("calls") or ())),
        },
        "aiter": {
            "transport": meta.get("aiter_transport"),
            "workspace_bytes": workspace_bytes,
            "ordinary_ar_admission_setting_bytes": meta.get("aiter_ar_limit"),
            "fused_ar_norm_admission_limit_bytes": aiter_fused_limit or args.aiter_fused_limit_bytes,
            "fused_one_stage_threshold_bytes": 128 * 1024,
            "registered_input": False,
            "original_ar_policy": meta.get("ar_backend"),
        },
    }


def emit_summary(destination, table, meta, checks, source):
    methods = [
        f"{implementation}_{mode}"
        for mode in meta["modes"]
        for implementation in IMPLEMENTATIONS
    ]
    bands = {}
    coverage = {}
    points = {}
    with (destination / "by-m.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["M", *[f"{method}_{field}" for method in methods for field in ("us", "route")]])
        for m, row in table.items():
            writer.writerow([m, *[field for method in methods for field in row.get(method, ("", ""))]])
            if m in POINTS:
                points[m] = {method: round(duration, 4) for method, (duration, _) in row.items()}
    for method in methods:
        support = [(m, row[method][1]) for m, row in table.items() if method in row]
        coverage[method] = {
            "rows": len(support),
            "first": support[0][0] if support else None,
            "last": support[-1][0] if support else None,
            "routes": dict(Counter(route for _, route in support)),
        }
    for low, high in BANDS:
        span = {m: row for m, row in table.items() if low <= m <= high}
        ratio_stats = {}
        for method in methods:
            implementation, mode = method.split("_", 1)
            if implementation == "gluon":
                continue
            ratios = {
                m: row[method][0] / row[f"gluon_{mode}"][0]
                for m, row in span.items()
                if method in row
            }
            if ratios:
                minimum = min(ratios, key=ratios.__getitem__)
                maximum = max(ratios, key=ratios.__getitem__)
                ratio_stats[method] = {
                    "matched_rows": len(ratios),
                    "geomean_baseline_over_gluon": geometric_mean(ratios.values()),
                    "gluon_faster_rows": sum(ratio > 1 for ratio in ratios.values()),
                    "min": {"M": minimum, "ratio": ratios[minimum]},
                    "max": {"M": maximum, "ratio": ratios[maximum]},
                }
        bands[f"{low}-{high}"] = ratio_stats
    result = {
        "arch": meta["arch"],
        "modes": meta["modes"],
        "rounds": meta["rounds"],
        "M": [min(table), max(table)],
        "provenance": source,
        "coverage": coverage,
        "points_us": points,
        "bands": bands,
        "accuracy": checks,
    }
    (destination / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def draw_figures(destination, table, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    plt.rcParams.update({
        "axes.facecolor": "#fbfcfd", "axes.spines.right": False, "axes.spines.top": False,
        "font.size": 10, "figure.facecolor": "white",
    })
    modes = meta["modes"]
    views = (min(max(table), min(table) + 255), max(table))
    for speedup in (False, True):
        fig, axes = plt.subplots(
            len(modes), 2, figsize=(13, 2.55 * len(modes) + 0.8), layout="constrained", squeeze=False
        )
        for i, mode in enumerate(modes):
            labels = {
                "gluon": "Current Gluon",
                "aiter": "AITER fused AR + norm" + (" + LightOp quant" if mode != "bf16" else ""),
                "original": "Original AR + LightOp norm" + (" + quant" if mode != "bf16" else ""),
            }
            for j, limit in enumerate(views):
                ax = axes[i, j]
                ms = [m for m in table if m <= limit]
                for implementation in IMPLEMENTATIONS:
                    if speedup and implementation == "gluon":
                        continue
                    method = f"{implementation}_{mode}"
                    samples = []
                    for m in ms:
                        row = table[m]
                        if method not in row:
                            samples.append(math.nan)
                            continue
                        duration = row[method][0]
                        samples.append(duration / row[f"gluon_{mode}"][0] if speedup else duration)
                    if any(math.isfinite(value) for value in samples):
                        ax.plot(
                            ms, samples, lw=1.15 if not j else 0.9,
                            color=COLORS[implementation], label=labels[implementation],
                        )
                if speedup:
                    ax.axhline(1.0, color="#585e67", ls="--", lw=0.85)
                elif j:
                    ax.set_yscale("log")
                    ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.set_title(
                    f"{MODE_LABELS[mode]}  |  M = {ms[0]}–{ms[-1]}", loc="left", fontweight="bold"
                )
                padding = 0.5 if len(ms) == 1 else 0
                ax.set_xlim(ms[0] - padding, ms[-1] + padding)
                ax.set_ylabel("Baseline / Gluon (×)" if speedup else "Latency (µs)")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                ax.grid(axis="y", alpha=0.2)
                if j == 0 and ax.get_legend_handles_labels()[0]:
                    ax.legend(loc="best", frameon=False, fontsize=8)
                if i == len(modes) - 1:
                    ax.set_xlabel("Token rows (M)")
        heading = "Speedup of current Gluon" if speedup else "TP2 AllReduce + Gemma RMSNorm latency"
        fig.suptitle(
            f"{heading}\n{meta['arch']}  |  H = 5120  |  median of {meta['rounds']} paired-rank Graph rounds",
            fontsize=15,
        )
        fig.savefig(destination / ("speedup.png" if speedup else "latency.png"), dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory with timing CSV and benchmark metadata/checks")
    parser.add_argument("--output", type=Path, help="defaults to the input directory")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=8192)
    parser.add_argument("--benchmark-sha256", help="SHA-256 of the benchmark script used for the run")
    parser.add_argument("--aiter-fused-limit-bytes", type=int, help="fused AR + norm input cap of the tested AITER")
    parser.add_argument("--no-figures", action="store_true", help="write CSV and JSON without importing Matplotlib")
    args = parser.parse_args()
    if not 1 <= args.first <= args.last <= 8192:
        parser.error("require 1 <= first <= last <= 8192")
    if args.benchmark_sha256 is not None:
        args.benchmark_sha256 = args.benchmark_sha256.lower()
        if len(args.benchmark_sha256) != 64 or not set(args.benchmark_sha256) <= set("0123456789abcdef"):
            parser.error("--benchmark-sha256 must be a 64-character hexadecimal digest")
    if args.aiter_fused_limit_bytes is not None and args.aiter_fused_limit_bytes < 1:
        parser.error("--aiter-fused-limit-bytes must be positive")
    meta = read_metadata(args.input)
    table = read_timings(args.input, args.first, args.last, meta["modes"], meta["rounds"])
    checks = read_checks(args.input, table)
    destination = args.output if args.output is not None else args.input
    destination.mkdir(parents=True, exist_ok=True)
    emit_summary(destination, table, meta, checks, provenance(args, meta))
    if not args.no_figures:
        draw_figures(destination, table, meta)


if __name__ == "__main__":
    main()
