"""Audit raw paired rank samples and plot full-sweep results."""

import argparse
import gzip
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

NAMES = (
    "i.port",
    "i.hip",
    "i.final",
    "i.split",
    "i.stack",
    "f.hip",
    "f.final",
    "f.split",
    "f.stack",
)
COLORS = dict(
    port="#8845a8", hip="#3167a3", final="#008363", split="#b76515", stack="#5a6066"
)
LABELS = dict(
    port="gfx936 Gluon dispatch on gfx938",
    hip="native HIP fused",
    final="gfx938 Gluon fused",
    split="HIP AR+Norm, then LightOp",
    stack="SGLang AR, Norm, LightOp",
)
POINTS = [1, 8, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096, 6553, 6554, 8192]



def open_timing(path):
    """Read the CSV written by the benchmark or its archived gzip copy."""
    if path.is_file():
        return path.open(newline="")
    return gzip.open(path.with_suffix(".csv.gz"), "rt", newline="")


def read_runs(root, ms, rounds):
    index = {m: i for i, m in enumerate(ms)}
    methods = {n: i for i, n in enumerate(NAMES)}
    all_times = []
    routes = {}
    for rank in (0, 1):
        samples = np.full((len(ms), len(NAMES), rounds), np.nan)
        count = 0
        with open_timing(root / f"timing-{rank}.csv") as fd:
            for row in csv.DictReader(fd):
                m, n, rnd = int(row["M"]), row["method"], int(row["round"])
                i, j = index[m], methods[n]
                assert 0 <= rnd < rounds and np.isnan(samples[i, j, rnd])
                duration = float(row["us"])
                assert np.isfinite(duration) and duration > 0
                samples[i, j, rnd] = duration
                assert routes.setdefault((m, n), row["route"]) == row["route"]
                count += 1
        assert count == samples.size and np.isfinite(samples).all(), (
            count,
            samples.size,
        )
        all_times.append(samples)
    med = np.median(np.maximum(*all_times), axis=-1)
    return {name: med[:, i] for i, name in enumerate(NAMES)}, routes


def summarize(root, ms, times, routes):
    arr = np.asarray(ms)
    vals = {}
    for low, high in (
        (1, 64),
        (65, 256),
        (257, 1024),
        (1025, 2048),
        (2049, 8192),
        (1, 8192),
    ):
        mask = (arr >= low) & (arr <= high)
        if not mask.any():
            continue
        by_method = {}
        for name in NAMES:
            if not name.endswith(".final"):
                ratio = times[name][mask] / times[name[0] + ".final"][mask]
                by_method[name] = dict(
                    gmean=float(np.exp(np.mean(np.log(ratio)))),
                    wins=int((ratio > 1).sum()),
                    n=len(ratio),
                    p05=float(np.percentile(ratio, 5)),
                    p95=float(np.percentile(ratio, 95)),
                )
        vals[f"{low}-{high}"] = by_method
    checks = {}
    for rank in (0, 1):
        counts = Counter()
        mismatches = Counter()
        with (root / f"check-{rank}.csv").open() as fd:
            for row in csv.DictReader(fd):
                name = row["method"]
                counts[name] += 1
                found = [int(row[k]) for k in ("q", "scale", "residual")]
                for key, value in zip(("q", "scale", "residual"), found):
                    if value:
                        mismatches[name + "/" + key] += 1
                        assert name.endswith(".stack") and key != "residual"
        checks[rank] = dict(sizes=dict(counts), changed_shapes=dict(mismatches))
    segments = {}
    for name in ("i.stack", "f.stack"):
        segs = []
        for m in ms:
            route = routes[m, name]
            if segs and segs[-1][2] == route and segs[-1][1] + 1 == m:
                segs[-1][1] = m
            else:
                segs.append([m, m, route])
        segments[name] = segs
    with (root / "by-m.csv").open("w", newline="") as fd:
        w = csv.writer(fd)
        w.writerow(["M", *NAMES])
        for i, m in enumerate(ms):
            w.writerow([m, *[f"{times[n][i]:.5f}" for n in NAMES]])
    points = {
        m: {n: round(float(times[n][ms.index(m)]), 3) for n in NAMES}
        for m in POINTS
        if m in ms
    }
    res = dict(bands=vals, points=points, graph_checks=checks, stack_transport=segments)
    (root / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def make_plots(root, ms, times):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, MaxNLocator

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    )
    x = np.array(ms)
    for speed in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), layout="constrained")
        for row, (fp, label) in enumerate((("i", "INT8"), ("f", "FP8 E4M3FN"))):
            for col, limit in enumerate((256, 8192)):
                ax = axes[row, col]
                mask = x <= limit
                for name in (
                    n
                    for n in NAMES
                    if n.startswith(fp + ".") and not (speed and n.endswith(".final"))
                ):
                    key = name.split(".")[1]
                    y = times[name]
                    if speed:
                        y = y / times[fp + ".final"]
                    xx, yy = x[mask], y[mask]
                    if col:
                        # Each raw point is retained in the plot. The line summarizes a 32-row bucket.
                        ax.scatter(
                            xx,
                            yy,
                            s=1,
                            color=COLORS[key],
                            alpha=0.10,
                            rasterized=True,
                            linewidths=0,
                        )
                        xs = [np.median(xx[k : k + 32]) for k in range(0, len(xx), 32)]
                        ys = [np.median(yy[k : k + 32]) for k in range(0, len(xx), 32)]
                        ax.plot(xs, ys, color=COLORS[key], lw=1.8, label=LABELS[key])
                    else:
                        ax.plot(xx, yy, color=COLORS[key], lw=1.15, label=LABELS[key])
                if speed:
                    ax.axhline(1.0, ls="--", lw=0.8, color="#303030")
                if col and not speed:
                    ax.set_ylim(bottom=0)
                if col:
                    # Keep the axes legible when an isolated replay has an outlier.
                    all_values = np.concatenate(
                        [
                            (times[n] / times[fp + ".final"] if speed else times[n])
                            for n in NAMES
                            if n.startswith(fp + ".")
                        ]
                    )
                    q = np.quantile(all_values, 0.998)
                    if all_values.max() > 1.35 * q:
                        ax.set_ylim(top=q * 1.12)
                ax.set_xlim(1, limit)
                ax.set_title(
                    f"{label}  |  M = 1-{limit}", loc="left", fontweight="bold"
                )
                ax.set_ylabel(
                    "Baseline / gfx938 Gluon (x)"
                    if speed
                    else "Graph latency per call (us)"
                )
                ax.set_xlabel("Token rows (M)")
                ax.grid(axis="y", alpha=0.19)
                if row == 0 and col == 0:
                    ax.legend(frameon=False, fontsize=8, loc="best")
        title = (
            "Speedup of gfx938 Gluon"
            if speed
            else "TP2 AllReduce + Gemma RMSNorm + per-token quantization"
        )
        fig.suptitle(
            f"{title}\ngfx938  |  H=5120  |  two ranks  |  median of 9 paired rounds",
            fontsize=15,
        )
        stem = "speedup" if speed else "latency"
        for ext in ("png", "svg"):
            fig.savefig(root / f"{stem}.{ext}", dpi=168)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--rounds", type=int, default=9)
    args = p.parse_args()
    ms = list(range(1, 8193))
    times, routes = read_runs(args.path, ms, args.rounds)
    result = summarize(args.path, ms, times, routes)
    make_plots(args.path, ms, times)
    print("AUDITED", len(ms), len(NAMES), args.rounds, "per rank")
