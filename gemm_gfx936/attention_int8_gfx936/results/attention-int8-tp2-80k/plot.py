"""Render the measured INT8 TP2 comparison with LightOP through M=81920."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from PIL import Image

LIMIT = 81920
ZOOM = 4096
NAMES = {8192: "in_proj_qkvz", 7168: "qkv_proj"}
BEST = "#BD4B21"
LIGHTOP = "#206488"
INK = "#182F40"
MUTED = "#516777"
GRID = "#DCE5EA"
BACKGROUND = "#FBFDFE"
HERE = Path(__file__).resolve().parent


def json_rows(path):
    with gzip.open(HERE / "raw" / path, "rt", encoding="utf-8") as stream:
        return {record["M"]: record for record in map(json.loads, stream)}


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid latency {value!r}")
    return value


def load_measured():
    held = {n: json_rows(f"holdout-N{n}.jsonl.gz") for n in NAMES}
    light = {n: json_rows(f"lightop-N{n}.jsonl.gz") for n in NAMES}
    result = {n: {} for n in NAMES}
    with gzip.open(HERE / "per-m.csv.gz", "rt", encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table):
            n, m = int(row["N"]), int(row["M"])
            if m in result[n]:
                raise ValueError(f"Duplicate shape {n}, {m}")
            best = positive(row["current_us"])
            if measured := held[n].get(m):
                if measured["errors"] or measured["weights"] < 2:
                    raise ValueError(f"An independent comparison failed for {n}, {m}")
                best = min(positive(t) for t in measured["us"].values())
            lightop = positive(row["lightop_us"]) if row["lightop_us"] else None
            if measured := light[n].get(m):
                if not measured["lightop_exact"]:
                    raise ValueError(f"LightOP verification failed for {n}, {m}")
                lightop = positive(measured["lightop_us"])
            result[n][m] = best, lightop
    for n, data in result.items():
        if set(data) != set(range(1, LIMIT+1)) or any(data[m][1] is None for m in range(1, ZOOM+1)):
            raise ValueError(f"Incomplete range for {n}")
        if data[LIMIT][1] is None:
            raise ValueError(f"Missing 80K LightOP anchor for {n}")
    return result


def chart(metric, data, destination):
    is_speedup = metric == "speedup"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0), facecolor=BACKGROUND,
                             gridspec_kw=dict(width_ratios=(2.55, 1)))
    title = "Speedup over LightOP" if is_speedup else "Attention GEMM latency"
    fig.text(.077, .932, title, fontsize=25, weight="bold", color=INK)
    fig.text(.078, .883, "Qwen3.8-27B  ·  INT8 TP2  ·  BW47 gfx936", fontsize=11.5, color=MUTED)
    ranges = ((LIMIT, [1,20480,40960,61440,81920]), (ZOOM, [1,1024,2048,3072,4096]))
    for col, (end, ticks) in enumerate(ranges):
        if is_speedup:
            all_values = [light/best for d in data.values() for m,(best,light) in d.items()
                          if m <= end and light is not None]
            ymin = .1 * math.floor(10*(min(min(all_values), 1)-.045))
            ymax = .1 * math.ceil(10*(max(max(all_values), 1)+.065))
        else:
            max_ms = max(max(best,light or 0)/1000 for d in data.values()
                         for m,(best,light) in d.items() if m <= end)
            ymin, ymax = 0, 1.08*max_ms
        for row, (n, name) in enumerate(NAMES.items()):
            a=axes[row,col]
            d=data[n]
            dense_m=range(1,min(end,ZOOM)+1)
            sparse_m=[m for m in sorted(d) if ZOOM<m<=end and d[m][1] is not None]
            if is_speedup:
                a.axhline(1, color="#8497A4", lw=.8, ls=(0,(3,3)), zorder=1)
                a.plot(dense_m,[d[m][1]/d[m][0] for m in dense_m], color=BEST, lw=1.48, zorder=3)
                a.scatter(sparse_m,[d[m][1]/d[m][0] for m in sparse_m], s=24,
                          color=BEST, edgecolors=BACKGROUND, lw=.35, zorder=4)
                a.yaxis.set_major_formatter(FuncFormatter(lambda v, _:f"{v:.1f}×"))
                if not col:
                    ratio=d[LIMIT][1]/d[LIMIT][0]
                    a.annotate(f"{ratio:.3f}×", (LIMIT,ratio), xytext=(-7,10),
                               textcoords="offset points", ha="right", color=BEST, fontsize=10,
                               weight="bold", zorder=6)
            else:
                a.plot(range(1,end+1),[d[m][0]/1000 for m in range(1,end+1)],
                       color=BEST,lw=1.58,zorder=3)
                a.plot(dense_m,[d[m][1]/1000 for m in dense_m],color=LIGHTOP,lw=1.28,zorder=3)
                a.scatter(sparse_m,[d[m][1]/1000 for m in sparse_m],s=24,
                          color=LIGHTOP,edgecolors=BACKGROUND,lw=.35,zorder=4)
            a.set_xlim(1,end)
            a.set_ylim(ymin,ymax)
            a.set_xticks(ticks)
            a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:,.0f}"))
            a.grid(color=GRID,lw=.65,zorder=0)
            a.set_axisbelow(True)
            a.tick_params(axis="both",colors=MUTED,labelsize=9.8,length=0,pad=6)
            for side in ("top","right"):
                a.spines[side].set_visible(False)
            for side in ("left","bottom"):
                a.spines[side].set_color("#A6B4BF")
            a.set_title(f"{name}  ·  N={n:,}" if not col else "M = 1–4,096 detail",
                        loc="left",fontsize=12.1,weight="bold",color=INK,pad=9)
            if not col:
                a.set_ylabel("LightOP / best" if is_speedup else "Latency (ms)", color=MUTED,labelpad=9)
            if row==1:
                a.set_xlabel("M (rows per rank)",color=MUTED,labelpad=8)
    if not is_speedup:
        handles=[Line2D([],[],color=BEST,lw=2,label="Best implementation"),
                 Line2D([],[],color=LIGHTOP,lw=1.5,marker="o",markersize=4,label="LightOP")]
        fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.071,.066),
                   ncol=2,frameon=False,fontsize=11,labelcolor=INK)
    fig.text(.078,.048,"LightOP is measured at every M through 4,096. Beyond 4,096, markers show measured shapes.",
             fontsize=9.6,color=MUTED)
    fig.subplots_adjust(left=.078,right=.969,bottom=.185,top=.804,hspace=.45,wspace=.24)
    fig.savefig(destination,dpi=175,facecolor=BACKGROUND)
    plt.close(fig)
    with Image.open(destination) as img:
        img.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "redrawn")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = load_measured()
    chart("latency", data, output / "latency.png")
    chart("speedup", data, output / "speedup.png")
    for n,d in data.items():
        best, lightop=d[LIMIT]
        print("SUMMARY",n,f"{best/1000:.6f}",f"{lightop/1000:.6f}",f"{lightop/best:.6f}",
              sum(light is not None for _,light in d.values()))


if __name__=="__main__":
    main()
