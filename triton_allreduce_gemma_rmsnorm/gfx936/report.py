"""Aggregate two-rank HIP Graph timings and draw comparison figures."""
import argparse
import gzip
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

METHODS = ("hip_fused", "gluon16_fused", "gluon_tuned", "aiter_model", "hip_norm_quant")
LABELS = {
    "hip_fused": "HIP exact",
    "gluon_tuned": "Gluon tuned",
    "gluon16_fused": "Gluon 16-wave fused INT8",
    "aiter_model": "SGLang AR (AITER IPC / RCCL) + Gemma + INT8",
    "hip_norm_quant": "HIP fused AR + Gemma, then INT8 quant",
}
COLORS = dict(zip(METHODS, ("#226091", "#758398", "#00785a", "#8952a8", "#bf6419")))
BASELINE = "aiter_model"



def open_timing(path):
    """Read the CSV written by the benchmark or its archived gzip copy."""
    if path.is_file():
        return path.open(newline="")
    return gzip.open(path.with_suffix(".csv.gz"), "rt", newline="")


def aggregate(outdir):
    paired = {}
    routes = {}
    for rank in range(2):
        with open_timing(outdir / f"timing-rank{rank}.csv") as source:
            for row in csv.DictReader(source):
                rows = int(row["M"])
                key = (rows,row["method"],int(row["round"]))
                value = float(row["us"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError((rows,rank,key,value))
                if row["method"] == BASELINE:
                    route = row["ar_route"]
                    assert route in ("aiter_ipc", "rccl")
                    assert routes.setdefault(rows,route) == route
                samples = paired.setdefault(key,[None,None])
                assert samples[rank] is None, (rank,key)
                samples[rank] = value
    cells = defaultdict(list)
    for (rows,method,trial), samples in paired.items():
        assert None not in samples, (rows,method,trial,samples)
        cells[rows,method].append(max(samples))
    assert len(cells) == 8192*len(METHODS), len(cells)
    table = []
    for rows in range(1,8193):
        latencies = {}
        for method in METHODS:
            tests = cells[rows,method]
            assert len(tests)==9, (rows,method,len(tests))
            latencies[method] = median(tests)
        table.append(latencies)
    assert len(routes) == len(table)
    return table, routes


def output_stats(outdir, table, routes):
    fmt = lambda x: round(x,5)
    base = [item[BASELINE] for item in table]
    stats = {}
    windows = ((1,8),(9,80),(1,64),(65,80),(81,96),(81,128),(129,160),(161,256),(257,512),(1,512),(513,640),(641,1024),(1025,2048),(1,2048),(2049,8192),(1,8192))
    for first,last in windows:
        span = table[first-1:last]
        race = Counter(min(row,key=row.get) for row in span)
        stats[f"{first}-{last}"] = {
            "rows": len(span),
            "old_over_new": fmt(geometric_mean(row["gluon16_fused"]/row["gluon_tuned"] for row in span)),
            "hip_over_new": fmt(geometric_mean(row["hip_fused"]/row["gluon_tuned"] for row in span)),
            "wins_vs_old": sum(row["gluon_tuned"]<row["gluon16_fused"] for row in span),
            "wins_fastest": {method: race[method] for method in METHODS},
            "gmean_vs_aiter": {m:fmt(geometric_mean(row[BASELINE]/row[m] for row in span)) for m in METHODS},
            "gmean_vs_hip_fused": {m:fmt(geometric_mean(row["hip_fused"]/row[m] for row in span)) for m in METHODS},
        }
    samples = (1,8,16,32,64,65,80,81,96,128,160,256,257,512,513,640,641,1024,2048,2049,4096,6553,6554,8192)
    stats["points_us"] = {m:{k:fmt(v) for k,v in table[m-1].items()} for m in samples}
    precision = defaultdict(lambda: dict(q_diff_sum=0,scale_diff_sum=0,residual_diff_sum=0,q_abs_max=0,cases=0))
    for rank in range(2):
        with (outdir / f"checks-rank{rank}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                stat = precision[row["method"]]
                for key in ("q_diff","scale_diff","residual_diff"):
                    stat[key+"_sum"] += int(row[key])
                stat["q_abs_max"] = max(stat["q_abs_max"],int(row["q_abs_max"]))
                stat["cases"] += 1
    stats["precision_vs_hip"] = dict(precision)
    stats["ar_routes"] = {name: {"count": sum(r==name for r in routes.values()),
                                 "first_M":min(m for m,r in routes.items() if r==name),
                                 "last_M":max(m for m,r in routes.items() if r==name)}
                          for name in sorted(set(routes.values()))}
    (outdir / "summary.json").write_text(json.dumps(stats,indent=2) + "\n", encoding="utf-8")
    with (outdir / "by-m.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("M","sglang_ar_route",*(k+"_us" for k in METHODS),*(k+"_vs_aiter" for k in METHODS),"old_over_new","hip_over_new"))
        for m,row in enumerate(table,1):
            writer.writerow((m,routes[m],*(row[n] for n in METHODS),*(base[m-1]/row[n] for n in METHODS),row["gluon16_fused"]/row["gluon_tuned"],row["hip_fused"]/row["gluon_tuned"]))
    print(json.dumps(stats,indent=2))
    print("confirmed complete 8,192 shapes, five methods and nine rounds for both ranks")


def figures(outdir, table, routes):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    x=np.arange(1,len(table)+1)
    y={k:np.array([row[k] for row in table]) for k in METHODS}
    order=("aiter_model","hip_norm_quant","gluon16_fused","hip_fused","gluon_tuned")
    for kind,title in (("latency","Latency of five TP2 INT8 paths"),("speedup","Speedup of tuned Gluon over each baseline")):
        fig,(left,right)=plt.subplots(1,2,figsize=(13.5,5.8),gridspec_kw={"width_ratios":(1,1.5)})
        for ax,high in ((left,256),(right,8192)):
            ax.set_title("M = 1 to 256" if high==256 else "M = 1 to 8192")
            ax.set_xlabel("M (token rows per rank)")
            ax.set_ylabel("Latency per call (microseconds)" if kind=="latency" else "Baseline latency / tuned Gluon latency")
            if kind=="latency" and high==8192: ax.set_yscale("log")
            if kind=="speedup":ax.axhline(1,color="#222",lw=.8,ls=":")
            for k in order:
                if k=="gluon_tuned" and kind=="speedup": continue
                data=y[k] if kind=="latency" else y[k]/y["gluon_tuned"]
                ax.plot(x[:high],data[:high],color=COLORS[k],label=LABELS[k],lw=1.35 if k=="gluon_tuned" else .95,
                        ls="--" if k in ("gluon16_fused","aiter_model") else "-")
            ax.set_xlim(1,high)
            ax.grid(alpha=.20)
            if high==8192:
                for boundary,label in [(2049,"original kernel"),(6554,"SGLang to RCCL")]:
                    ax.axvline(boundary,ls=":",lw=.85,color="#657080")
                    ax.text(boundary+85,.04,label,transform=ax.get_xaxis_transform(),fontsize=8,color="#414855")
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.legend(*left.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False,fontsize=9)
        fig.text(.5,.02,"BW47 gfx936 | TP2 | width 5120 | 1500 / 1800 MHz | 9 paired HIP Graph rounds per M",
                 ha="center",fontsize=9,color="#586370")
        fig.tight_layout(rect=(0,.18,1,.94))
        for ext in ("png","svg"): fig.savefig(outdir/f"{kind}.{ext}",dpi=175)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("outdir",type=Path)
    p.add_argument("--data-only",action="store_true")
    args=p.parse_args()
    table, routes = aggregate(args.outdir)
    output_stats(args.outdir,table,routes)
    if not args.data_only:
        figures(args.outdir,table,routes)


if __name__=="__main__":
    main()
