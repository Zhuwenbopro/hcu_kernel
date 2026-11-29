"""Measure gfx936 TP2 BF16 LM head on the caller's original row-major X."""
import argparse
import csv
import json
import math
import os
import random
import re
import statistics
from pathlib import Path

import torch

from . import K, N
from .direct_x import DirectXLMHead
from .native import launch_indexed
from .validate import ATOL, RTOL


MAX_M = 4096
BOUNDARIES = (
    1, 2, 3, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224,
    256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560,
    3072, 3584, 4096,
)
FIELDS = (
    "m", "arm", "route", "median_us", "min_us", "max_us", "stock_speedup",
    "x_row_stride", "w_bytes", "y_bytes", "error_ratio", "checked_elements",
    "correct", "samples_us", "status", "error",
)


def selected_shapes(args, parser):
    if args.m:
        try:
            sizes = {int(x) for x in args.m.split(",")}
        except ValueError:
            parser.error("--m expects comma-separated integers")
    elif args.preset == "small":
        sizes = set(range(1, 129))
    elif args.preset == "dense-4k":
        sizes = set(range(1, MAX_M + 1))
    else:
        sizes = {
            m + d
            for m in BOUNDARIES
            for d in ((0,) if args.preset == "smoke" else (-1, 0, 1))
            if 1 <= m + d <= MAX_M
        }
    if not sizes or min(sizes) < 1 or max(sizes) > MAX_M:
        parser.error(f"require 1 <= M <= {MAX_M}")
    sizes = sorted(m for m in sizes if args.start <= m <= args.end)
    if not sizes:
        parser.error("selected M interval is empty")
    return sizes


class AccuracyReference:
    """Compute target columns once for nested X[:M] and reuse the references."""

    def __init__(self, x, w_nk, mode):
        cols = set(range(0, N, 1237))
        for edge in (16, 32, 64, 128, 256, 512, 4096, N // 2, N):
            cols.update(range(max(0, edge - 2), min(N, edge + 2)))
        self.cols = torch.tensor(sorted(cols), dtype=torch.long, device=x.device)
        xf = x.float()
        self.sample = xf @ w_nk.index_select(0, self.cols).float().T
        self.full = None
        if mode == "full-small":
            small_x = xf[:128]
            self.full = torch.empty(
                (small_x.shape[0], N), device=x.device, dtype=torch.float32,
            )
            for first in range(0, N, 8192):
                last = min(first + 8192, N)
                self.full[:, first:last] = small_x @ w_nk[first:last].float().T

    def check(self, out):
        m = out.shape[0]
        if self.full is not None and m <= self.full.shape[0]:
            actual, expected = out.float(), self.full[:m]
        else:
            actual, expected = out.index_select(1, self.cols).float(), self.sample[:m]
        ratio = ((actual - expected).abs() / (ATOL + RTOL * expected.abs()))
        worst = ratio.nan_to_num(nan=float("inf")).max().item()
        return worst, expected.numel()


def read_shortlist(path, sizes):
    if path is None:
        return None
    choices = json.loads(path.read_text())
    if not isinstance(choices, dict):
        raise ValueError("shortlist must be a JSON object mapping each M to a list")
    selected = {}
    for m in sizes:
        names = choices.get(str(m))
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError(f"shortlist requires a valid route list for M={m}")
        if any(not name or name in {"stock", "direct", "raw"} for name in names):
            raise ValueError(f"shortlist M={m} must contain named raw routes only")
        selected[m] = tuple(dict.fromkeys(names))
    return selected


def roc_index(name):
    match = re.fullmatch(r"roc_index_([1-9][0-9]*)", name)
    if match is None:
        return None
    index = int(match[1])
    if index > 2**31 - 1:
        raise ValueError(f"rocBLAS solution index does not fit int32: {name}")
    return index


def route_names(arms, head, m, shortlist=None, fallback='torch_kn'):
    raw = head.raw_routes(m)
    explicit = (fallback, *shortlist[m], *arms) if shortlist is not None else arms
    names = tuple(dict.fromkeys(
        name
        for arm in ("stock", *explicit)
        for name in (raw if arm == "raw" else (arm,))
    ))
    valid = tuple(
        name for name in names
        if name in ("stock", "direct", "native_auto") or name in raw or roc_index(name) is not None
    )
    if shortlist is not None:
        missing = {fallback, *shortlist[m]}.difference(valid)
        if missing:
            raise ValueError(f"shortlist contains ineligible routes at M={m}: {sorted(missing)}")
    return valid


def call_arm(name, head, x, w_nk, w_kn, out, stream):
    if name == "stock":
        return torch.mm(x, w_nk.T, out=out)
    if name == "direct":
        return head(x, out=out)
    index = 0 if name == "native_auto" else roc_index(name)
    if index is not None:
        launch_indexed(index, x, w_kn, out, stream.cuda_stream)
        return out
    return head.run_raw(name, x, out=out)


def is_optional_roc_failure(name, exc):
    optional_columns = re.fullmatch(r"roc_(?:segments_[2-7]|tile_[a-z0-9_]+)", name)
    if roc_index(name) is None and optional_columns is None:
        return False
    message = str(exc)
    status = re.search(r"(?:rocBLAS solution \d+ for M=\d+ returned status|"
                       r"roc_(?:segments_\d+|tile_[a-z0-9_]+) columns \[\d+, \d+\) returned rocBLAS status) (\d+)$",
                       message)
    # DTK rocBLAS: not implemented, invalid size, invalid value.
    return status is not None and int(status[1]) in {2, 4, 11}


def measure(arms, calls, stream, options, rng, events):
    unsupported = {}
    for name in arms:
        try:
            calls[name]()
        except RuntimeError as exc:
            required = options.shortlist is not None and name == options.shortlist_fallback
            if required or not options.fail_soft_optional or not is_optional_roc_failure(name, exc):
                raise
            unsupported[name] = str(exc)
    stream.synchronize()
    arms = tuple(name for name in arms if name not in unsupported)
    used = calls
    graphs = {}
    if options.graph:
        for name in arms:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                calls[name]()
            graphs[name] = graph
        used = {name: graph.replay for name, graph in graphs.items()}
        for name in arms:
            used[name]()
        stream.synchronize()

    order = list(arms)
    rng.shuffle(order)
    for name in arms:
        if name not in events:
            events[name] = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(options.samples)
            ]
    for sample in range(options.samples):
        for name in order if sample % 2 == 0 else reversed(order):
            begin, end = events[name][sample]
            begin.record(stream)
            used[name]()
            end.record(stream)
    stream.synchronize()
    return {
        name: [1000 * b.elapsed_time(e) for b, e in events[name]]
        for name in arms
    }, unsupported


def group_winner(rows, noise_pct, stock_arm="stock"):
    stock = next(row for row in rows if row["arm"] == stock_arm)
    checked = [
        row for row in rows
        if row["arm"] not in {stock_arm, "stock"} and row["correct"] is True
    ]
    best = min(checked, key=lambda row: row["median_us"], default=stock)
    if stock["correct"] is not True or best["median_us"] >= stock["median_us"] * (1 - noise_pct / 100):
        return stock
    return best


@torch.no_grad()
def run(args, sizes):
    shortlist = read_shortlist(args.shortlist, sizes)
    fallback = args.shortlist_fallback if shortlist is not None else "torch_kn"
    selected_arms = args.arms if args.arms is not None else (() if shortlist is not None else ("torch_kn", "direct"))
    torch.cuda.set_device(0)
    torch.manual_seed(args.tensor_seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    w_nk = torch.empty((N, K), device=device, dtype=torch.bfloat16).normal_()
    w_kn = w_nk.T.contiguous()
    x = torch.empty((max(sizes), K), device=device, dtype=torch.bfloat16).normal_()
    y = torch.empty((max(sizes), N), device=device, dtype=torch.bfloat16)
    allocated_before_head = torch.cuda.memory_allocated(device)
    head = DirectXLMHead(w_kn)
    allocated_by_head = torch.cuda.memory_allocated(device) - allocated_before_head
    by_shape = {m: route_names(selected_arms, head, m, shortlist, fallback) for m in sizes}
    ref = None if args.check == "none" else AccuracyReference(x, w_nk, args.check)
    occupancy = torch.cuda.mem_get_info(device)
    weights = w_nk.numel() * w_nk.element_size()
    rng = random.Random(args.order_seed)
    order = sizes.copy()
    rng.shuffle(order)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    all_rows = []
    winners = {}
    kn_winners = {}
    events = {}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "k": K, "n": N, "shapes": sizes, "arm_list": selected_arms,
        "shortlist": str(args.shortlist) if args.shortlist is not None else None,
        "kn_fallback": fallback,
        "selected_arms_per_shape": by_shape if shortlist is not None else None,
        "timing": "graph_replay_hip_event" if args.graph else "hip_event",
        "weight_setup_and_allocation_timed": False,
        "torch_allocated_bytes_by_head_constructor": allocated_by_head,
        "samples_per_arm": args.samples, "order_seed": args.order_seed,
        "fail_soft_optional": args.fail_soft_optional,
        "tensor_seed": args.tensor_seed, "check": args.check,
        "noise_pct": args.noise_pct, "torch": torch.__version__,
        "hip": torch.version.hip, "device": str(props),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "logical_x_stride": list(x.stride()), "physical_stock_w_stride": list(w_nk.stride()),
        "physical_kn_w_stride": list(w_kn.stride()), "weight_bytes_per_layout": weights,
        "gpu_memory_free_total_bytes_after_setup": list(occupancy),
        "torch_allocated_bytes_after_setup": torch.cuda.memory_allocated(device),
        "torch_reserved_bytes_after_setup": torch.cuda.memory_reserved(device),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    with (args.output_dir / "raw.csv").open("w", newline="") as output, torch.cuda.stream(stream):
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for position, m in enumerate(order, 1):
            activation, out = x[:m], y[:m]
            arms = by_shape[m]
            if len(arms) == 1:
                raise RuntimeError(f"M={m}: selected arm list has no optimized route")
            calls = {
                name: lambda name=name: call_arm(name, head, activation, w_nk, w_kn, out, stream)
                for name in arms
            }
            samples, unsupported = measure(arms, calls, stream, args, rng, events)
            baseline = statistics.median(samples["stock"])
            rows = []
            for arm in arms:
                if arm in unsupported:
                    row = {
                        "m": m, "arm": arm, "route": arm, "status": "unsupported",
                        "error": unsupported[arm], "correct": None, "checked_elements": 0,
                        "x_row_stride": activation.stride(0), "w_bytes": weights,
                        "y_bytes": out.numel() * out.element_size(),
                    }
                    writer.writerow(row)
                    rows.append(row)
                    continue
                worst, compared, correct = None, 0, None
                if ref is not None:
                    out.fill_(float("nan"))
                    returned = calls[arm]()
                    if returned is not None and (
                        returned.shape != out.shape or returned.stride() != out.stride()
                        or returned.dtype != out.dtype or returned.data_ptr() != out.data_ptr()
                    ):
                        raise AssertionError(f"M={m} {arm} returned the wrong output contract")
                    worst, compared = ref.check(out)
                    correct = math.isfinite(worst) and worst <= 1.0
                values = samples[arm]
                median = statistics.median(values)
                row = {
                    "m": m, "arm": arm, "route": head.route(m) if arm == "direct" else arm,
                    "median_us": median, "min_us": min(values), "max_us": max(values),
                    "stock_speedup": baseline / median, "x_row_stride": activation.stride(0),
                    "w_bytes": weights, "y_bytes": out.numel() * out.element_size(),
                    "error_ratio": worst, "checked_elements": compared,
                    "correct": correct, "samples_us": json.dumps(values),
                    "status": "accuracy_failed" if correct is False else "measured",
                }
                writer.writerow(row)
                rows.append(row)
            all_rows.extend(rows)
            winner = group_winner(rows, args.noise_pct)
            winners[m] = winner["route"]
            if fallback in arms:
                kn_winners[m] = group_winner(rows, args.noise_pct, stock_arm=fallback)["route"]
            output.flush()
            if len(sizes) <= 128 or position % 32 == 0 or position == len(sizes):
                print(f"{position}/{len(sizes)} M={m} selected={winner['route']} "
                      f"stock={baseline:.2f} us selected={winner['median_us']:.2f} us", flush=True)

    with (args.output_dir / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(all_rows, key=lambda row: (row["m"], row["arm"])))
    (args.output_dir / "proposed_routes.json").write_text(
        json.dumps(dict(sorted(winners.items())), indent=2) + "\n",
    )
    if len(kn_winners) == len(sizes):
        (args.output_dir / "proposed_kn_routes.json").write_text(
            json.dumps(dict(sorted(kn_winners.items())), indent=2) + "\n",
        )
    failed = [(row["m"], row["arm"]) for row in all_rows if row["correct"] is False]
    if failed:
        print(f"{len(failed)} failed accuracy checks: {failed[:20]}", flush=True)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=("smoke", "anchors", "small", "dense-4k"), default="smoke")
    parser.add_argument("--m", help="Comma-separated M values overriding the preset")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=MAX_M)
    parser.add_argument("--arms", type=lambda value: tuple(value.split(",")),
                        help="Comma-separated arms; raw expands eligible routes, and stock is always included")
    parser.add_argument("--shortlist", type=Path,
                        help="JSON M-to-raw-routes map; always adds stock and selected KN fallback")
    parser.add_argument("--shortlist-fallback", choices=("torch_kn", "roc_segments_2"),
                        default="torch_kn", help="Required canonical KN arm added to shortlist")
    parser.add_argument("--fail-soft-optional", action="store_true",
                        help="Retain synchronous unsupported rocBLAS exploratory arms as CSV failures")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--check", choices=("none", "sampled", "full-small"), default="sampled")
    parser.add_argument("--noise-pct", type=float, default=1.0)
    parser.add_argument("--tensor-seed", type=int, default=22011)
    parser.add_argument("--order-seed", type=int, default=272011)
    args = parser.parse_args()
    if args.samples < 1 or not 0 <= args.noise_pct < 100:
        parser.error("require positive sample count and noise percent in [0,100)")
    return run(args, selected_shapes(args, parser))


if __name__ == "__main__":
    raise SystemExit(main())
