"""Validate direct-X gfx936 LM-head logits on a real Qwen3.8 TP2 weight shard."""

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import partial
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch

from .direct_x import DirectXLMHead
from .lm_head import K, N

SMALL = tuple(range(1, 129))
WIDE = (129, 192, 255, 256, 257, 511, 512, 513, 768, 1000, 1023, 1024, 1025,
        1536, 2047, 2048, 2049, 2560, 3072, 3584, 4095, 4096)
PRESETS = {"small": SMALL, "wide": WIDE, "combined": SMALL + WIDE}
ATOL = 0.04
RTOL = 0.0044


def select_sizes(preset, spec):
    if spec is None:
        return PRESETS[preset]
    sizes = set()
    for item in spec.split(","):
        bounds = [int(x) for x in item.split("-")]
        if any(m < 1 or m > 4096 for m in bounds):
            raise ValueError("M must be in 1..4096")
        if len(bounds) == 1:
            sizes.add(bounds[0])
        elif len(bounds) == 2 and bounds[0] <= bounds[1]:
            sizes.update(range(bounds[0], bounds[1] + 1))
        else:
            raise ValueError(f"Invalid M range {item!r}")
    return tuple(sorted(sizes))


def load_shard(checkpoint, weight_key, rank, device):
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        file = checkpoint / "model.safetensors"
        with safe_open(file, framework="pt", device="cpu") as reader:
            mapping = {name: file.name for name in reader.keys()}
    if weight_key is None:
        matches = [name for name in mapping if name == "lm_head.weight" or name.endswith(".lm_head.weight")]
        if len(matches) != 1:
            raise ValueError(f"Expected one LM-head tensor, found {matches}. Choose --weight-key for the live LM head.")
        weight_key = matches[0]
    shard_file = checkpoint / mapping[weight_key]
    start, end = rank * N, (rank + 1) * N
    with safe_open(shard_file, framework="pt", device="cpu") as reader:
        weight = reader.get_slice(weight_key)
        if tuple(weight.get_shape()) != (2 * N, K):
            raise ValueError(f"Expected global weight {(2 * N, K)}, got {weight.get_shape()} for {weight_key}")
        weight_nk = weight[start:end]
        if weight_nk.dtype != torch.bfloat16 or not weight_nk.is_contiguous():
            raise ValueError(f"Expected contiguous BF16 checkpoint slice, got {weight_nk.dtype} {weight_nk.stride()}")
        weight_nk = weight_nk.to(device)
    return weight_nk, weight_key, shard_file, (start, end)


def bits(x):
    return x.view(torch.int16)


def ordered_bf16(x):
    data = bits(x).to(torch.int32)
    return torch.where(data < 0, -32768 - data, data)


def compare_numerics(actual, x, weight_nk, weight_fp32, prefix, block_rows, atol, rtol):
    stock = torch.mm(x, weight_nk.T)
    counts = Counter()
    peaks = Counter()
    for start in range(0, x.shape[0], block_rows):
        end = min(start + block_rows, x.shape[0])
        got = actual[start:end]
        baseline = stock[start:end]
        fp32 = prefix[start:end] if prefix is not None else torch.mm(x[start:end].float(), weight_fp32.T)
        oracle_bf16 = fp32.to(torch.bfloat16)
        if not (torch.isfinite(got).all() & torch.isfinite(baseline).all() & torch.isfinite(fp32).all()).item():
            raise AssertionError(f"Nonfinite logits in rows [{start}, {end})")
        error = (got.float() - fp32).abs()
        stock_error = (baseline.float() - fp32).abs()
        bound = atol + rtol * fp32.abs()
        ulp = (ordered_bf16(got) - ordered_bf16(oracle_bf16)).abs()
        counts["elements"] += got.numel()
        counts["different_from_stock_bf16"] += (bits(got) != bits(baseline)).sum().item()
        counts["different_from_fp32_rounded_bf16"] += (ulp != 0).sum().item()
        counts["outside_fp32_bound"] += (error > bound).sum().item()
        counts["stock_outside_fp32_bound"] += (stock_error > bound).sum().item()
        counts["top1_rows_matching_stock"] += (got.argmax(dim=1) == baseline.argmax(dim=1)).sum().item()
        peaks["max_abs_vs_stock_bf16"] = max(peaks["max_abs_vs_stock_bf16"], (got.float() - baseline.float()).abs().max().item())
        peaks["max_abs_vs_fp32"] = max(peaks["max_abs_vs_fp32"], error.max().item())
        peaks["max_fp32_error_over_limit"] = max(peaks["max_fp32_error_over_limit"], (error / bound).max().item())
        peaks["max_ulp_vs_fp32_rounded_bf16"] = max(peaks["max_ulp_vs_fp32_rounded_bf16"], ulp.max().item())
    return {**counts, **peaks}


def count_bf16_mismatch(actual, expected, block_rows):
    mismatch = 0
    for start in range(0, actual.shape[0], block_rows):
        end = min(start + block_rows, actual.shape[0])
        mismatch += (bits(actual[start:end]) != bits(expected[start:end])).sum().item()
    return mismatch


def check_x(x, pristine, ptr):
    if x.data_ptr() != ptr or x.stride() != (K, 1) or not torch.equal(bits(x), bits(pristine)):
        raise AssertionError("Original contiguous X pointer, stride, or BF16 bits changed")


def check_output(y, out):
    if (not isinstance(y, torch.Tensor) or y.shape != out.shape or y.stride() != (N, 1) or y.dtype != torch.bfloat16
            or y.device != out.device or y.data_ptr() != out.data_ptr()):
        raise AssertionError("Expected contiguous BF16 output backed by the provided out buffer")


def check_guards(backing, guards):
    if not torch.equal(bits(backing[0]), guards[0]) or not torch.equal(bits(backing[-1]), guards[1]):
        raise AssertionError("Input M tail/N tile wrote outside the supplied output")


def check_shape(head, launch, prepare, x_a, x_b, w_nk, w_fp32, prefixes, stream, args):
    m = x_a.shape[0]
    with torch.cuda.stream(stream):
        x = x_a.clone()
        ptr = x.data_ptr()
        backing = torch.full((m + 2, N), float("nan"), device=x.device, dtype=torch.bfloat16)
        backing[0].fill_(123.5)
        backing[-1].fill_(-87.5)
        guards = (bits(backing[0]).clone(), bits(backing[-1]).clone())
        out = backing[1:-1]
        prepare(x, out=out)
        check_x(x, x_a, ptr)
        check_guards(backing, guards)

        activation_samples = [x_a] if args.eager_only else [x_a, x_b]
        numeric, expected = [], []
        for pristine, prefix in zip(activation_samples, prefixes):
            x.copy_(pristine)
            out.fill_(float("nan"))
            eager = launch(x, out=out)
            check_output(eager, out)
            check_guards(backing, guards)
            check_x(x, pristine, ptr)
            numeric.append(compare_numerics(eager, pristine, w_nk, w_fp32, prefix,
                                           args.fp32_block_rows, args.atol, args.rtol))
            if not args.eager_only:
                expected.append(eager.clone())
            if args.raw_route is None and m in (1, 32, 128, 4096) and len(numeric) == 1:
                implicit = head(x)
                if (implicit.shape != out.shape or implicit.dtype != out.dtype or implicit.device != out.device
                        or implicit.stride() != (N, 1) or count_bf16_mismatch(implicit, eager, args.fp32_block_rows)):
                    raise AssertionError("Implicit out differs from the provided out path")
                check_x(x, pristine, ptr)
                del implicit

    if any(row["outside_fp32_bound"] for row in numeric):
        return {"status": "numeric-mismatch", "checks": numeric}

    replay_count = 0
    if not args.eager_only:
        with torch.cuda.stream(stream):
            x.copy_(x_a)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = launch(x, out=out)
        check_output(captured, out)
        with torch.cuda.stream(stream):
            # A warm result cannot pass this test. Poison Y after capture and replay
            # different values through the same static addresses, then restore A.
            for pristine, reference in ((x_b, expected[1]), (x_a, expected[0])):
                x.copy_(pristine)
                out.fill_(float("nan"))
                graph.replay()
                check_guards(backing, guards)
                check_x(x, pristine, ptr)
                mismatch = count_bf16_mismatch(out, reference, args.fp32_block_rows)
                if mismatch:
                    return {"status": "graph-mismatch", "checks": numeric, "graph_mismatch": mismatch,
                            "matched_replays": replay_count}
                replay_count += 1
    return {"status": "pass", "checks": numeric, "matched_replays": replay_count}


def write_record(handle, record):
    line = json.dumps(record, allow_nan=False, sort_keys=True)
    print(line, flush=True)
    if handle is not None:
        handle.write(line + "\n")
        handle.flush()


@torch.no_grad()
def validate(args, sizes, report):
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    properties = torch.cuda.get_device_properties(device)
    weight_nk, weight_key, shard, bounds = load_shard(args.checkpoint, args.weight_key, args.rank, device)
    weight_kn = weight_nk.T.contiguous()
    weight_fp32 = weight_nk.float()
    head = DirectXLMHead(weight_kn)
    launch = head if args.raw_route is None else partial(head.run_raw, args.raw_route)
    prepare = head.prepare if args.raw_route is None else launch
    generator = torch.Generator(device=device).manual_seed(args.seed)
    activations = [torch.randn((sizes[-1], K), dtype=torch.bfloat16, device=device, generator=generator)
                   for _ in range(1 if args.eager_only else 2)]
    small_max = max((m for m in sizes if m <= 128), default=0)
    prefixes = [torch.mm(x[:small_max].float(), weight_fp32.T) for x in activations] if small_max else []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    write_record(report, {"event": "setup", "checkpoint": str(args.checkpoint), "weight_key": weight_key,
                          "weight_file": str(shard), "weight_vocab_rows": bounds, "rank": args.rank,
                          "device": str(device), "gpu": str(properties), "torch": torch.__version__,
                          "hip": torch.version.hip, "stream": stream.cuda_stream, "seed": args.seed,
                          "m": sizes, "atol": args.atol, "rtol": args.rtol, "graph": not args.eager_only})
    failed = False
    for m in sizes:
        route = head.route(m) if args.raw_route is None else args.raw_route
        record = {"event": "shape", "rank": args.rank, "m": m, "route": route}
        try:
            xs = [x[:m] for x in activations]
            xs += [None] * (2 - len(xs))
            refs = [p[:m] for p in prefixes] if m <= 128 else [None] * len(activations)
            record.update(check_shape(head, launch, prepare, *xs, weight_nk, weight_fp32, refs, stream, args))
        except AssertionError as exc:
            record.update(status="contract-mismatch", error=str(exc))
        except RuntimeError as exc:
            # A failed capture can invalidate the stream. Preserve this result, then end
            # the job so later points can be tested in a fresh process.
            record.update(status="runtime-error", error=str(exc))
            write_record(report, record)
            raise
        write_record(report, record)
        failed |= record["status"] != "pass"
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weight-key", help="Explicit checkpoint key when the live head is tied or ambiguous")
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--device", type=int, default=0, help="Logical HCU index after device filtering")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="combined")
    parser.add_argument("--m", help="Override the preset, e.g. 1-128,256,4096")
    parser.add_argument("--raw-route", help="Force a diagnostic route, bypassing production selection")
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--fp32-block-rows", type=int, default=256)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--rtol", type=float, default=RTOL)
    parser.add_argument("--output", type=Path, help="Write results incrementally to a new JSONL file")
    args = parser.parse_args()
    if (args.fp32_block_rows < 1 or not math.isfinite(args.atol) or not math.isfinite(args.rtol)
            or args.atol <= 0 or args.rtol < 0):
        parser.error("FP32 block size and absolute tolerance must be positive; relative tolerance cannot be negative")
    try:
        sizes = select_sizes(args.preset, args.m)
    except ValueError as exc:
        parser.error(str(exc))
    report = args.output.open("x", encoding="utf-8") if args.output is not None else nullcontext()
    with report as handle:
        return validate(args, sizes, handle)


if __name__ == "__main__":
    raise SystemExit(main())
