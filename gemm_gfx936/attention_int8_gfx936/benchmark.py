"""Verify and time the gfx936 INT8 TP2 attention projections with HIP Graph replay."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from random import Random
from statistics import median
from time import sleep

import torch

from . import AttentionInt8
from .weights import K, PROJECTIONS, load_weights


MAX_M = 81920
DEFAULT_SHAPES = (1, 32, 128, 4096, 20480, 40960, MAX_M)
REFERENCE_ROWS = 256
GUARD_WORDS = 64
POISON = -1  # BF16 NaN bit pattern, distinct from every finite reference element.


def synthetic_weights(n, count, device, generator):
    for i in range(count):
        weight = torch.randint(-128, 128, (n, K), dtype=torch.int8, device=device, generator=generator)
        scale = torch.rand((n, 1), device=device, generator=generator) * 0.025 + 1e-5
        yield f"synthetic{i}", weight, scale


def allocate_output(m, n, device):
    storage = torch.full((m * n + 2 * GUARD_WORDS,), POISON, dtype=torch.int16, device=device)
    return storage, storage[GUARD_WORDS:-GUARD_WORDS].view(torch.bfloat16).view(m, n)


def check_guards(buffers, m):
    for name, storage in buffers:
        guards = storage[:GUARD_WORDS], storage[-GUARD_WORDS:]
        if any(not bool((part == POISON).all().item()) for part in guards):
            raise RuntimeError(f"Output canary changed at M={m}, weight={name}")


def reference_slices(x, scale_x, weight, scale_w):
    for lo in range(0, x.shape[0], REFERENCE_ROWS):
        hi = min(lo + REFERENCE_ROWS, x.shape[0])
        block = x[lo:hi]
        rows = hi - lo
        padded = max(24, (rows + 7) // 8 * 8)
        if padded != rows:
            zeros = torch.zeros((padded - rows, x.shape[1]), dtype=x.dtype, device=x.device)
            block = torch.cat((block, zeros), dim=0)
        acc = torch._int_mm(block, weight.T)[:rows]
        expected = (acc.float() * (scale_x[lo:hi] * scale_w.T)).to(torch.bfloat16)
        yield lo, hi, expected


def check_outputs(weights, x, scale_x, outputs, mode):
    for idx, (name, weight, scale_w) in enumerate(weights):
        for backend, tensors in outputs.items():
            result = tensors[idx]
            if result.shape != (x.shape[0], weight.shape[0]) or result.dtype != torch.bfloat16:
                raise RuntimeError(f"{backend} returned invalid output for {name} at M={x.shape[0]}")
        for lo, hi, expected in reference_slices(x, scale_x, weight, scale_w):
            bits = expected.view(torch.int16)
            for backend, tensors in outputs.items():
                if not torch.equal(tensors[idx][lo:hi].view(torch.int16), bits):
                    raise RuntimeError(
                        f"{backend} BF16 mismatch after {mode} at M={x.shape[0]}, "
                        f"weight={name}, rows {lo}–{hi - 1}"
                    )


def lightop_launch(x, scale_x, weight, scale_w, explicit, slide):
    from lightop import op

    m, n = x.shape[0], weight.shape[0]
    return op.gemm_w8a8_smooth_asm(
        x, weight.T, scale_x, scale_w, None, torch.bfloat16, m, n, K, explicit, slide
    )


def capture(stream, call):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        graph.capture_begin()
        try:
            outputs = call()
        finally:
            graph.capture_end()
    return graph, outputs


def replay_samples(graphs, stream, weight_count, rounds, replays, pause, rng):
    samples = {name: [] for name in graphs}
    events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for name in graphs}
    order = list(graphs)
    with torch.cuda.stream(stream):
        for _ in range(rounds):
            rng.shuffle(order)
            for name in order:
                graph, (begin, end) = graphs[name], events[name]
                graph.replay()
                begin.record()
                for _ in range(replays):
                    graph.replay()
                end.record()
                end.synchronize()
                elapsed = begin.elapsed_time(end) * 1000 / (replays * weight_count)
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError(f"Unexpected HIP event duration for {name}: {elapsed}")
                samples[name].append(elapsed)
                if pause:
                    sleep(pause)
    return samples


def run_shape(args, m, ops, weights, x, original_x, scale_x, stream):
    n = args.n
    rows = x[:m]
    scales = scale_x[:m]
    inputs = original_x[:m]
    allocations = [allocate_output(m, n, x.device) for _ in weights]
    direct_outputs = tuple(view for _, view in allocations)
    guards = [(case[0], allocation[0]) for case, allocation in zip(weights, allocations)]
    route = args.route or ops[0].route(m)

    def direct():
        for op, out in zip(ops, direct_outputs):
            if args.route is None:
                op(rows, scales, out=out)
            else:
                op.launch(route, rows, scales, out)
        return direct_outputs

    launches = {"attention": direct}
    lightop_config = None
    if args.compare_lightop:
        from lightop.gemmopt import w8a8_smooth_asm_config

        explicit, slide = (True, 9) if m <= 64 else w8a8_smooth_asm_config(m, n, K)
        lightop_config = {"explicit": bool(explicit), "slide": int(slide)}

        def lightop():
            return tuple(lightop_launch(rows, scales, weight, sw, explicit, slide)
                         for _, weight, sw in weights)

        launches["lightop"] = lightop

    stream.wait_stream(torch.cuda.current_stream(device=x.device))
    with torch.cuda.stream(stream):
        eager = {name: call() for name, call in launches.items()}
        check_guards(guards, m)
        if not torch.equal(x, original_x):
            raise RuntimeError(f"Input X changed during eager execution at M={m}")
        check_outputs(weights, inputs, scales, eager, "eager execution")
        del eager
    stream.synchronize()

    graphs, graph_outputs = {}, {}
    for name, call in launches.items():
        graphs[name], graph_outputs[name] = capture(stream, call)
    with torch.cuda.stream(stream):
        for _, storage in guards:
            storage.fill_(POISON)
        for graph in graphs.values():
            graph.replay()
        check_guards(guards, m)
        if not torch.equal(x, original_x):
            raise RuntimeError(f"Input X changed during graph replay at M={m}")
        check_outputs(weights, inputs, scales, graph_outputs, "graph replay")

    samples = replay_samples(
        graphs, stream, len(weights), args.rounds, args.replays, args.pause, Random(args.seed + m)
    )
    with torch.cuda.stream(stream):
        check_guards(guards, m)
        if not torch.equal(x, original_x):
            raise RuntimeError(f"Input X changed during timed replay at M={m}")
    attention_us = median(samples["attention"])
    result = {
        "N": n,
        "M": m,
        "K": K,
        "route": route,
        "attention_us": attention_us,
        "samples_us": samples,
        "weight_count": len(weights),
        "weights": [label for label, _, _ in weights],
        "bf16_bitwise_exact": True,
        "output_guards_passed": True,
        "x_unchanged": True,
    }
    if lightop_config is not None:
        lightop_us = median(samples["lightop"])
        result.update(lightop_us=lightop_us, speedup=lightop_us / attention_us,
                      lightop_config=lightop_config)
    return result


@torch.inference_mode()
def run(args):
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device):
        generator = torch.Generator(device=device).manual_seed(args.seed)
        if args.model_dir is None:
            weights = list(synthetic_weights(args.n, args.weights, device, generator))
        else:
            weights = [(label, weight.to(device), scale.to(device))
                       for label, weight, scale in load_weights(args.model_dir, args.n, args.layers, args.weights)]
        ops = [AttentionInt8(weight, scale) for _, weight, scale in weights]
        x = torch.randint(-128, 128, (max(args.m), K), device=device, dtype=torch.int8, generator=generator)
        original_x = x.clone()
        scale_x = torch.rand((max(args.m), 1), device=device, generator=generator) * 0.025 + 1e-5
        stream = torch.cuda.Stream(device=device)
        for m in args.m:
            yield run_shape(args, m, ops, weights, x, original_x, scale_x, stream)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=tuple(PROJECTIONS), required=True)
    parser.add_argument("--m", nargs="+", help="M values separated by spaces or commas")
    parser.add_argument("--weights", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--model-dir", type=Path, help="Local Qwen3.8-27B INT8 safetensors checkpoint")
    parser.add_argument("--layers", type=int, nargs="+", help="Checkpoint layers, using both TP2 ranks per layer")
    parser.add_argument("--route", help="Force a route instead of using the published policy")
    parser.add_argument("--device", type=int, default=0, help="Logical GPU index after device visibility masking")
    parser.add_argument("--compare-lightop", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=1)
    parser.add_argument("--pause", type=float, default=0.03, help="Idle seconds between timed samples")
    parser.add_argument("--seed", type=int, default=93680)
    parser.add_argument("--output", type=Path, help="Also write the JSONL timing records to this file")
    parsed = parser.parse_args(argv)
    try:
        parsed.m = list(dict.fromkeys(
            int(part) for item in parsed.m for part in item.split(",")
        )) if parsed.m is not None else list(DEFAULT_SHAPES)
    except ValueError:
        parser.error("--m expects integer M values separated by spaces or commas")
    if min(parsed.m) < 1 or max(parsed.m) > MAX_M:
        parser.error(f"M must be in 1–{MAX_M}")
    if parsed.device < 0 or min(parsed.rounds, parsed.replays) < 1:
        parser.error("--device must be nonnegative and rounds and replays must be positive")
    if not math.isfinite(parsed.pause) or parsed.pause < 0:
        parser.error("--pause must be finite and nonnegative")
    if parsed.layers is not None:
        if parsed.model_dir is None or min(parsed.layers) < 0:
            parser.error("--layers requires --model-dir and nonnegative layer IDs")
        if len(set(parsed.layers)) != len(parsed.layers):
            parser.error("--layers must have unique layer IDs")
    if parsed.model_dir is not None and parsed.weights > 2 * len(parsed.layers or (None,)):
        parser.error("Checkpoint mode uses two ranks per layer. Add --layers for more weights.")
    return parsed


def main():
    args = arguments()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    target = args.output.open("w", encoding="utf-8") if args.output is not None else nullcontext()
    with target as sink:
        for row in run(args):
            line = json.dumps(row, separators=(",", ":"))
            print(line, flush=True)
            if sink is not None:
                print(line, file=sink, flush=True)


if __name__ == "__main__":
    main()
