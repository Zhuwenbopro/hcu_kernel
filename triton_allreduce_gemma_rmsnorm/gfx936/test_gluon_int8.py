"""Compare gfx936 TP2 Gluon INT8 with native HIP in eager and Graph replay."""

import argparse
import os
from contextlib import ExitStack

import torch
import torch.distributed as dist

from test_fused_int8 import EPS, WIDTH, bit_mismatches, inputs
from tp2_ar import TunedOneShotAllreduce
from tp2_gluon import GluonOneShotAllreduce


def assert_bitwise(actual, expected, label):
    counts = bit_mismatches(actual, expected)
    reports = [None, None]
    dist.all_gather_object(reports, counts)
    if any(any(counts) for counts in reports):
        raise AssertionError(f"{label}: q/scale/residual mismatches by rank {reports}")


def check_case(native, gluon, rank, device, rows, dtype, patterns):
    gen = torch.Generator(device=device).manual_seed(7751 + rank)
    weight = torch.randn(WIDTH, device=device, dtype=dtype, generator=gen) * 0.1
    partial, residual = inputs(rows, device, rank, 3511, "random")
    expected = native.fused_int8(partial, residual, weight, EPS)
    actual = gluon.fused_int8(partial, residual, weight, EPS)
    assert_bitwise(actual, expected, (rows, dtype, "eager"))

    captures = []
    for comm in (native, gluon):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = comm.fused_int8(partial, residual, weight, EPS)
        captures.append((graph, result))

    for step, pattern in enumerate(patterns):
        changed, changed_residual = inputs(rows, device, rank, 8321 + step, pattern)
        partial.copy_(changed)
        residual.copy_(changed_residual)
        dist.barrier()
        for graph, _ in captures:
            graph.replay()
        assert_bitwise(captures[1][1], captures[0][1], (rows, dtype, pattern))
    gluon.check_int8_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=(1, 65, 512, 4096, 4097, 8192))
    args = parser.parse_args()
    if not all(1 <= m <= 8192 for m in args.sizes):
        parser.error("--sizes expects rows in 1..8192")

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    with ExitStack() as cleanup:
        dist.init_process_group(backend="gloo")
        cleanup.callback(dist.destroy_process_group)
        max_size = max(args.sizes) * WIDTH * 2
        native = TunedOneShotAllreduce(dist.group.WORLD, device, max_size=max_size)
        cleanup.callback(native.close)
        gluon = GluonOneShotAllreduce(dist.group.WORLD, device, max_size=max_size)
        cleanup.callback(gluon.close)
        for rows in args.sizes:
            patterns = ("random", "ties", "subnormal", "nan", "infinity") if rows in (65, 8192) else ("random",)
            for dtype in (torch.bfloat16, torch.float32):
                check_case(native, gluon, rank, device, rows, dtype, patterns)
        if rank == 0:
            print(f"Gluon exact INT8 passed for {len(args.sizes)} shapes and both weight dtypes")


if __name__ == "__main__":
    main()
