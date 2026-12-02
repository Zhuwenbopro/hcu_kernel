"""Exercise shape switching, signal rollover and timeout handling on a gfx936 TP2 pair."""

import os
import random
import time
from contextlib import ExitStack

import torch
import torch.distributed as dist
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from test_fused_int8 import EPS, WIDTH, inputs
from test_gluon_int8 import assert_bitwise
from tp2_ar import TunedOneShotAllreduce
from tp2_gluon import GluonOneShotAllreduce
from tp2_gluon_tuned import TunedGluonInt8


SIZES = (1, 8, 9, 32, 80, 81, 128, 129, 160, 161, 256, 257, 512, 640, 641, 1024, 2048, 2049, 8192)
PATTERNS = ("random", "ties", "tiny", "rounding", "signed_zero", "subnormal", "bf16_max", "infinity", "nan")


@gluon.jit
def _set_epochs_near_wrap(raw):
    block = gl.arange(0, 128, layout=gl.BlockedLayout([1], [64], [2], [0]))
    signals = gl.cast(raw, gl.pointer_type(gl.uint32))
    gl.store(signals + 512 + block, 0xfffffffd)
    gl.store(signals + 2 * block, 0xfffffffc)
    gl.store(signals + 2 * block + 1, 0xfffffffd)


def check_mixed_backends(rank, device):
    cls = TunedGluonInt8 if rank == 0 else GluonOneShotAllreduce
    try:
        comm = cls(dist.group.WORLD, device, max_size=WIDTH * 2)
    except RuntimeError as error:
        if "incompatible IPC group settings" not in str(error):
            raise
    else:
        comm.close()
        raise AssertionError("both ranks must agree on the Gluon backend")


def check_graphs(native, tuned, rank, device):
    graphs = {}
    generator = torch.Generator(device=device).manual_seed(6263)
    for rows in SIZES:
        for dtype in (torch.bfloat16, torch.float32):
            x, residual = inputs(rows, device, rank, 231, "random")
            weight = torch.randn(WIDTH, device=device, dtype=dtype, generator=generator) * 0.1
            expected = native.fused_int8(x, residual, weight, EPS)
            actual = tuned.fused_int8(x, residual, weight, EPS)
            assert_bitwise(actual, expected, (rows, dtype, "eager"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = tuned.fused_int8(x, residual, weight, EPS)
            graphs[rows, dtype] = graph, output, x, residual, weight

    torch.cuda.synchronize()
    _set_epochs_near_wrap[(1,)](tuned._ipc_buffers[2], num_warps=2)
    torch.cuda.synchronize()
    dist.barrier()
    cases = [(rows, dtype, pattern) for rows, dtype in graphs for pattern in PATTERNS]
    random.Random(3072).shuffle(cases)
    for step, (rows, dtype, pattern) in enumerate(cases):
        graph, output, x, residual, weight = graphs[rows, dtype]
        new_x, new_residual = inputs(rows, device, rank, 44573 + step, pattern)
        x.copy_(new_x)
        residual.copy_(new_residual)
        expected = native.fused_int8(x, residual, weight, EPS)
        if rank == step % 2 and step % 7 == 0:
            torch.cuda.synchronize()
            time.sleep(0.00035)
        graph.replay()
        assert_bitwise(output, expected, (step, rows, dtype, pattern))
    tuned.check_int8_status()

    # Finally leave the peer idle for one replay and verify a bounded timeout.
    dist.barrier()
    if rank == 0:
        graphs[1, torch.bfloat16][0].replay()
        try:
            tuned.check_int8_status()
        except RuntimeError as error:
            if "timed out" not in str(error):
                raise
        else:
            raise AssertionError("missing peer timeout")
    dist.barrier()
    if rank == 0:
        print(f"Passed {len(graphs)} eager and {len(cases)} Graph comparisons per rank, rollover and timeout.")


def main():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    with ExitStack() as cleanup:
        dist.init_process_group("gloo")
        cleanup.callback(dist.destroy_process_group)
        check_mixed_backends(rank, device)
        max_bytes = max(SIZES) * WIDTH * 2
        native = TunedOneShotAllreduce(dist.group.WORLD, device, max_size=max_bytes)
        cleanup.callback(native.close)
        tuned = TunedGluonInt8(dist.group.WORLD, device, max_size=max_bytes)
        cleanup.callback(tuned.close)
        check_graphs(native, tuned, rank, device)


if __name__ == "__main__":
    main()
