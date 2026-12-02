"""Exactness test for both gfx938 implementations against HIP BF16 fusion + LightOp."""

import os, random, time
from contextlib import ExitStack
import torch
import torch.distributed as dist
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from test_fused_int8 import inputs, WIDTH, EPS
from hip938 import Hip938QuantAllreduce
from quant938_release import Gfx938QuantAllreduce
from tp2_ar import TunedOneShotAllreduce
from lightop.quant import per_token_quant_int8, per_token_quant_fp8


def compare(actual, expected):
    return [
        int(
            (
                value.contiguous().view(torch.uint8)
                != reference.contiguous().view(torch.uint8)
            )
            .sum()
            .item()
        )
        for value, reference in zip(actual, expected)
    ]


@gluon.jit
def near_wrap(raw):
    i = gl.arange(0, 128, layout=gl.BlockedLayout([1], [64], [2], [0]))
    sig = gl.cast(raw, gl.pointer_type(gl.uint32))
    gl.store(sig + 512 + i, 0xFFFFFFFD)
    gl.store(sig + 2 * i, 0xFFFFFFFC)
    gl.store(sig + 2 * i + 1, 0xFFFFFFFD)


def check(out, ref, label):
    for x, y in zip(out, ref):
        assert x.dtype == y.dtype and x.shape == y.shape
    dif = compare(out, ref)
    both = [None, None]
    dist.all_gather_object(both, dif)
    if any(any(x) for x in both):
        for i, (a, b) in enumerate(zip(out, ref)):
            a = a.view(torch.uint8).flatten()
            b = b.view(torch.uint8).flatten()
            idx = (a != b).nonzero().flatten()[:6]
            print("BYTES", label, i, a[idx].tolist(), b[idx].tolist(), flush=True)
        raise AssertionError((label, both))


def main():
    rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo")
    with ExitStack() as stack:
        stack.callback(dist.destroy_process_group)
        hip = Hip938QuantAllreduce(dist.group.WORLD, dev, max_size=8192 * WIDTH * 2)
        stack.callback(hip.close)
        gln = Gfx938QuantAllreduce(dist.group.WORLD, dev, max_size=8192 * WIDTH * 2)
        stack.callback(gln.close)
        refcomm = TunedOneShotAllreduce(
            dist.group.WORLD, dev, max_size=8192 * WIDTH * 2
        )
        stack.callback(refcomm.close)
        graphs = {}
        objects = {}
        eager = 0
        sizes = (
            1,
            8,
            9,
            32,
            64,
            65,
            80,
            81,
            96,
            128,
            129,
            144,
            145,
            160,
            256,
            257,
            512,
            640,
            641,
            1024,
            2048,
            2049,
            4096,
            6554,
            8192,
        )
        quant = (per_token_quant_int8, per_token_quant_fp8)
        seed = torch.Generator(device=dev).manual_seed(45136)
        for m in sizes:
            for dtype in (torch.bfloat16, torch.float32):
                x, r = inputs(m, dev, rank, 34027, "random")
                w = torch.randn(WIDTH, device=dev, dtype=dtype, generator=seed) * 0.1
                objects[m, dtype] = x, r, w
                norm, res = refcomm.fused(x, r, w, EPS)
                for fp in (False, True):
                    ref = (*quant[fp](norm), res)
                    for label, comm in (("hip", hip), ("gluon", gln)):
                        fn = comm.fused_fp8 if fp else comm.fused_int8
                        out = fn(x, r, w, EPS)
                        check(out, ref, ("eager", m, dtype, fp, label))
                        eager += 1
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            out = fn(x, r, w, EPS)
                        graphs[m, dtype, fp, label] = (graph, out)
        torch.cuda.synchronize()
        for comm in (hip, gln):
            near_wrap[(1,)](comm._ipc_buffers[2], num_warps=2)
        torch.cuda.synchronize()
        dist.barrier()
        pts = (
            "random",
            "zero",
            "ties",
            "rounding",
            "signed_zero",
            "subnormal",
            "bf16_max",
            "infinity",
            "nan",
        )
        seq = [
            (m, d, p)
            for m in sizes
            for d in (torch.bfloat16, torch.float32)
            for p in (pts if m in (1, 65, 145, 641, 8192) else ("random", "zero"))
        ]
        random.Random(31246).shuffle(seq)
        graph_checks = 0
        for step, (m, dtype, pt) in enumerate(seq):
            x, r, w = objects[m, dtype]
            if pt == "zero":
                x.zero_()
                r.zero_()
            else:
                xx, rr = inputs(m, dev, rank, 59403 + step, pt)
                x.copy_(xx)
                r.copy_(rr)
            norm, res = refcomm.fused(x, r, w, EPS)
            for fp in (False, True):
                ref = (*quant[fp](norm), res)
                for label in ("hip", "gluon"):
                    graph, out = graphs[m, dtype, fp, label]
                    if step % 13 == 0 and rank == step % 2:
                        torch.cuda.synchronize()
                        time.sleep(0.0003)
                    graph.replay()
                    check(out, ref, ("graph", m, dtype, pt, fp, label))
                    graph_checks += 1
        gln.check_quant_status()
        dist.barrier()
        if rank == 0:
            graphs[1, torch.bfloat16, True, "gluon"][0].replay()
            try:
                gln.check_quant_status()
            except RuntimeError as err:
                assert "timed out" in str(err)
            else:
                raise AssertionError("missing peer timeout")
        dist.barrier()
        if rank == 0:
            print(
                "VALIDATED",
                len(sizes),
                "shapes",
                eager,
                "eager",
                graph_checks,
                "Graph comparisons per rank; NaN/zero/subnormal/rollover/skew/timeout",
                flush=True,
            )


if __name__ == "__main__":
    main()
