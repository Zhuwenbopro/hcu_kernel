"""Graph replay benchmark for production-semantics TP2 Gluon on HCU."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import random
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from tp2_gemma_quant import AllReduceGemmaRMSNormPerTokenQuant


WIDTH = 5120
EPS = 1e-6
FIELDS = ("M", "method", "route", "round", "calls", "rank0_us", "rank1_us")
OUTPUTS = {
    "bf16": ("norm", "residual"),
    "int8": ("q", "scale", "residual"),
    "int8_dual": ("q", "scale", "residual", "norm"),
    "fp8": ("q", "scale", "residual"),
    "fp8_dual": ("q", "scale", "residual", "norm"),
}


def parse_rows(spec):
    rows = set()
    for part in spec.split(","):
        bounds = [int(n) for n in part.split("-")]
        first, last = bounds[0], bounds[-1]
        if len(bounds) > 2 or not 1 <= first <= last <= 8192:
            raise ValueError(f"invalid range: {part}")
        rows.update(range(first, last + 1))
    return sorted(rows)


def args_from_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weight-key", default="model.language_model.layers.0.post_attention_layernorm.weight")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", default="1-8192")
    parser.add_argument("--modes", help="comma-separated subset of bf16,int8,int8_dual,fp8,fp8_dual")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--small-calls", type=int, default=6)
    parser.add_argument("--medium-calls", type=int, default=4)
    parser.add_argument("--large-calls", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--original-ar", choices=("auto", "rccl"), default="auto")
    parser.add_argument("--aiter-max-mib", type=int, default=128)
    parser.add_argument("--check-rows", type=parse_rows, default=parse_rows(
        "1,4,11,12,13,32,64,81,98,122,128,129,161,176,192,256,257,512,1024,1025,2048,2049,4096,6553,6554,8192",
    ))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.small_calls, args.medium_calls, args.large_calls, args.aiter_max_mib) < 1:
        parser.error("timing rounds, calls and AITER workspace must be positive")
    return args


def get_weight(args, device):
    from safetensors import safe_open

    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    with safe_open(args.model / index["weight_map"][args.weight_key], framework="pt") as shard:
        weight = shard.get_tensor(args.weight_key).to(device)
    if weight.dtype != torch.bfloat16 or weight.shape != (WIDTH,):
        raise ValueError("expected raw Gemma BF16 weight [5120]")
    return weight.contiguous()


def all_ranks(value):
    result = [None, None]
    dist.all_gather_object(result, value)
    return result


def synced():
    torch.cuda.synchronize()
    dist.barrier()


def register_close(stack, close):
    def on_exit(error, *_):
        if error is None:
            close()

    stack.push(on_exit)


def append_json(path, data):
    with path.open("a", encoding="utf-8") as file:
        print(json.dumps(data, sort_keys=True), file=file)


def software(module):
    return {"version": getattr(module, "__version__", None), "file": getattr(module, "__file__", None)}


def recover(directory, previous_config):
    timing = directory / "timing.csv"
    if not timing.exists():
        return set()
    for line in (directory / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if any(item.get(key) != value for key, value in previous_config.items()):
            raise ValueError("cannot resume with different architecture, modes or timing settings")
    done = set()
    with timing.open("r+b") as file:
        if file.readline().decode().rstrip("\r\n").split(",") != list(FIELDS):
            raise ValueError("unexpected timing CSV header")
        last_complete = file.tell()
        while line := file.readline():
            if not line.endswith(b"\n"):
                break
            fields = line.decode().rstrip("\r\n").split(",")
            if len(fields) == len(FIELDS) and fields[1] == "__complete__":
                row = int(fields[0])
                if row in done or int(fields[3]) != previous_config["rounds"]:
                    raise ValueError("inconsistent completion marker")
                done.add(row)
                last_complete = file.tell()
        file.truncate(last_complete)
    return done


def bits_ordered(data, dtype, midpoint):
    bits = data.view(dtype).to(torch.int32)
    return torch.where(bits < 0, -midpoint - bits, bits)


def difference(mode, got, ref):
    result = {}
    for name, a, b in zip(OUTPUTS[mode], got, ref, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{name} shape or dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        if name == "residual":
            result["residual_diff"] = int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
        elif name == "norm":
            result["norm_max_ulp"] = int((bits_ordered(a, torch.int16, 32768) -
                                          bits_ordered(b, torch.int16, 32768)).abs().max())
        elif name == "scale":
            result["scale_max_rel"] = float(((a - b).abs() / b.abs().clamp_min(1e-20)).max())
        elif name == "q":
            delta = (a.to(torch.int16) - b.to(torch.int16) if a.dtype == torch.int8 else
                     bits_ordered(a, torch.int8, 128) - bits_ordered(b, torch.int8, 128))
            result["max_code_delta"] = int(delta.abs().max())
    return result


def gluon_route(comm, mode, weight, m):
    base = comm._launch_config(m, comm._fp8)
    tuned = comm._norm_launches.get(m) if mode == "bf16" else None
    if tuned:
        kernel, grid, waves, opts = tuned
        if grid <= comm._limits.get((weight.dtype, False, True, kernel.__name__, waves, opts), 0):
            base = tuned
    kernel, grid, waves, _ = base
    return f"{kernel.__name__}:g{grid}:w{waves}"


def make_methods(x, residual, scratch, weight, modes, communicators, baselines, original_ar):
    aiter, rccl, norm, quant = baselines
    ar_eligible = original_ar == "auto" and aiter.should_custom_ar(x)
    fused_eligible = aiter.should_custom_ar_bytes(x)
    one_stage = x.numel() * x.element_size() <= 128 * 1024

    def fused(slot):
        return aiter.fused_ar_rms(
            x, residual[slot], w=weight, eps=EPS, registered=False,
            use_1stage=one_stage, gemma_norm=True,
        )

    def original(slot):
        if ar_eligible:
            reduced = aiter.all_reduce(x, out=scratch[slot], registered_input=False)
        else:
            with rccl.change_state(enable=True):
                reduced = rccl.outplace_all_reduce(x, out_tensor=scratch[slot])
        r = residual[slot]
        out = norm(reduced, r, weight, EPS)
        return (reduced, r) if out is None else tuple(out)

    def baseline(slot, call, mode):
        y, r = call(slot)
        if mode == "bf16":
            return y, r
        q, scale = quant[mode.split("_")[0]](y)
        return (q, scale, r, y) if mode.endswith("_dual") else (q, scale, r)

    def gluon(slot, mode):
        comm = communicators[mode.split("_")[0]]
        out = comm.try_forward(
            x, residual[slot], weight, EPS,
            quantize=mode != "bf16", emit_bf16=mode.endswith("_dual"),
        )
        if out is None:
            raise RuntimeError(f"Gluon {mode} declined M={x.shape[0]}")
        return out

    methods = {}
    for mode in modes:
        comm = communicators[mode.split("_")[0]]
        tail = "+lightop_quant" if mode != "bf16" else ""
        methods[f"gluon_{mode}"] = (
            lambda slot, mode=mode: gluon(slot, mode), gluon_route(comm, mode, weight, x.shape[0]),
        )
        methods[f"original_{mode}"] = (
            lambda slot, mode=mode: baseline(slot, original, mode),
            ("aiter_ipc+lightop" if ar_eligible else "rccl+lightop") + tail,
        )
        if fused_eligible:
            methods[f"aiter_{mode}"] = (
                lambda slot, mode=mode: baseline(slot, fused, mode),
                ("aiter_1stage" if one_stage else "aiter_2stage") + tail,
            )
    return methods


def capture(stream, launch, calls):
    synced()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for slot in range(calls):
            outputs = launch(slot)
    return graph, outputs


def time_methods(stream, graphs, residual, source, rounds, calls, seed):
    names = sorted(graphs)
    result = {name: [] for name in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for iteration in range(rounds):
        order = names.copy()
        random.Random(seed + iteration // 2).shuffle(order)
        if iteration % 2:
            order.reverse()
        for name in order:
            graph, _ = graphs[name]
            residual.copy_(source)
            stream.synchronize()
            dist.barrier()
            graph.replay()
            residual.copy_(source)
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            result[name].append(start.elapsed_time(end) * 1000 / calls)
    return result


def checked_observations(observed, out, rank, row):
    local = {}
    for name, actual in observed.items():
        mode = name.split("_", 1)[1]
        local[name] = difference(mode, actual, observed[f"original_{mode}"])
    checks = all_ranks(local)
    if rank == 0:
        append_json(out / "checks.jsonl", {"M": row, "rank_checks": checks})
    for check in checks:
        for name, metrics in check.items():
            if name.startswith("gluon_") and (
                metrics.get("residual_diff", 0)
                or metrics.get("norm_max_ulp", 0) > 1
                or metrics.get("max_code_delta", 0) > 1
            ):
                raise RuntimeError(f"M={row}, failed Gluon numerical check {name}: {metrics}")


def row_sweep(args, stage, rank, config, order, modes, communicators, baselines, weight, stream, writer):
    x_all, source_all, residual_all, scratch_all = stage
    for index, row in enumerate(order):
        calls = args.small_calls if row <= 256 else args.medium_calls if row <= 1024 else args.large_calls
        source = source_all[:row]
        residual, scratch = residual_all[:calls, :row], scratch_all[:calls, :row]
        methods = make_methods(
            x_all[:row], residual, scratch, weight, modes, communicators, baselines, args.original_ar,
        )
        graphs = {}
        verify = index == 0 or row in args.check_rows
        observed = {}
        for name, (launch, _) in methods.items():
            residual.copy_(source)
            if index == 0:
                synced()
                launch(0)
            graphs[name] = capture(stream, launch, calls)
            if verify:
                graph, out = graphs[name]
                residual.copy_(source)
                synced()
                graph.replay()
                observed[name] = tuple(value.clone() for value in out)
        if verify:
            checked_observations(observed, args.out, rank, row)
        timing = time_methods(
            stream, graphs, residual, source, args.rounds, calls, args.seed * 8191 + row * 17,
        )
        for comm in set(communicators.values()):
            comm.check_quant_status()
        peer = all_ranks(timing)[1]
        if rank == 0:
            for name, (_, route) in methods.items():
                for i, (a, b) in enumerate(zip(timing[name], peer[name], strict=True)):
                    writer.writerow((row, name, route, i, calls, a, b))
            writer.writerow((row, "__complete__", "", args.rounds, calls, "", ""))
            if index < 5 or (index + 1) % 64 == 0 or index + 1 == len(order):
                print(f"PROGRESS {index + 1}/{len(order)} M={row}", flush=True)


def run(args):
    os.environ.setdefault("HCU_SLIMQUANT", "0")
    os.environ.setdefault("AITER_AR_TRANSPORT", "auto")
    os.environ.setdefault("AITER_AR_SMALL_MESSAGE", "off")

    import aiter as aiter_module
    import lightop
    import triton
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from lightop.quant import per_token_quant_int8
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    prop = torch.cuda.get_device_properties(device)
    arch = prop.gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        raise ValueError(f"expected gfx936 or gfx938, got {arch}")
    quant = {"int8": per_token_quant_int8}
    primary = "int8"
    default_modes = ["bf16", "int8", "int8_dual"]
    if arch == "gfx938":
        from lightop.quant import per_token_quant_fp8

        quant["fp8"] = per_token_quant_fp8
        primary = "fp8"
        default_modes.extend(("fp8", "fp8_dual"))
    modes = args.modes.split(",") if args.modes else default_modes
    if not set(modes) <= set(default_modes) or len(modes) != len(set(modes)):
        raise ValueError(f"valid modes on {arch}: {default_modes}")
    planned = parse_rows(args.sizes)
    config = {
        "arch": arch, "modes": modes, "rounds": args.rounds, "model": str(args.model),
        "weight_key": args.weight_key, "seed": args.seed, "aiter_max_mib": args.aiter_max_mib,
        "ar_backend": args.original_ar, "calls": [args.small_calls, args.medium_calls, args.large_calls],
    }
    dist.init_process_group("gloo", timeout=timedelta(minutes=10))
    if dist.get_world_size() != 2:
        raise ValueError("torchrun requires two local processes")
    recovery = None
    if rank == 0 and args.resume:
        try:
            recovery = recover(args.out, config), None
        except (OSError, ValueError) as exc:
            recovery = set(), str(exc)
    resume, error = all_ranks(recovery)[0] if args.resume else (set(), None)
    if error is not None:
        raise RuntimeError(error)
    order = [row for row in planned if row not in resume]
    random.Random(args.seed).shuffle(order)
    if not order:
        dist.destroy_process_group()
        return
    devices = all_ranks({"arch": arch, "name": prop.name, "cu_count": prop.multi_processor_count})
    with ExitStack() as cleanup:
        register_close(cleanup, dist.destroy_process_group)
        aiter = CustomAllreduce(
            group=dist.group.WORLD, device=device, max_size=args.aiter_max_mib << 20,
            enable_register_for_capturing=False,
        )
        if hasattr(aiter, "close"):
            register_close(cleanup, aiter.close)
        if aiter.disabled or aiter.transport != "ipc" or aiter.enable_register_for_capturing:
            raise RuntimeError("requires enabled AITER IPC copy-in")
        if "gemma_norm" not in inspect.signature(aiter.fused_ar_rms).parameters:
            raise RuntimeError("installed AITER lacks native Gemma AR+Norm")
        rccl = PyNcclCommunicator(group=dist.group.WORLD, device=device)
        if not rccl.available:
            raise RuntimeError("SGLang PyNcclCommunicator could not load RCCL")
        weight = get_weight(args, device)
        formats = {mode.split("_")[0] for mode in modes if mode != "bf16"}
        if "bf16" in modes:
            formats.add(primary)
        comms = {}
        for fmt in sorted(formats):
            comm = AllReduceGemmaRMSNormPerTokenQuant(
                dist.group.WORLD, device, max_rows=8192,
                quant_dtype=torch.int8 if fmt == "int8" else torch.float8_e4m3fn,
                weight_dtype=weight.dtype, norm_input_dtype=torch.float32,
            )
            register_close(cleanup, comm.close)
            comms[fmt] = comm
        if "bf16" in modes:
            comms["bf16"] = comms[primary]

        shape = (max(planned), WIDTH)
        seed = torch.Generator(device=device).manual_seed(args.seed + 119 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=seed)
        seed.manual_seed(args.seed + 1415)
        source_r = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=seed)
        buffers_shape = (max(config["calls"]), *shape)
        residual = torch.empty(buffers_shape, dtype=torch.bfloat16, device=device)
        scratch = torch.empty_like(residual)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        cleanup.enter_context(torch.cuda.stream(stream))
        writer = None
        if rank == 0:
            args.out.mkdir(exist_ok=True, parents=True)
            path = args.out / "timing.csv"
            exists = path.exists()
            out = cleanup.enter_context(path.open("a" if args.resume else "x", newline="", encoding="utf-8", buffering=1))
            writer = csv.writer(out)
            if not exists:
                writer.writerow(FIELDS)
            append_json(args.out / "metadata.jsonl", {
                **config, "devices": devices, "sizes": args.sizes, "torch": software(torch),
                "hip": torch.version.hip, "aiter": software(aiter_module),
                "lightop": software(lightop), "triton": software(triton),
                "aiter_transport": aiter.transport, "aiter_ar_limit": getattr(aiter, "_all_reduce_max_size", None),
                "source_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((Path(__file__).resolve().parent / "tp2_gemma_quant").glob("*.py"))
                },
            })
        row_sweep(
            args, (x, source_r, residual, scratch), rank, config, order, modes, comms,
            (aiter, rccl, lightop.gemma_fused_add_rmsnorm, quant), weight, stream, writer,
        )


if __name__ == "__main__":
    run(args_from_cli())

