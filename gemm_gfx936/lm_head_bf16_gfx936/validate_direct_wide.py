"""Validate the public Direct-X LM head across the 32-bit output element boundary."""

import argparse
import json
from pathlib import Path

DEFAULT_SHAPES = (4096, 4097, 17296, 17297, 20480)


def selected_shapes(raw):
    try:
        return sorted({int(m) for m in raw.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a comma-separated list of M values") from exc


def load_checkpoint(weight, checkpoint, rank):
    from safetensors import safe_open

    key = "lm_head.weight"
    index = checkpoint / "model.safetensors.index.json"
    shard = (
        json.loads(index.read_text(encoding="utf-8"))["weight_map"][key]
        if index.is_file()
        else "model.safetensors"
    )
    k, n = weight.shape
    with safe_open(checkpoint / shard, framework="pt", device="cpu") as reader:
        source = reader.get_slice(key)
        if tuple(source.get_shape()) != (2 * n, k) or source.get_dtype() != "BF16":
            raise ValueError(f"Expected a BF16 {key} of shape {(2 * n, k)}")
        for first in range(0, n, 2048):
            last = min(first + 2048, n)
            weight[:, first:last].copy_(source[rank * n + first:rank * n + last].T)


def fp32_error(torch, actual, reference, atol, rtol):
    ratio = (actual.float() - reference).abs() / (atol + rtol * reference.abs())
    return ratio.nan_to_num(nan=float("inf"), posinf=float("inf")).amax()


def check_output(torch, x, weight, out, guard, rows, columns, atol, rtol):
    for first, chunk in enumerate(out.split(256)):
        if not torch.isfinite(chunk).all().item():
            raise RuntimeError(f"Nonfinite or unwritten output starting at M row {first * 256}")
    if not torch.isnan(guard).all().item():
        raise RuntimeError("The kernel wrote beyond the declared output rows")

    # Check the entire vocabulary near the address seam and at the last rows.
    sampled_x = x.index_select(0, rows).float()
    sampled_out = out.index_select(0, rows)
    errors = []
    for first in range(0, weight.size(1), 8192):
        last = min(first + 8192, weight.size(1))
        wanted = sampled_x @ weight[:, first:last].float()
        errors.append(fp32_error(torch, sampled_out[:, first:last], wanted, atol, rtol))

    # Check the entire M range at sampled vocabulary columns and dispatch cuts.
    sampled_weight = weight.index_select(1, columns).float()
    for first in range(0, x.size(0), 1024):
        last = first + 1024
        wanted = x[first:last].float() @ sampled_weight
        actual = out[first:last].index_select(1, columns)
        errors.append(fp32_error(torch, actual, wanted, atol, rtol))
    error = torch.stack(errors).amax().item()
    if error > 1:
        raise RuntimeError(f"FP32 tolerance exceeded (error / bound = {error:.5g})")
    return error


def validate_shape(torch, direct_x, head, x, y, stream, atol, rtol, seam):
    m, n = x.size(0), y.size(1)
    out, guard = y[:m], y[m:m + 1]
    weight = head.weight
    route = head.route(m)
    x_ptr, y_ptr = x.data_ptr(), out.data_ptr()
    # Include both sides of the linear-element seam and the final two rows.
    landmarks = (0, 256, 512, m // 2, seam, m)
    sampled_rows = {(m - 1) * i // 23 for i in range(24)}
    sampled_rows.update(row for edge in landmarks for row in range(edge - 2, edge + 2) if 0 <= row < m)
    rows = torch.tensor(sorted(sampled_rows), device=x.device)
    edges = {0, 16, 32, 64, 128, 256, 512, n // 2, n}
    if route in direct_x.ROC_INDEXED_COLUMNS:
        edges.update(start for start, _, _ in direct_x.roc_indexed_columns(route))
    elif route in direct_x.ROC_COLUMN_ROUTES:
        edges.update(start for start, _ in direct_x.roc_column_ranges(route))
    sampled_columns = set(range(m % 631, n, 1279))
    sampled_columns.update(col for edge in edges for col in range(edge - 2, edge + 2) if 0 <= col < n)
    columns = torch.tensor(sorted(sampled_columns), device=x.device)

    def run():
        result = head(x, out=out)
        if (result.data_ptr() != y_ptr or result.shape != (m, n) or result.stride() != (n, 1)
                or result.dtype != torch.bfloat16 or x.data_ptr() != x_ptr or head.weight is not weight):
            raise RuntimeError("Public dispatch changed an operand or did not use the supplied output")

    run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        run()
    finally:
        graph.capture_end()

    errors = []
    for sign in (1, -1):
        if sign < 0:
            x.neg_()
        try:
            out.fill_(float("nan"))
            guard.fill_(float("nan"))
            graph.replay()
            errors.append(check_output(torch, x, weight, out, guard, rows, columns, atol, rtol))
        finally:
            if sign < 0:
                x.neg_()
    print(f"M={m} {route}: 2 input checks passed (max FP32 error ratio {max(errors):.5g})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=selected_shapes, default=DEFAULT_SHAPES, help="Comma-separated M values")
    parser.add_argument("--device", type=int, default=0, help="Logical device index after filtering")
    parser.add_argument("--seed", type=int, default=5314429)
    parser.add_argument("--checkpoint", type=Path, help="Qwen3.8-27B checkpoint; defaults to synthetic BF16")
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0, help="Shard when --checkpoint is given")
    args = parser.parse_args()

    import torch

    from . import direct_x
    from .validate import ATOL, INT32_M, RTOL

    if not all(1 <= m <= direct_x.MAX_DIRECT_M for m in args.m):
        parser.error(f"--m must be in 1..{direct_x.MAX_DIRECT_M}")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    k, n = direct_x.K, direct_x.N
    stream = torch.cuda.Stream(device=device)
    with torch.no_grad(), torch.cuda.stream(stream):
        weight = torch.empty((k, n), dtype=torch.bfloat16, device=device)
        if args.checkpoint is None:
            weight.normal_()
        else:
            load_checkpoint(weight, args.checkpoint, args.rank)
        before = torch.cuda.memory_allocated(device)
        head = direct_x.DirectXLMHead(weight)
        if head.weight is not weight or torch.cuda.memory_allocated(device) != before:
            raise RuntimeError("DirectXLMHead did not retain just the supplied KN weight")

        x = torch.empty((max(args.m), k), dtype=weight.dtype, device=device).normal_()
        y = torch.empty((max(args.m) + 1, n), dtype=weight.dtype, device=device)
        for m in args.m:
            validate_shape(torch, direct_x, head, x[:m], y, stream, ATOL, RTOL, INT32_M)
        stream.synchronize()


if __name__ == "__main__":
    main()
