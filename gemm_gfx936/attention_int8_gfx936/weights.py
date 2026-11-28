"""Load the two TP2 slices of a Qwen3.8-27B channel-INT8 checkpoint."""

from contextlib import ExitStack
import json
from pathlib import Path

import torch


K = 5120
PROJECTIONS = {
    8192: (0, "linear_attn", (
        ("in_proj_qkv", (2048, 2048, 6144)),
        ("in_proj_z", (6144,)),
    )),
    7168: (3, "self_attn", (
        ("q_proj", (12288,)),
        ("k_proj", (1024,)),
        ("v_proj", (1024,)),
    )),
}


def load_weights(model_dir, n, layers, count):
    """Return (label, W[N,K], scale_w[N,1]) CPU tensors in each TP2 rank's output order."""
    from safetensors import safe_open

    default_layer, module, projection = PROJECTIONS[n]
    layers = list(layers or (default_layer,))
    cases = [(layer, rank) for layer in layers for rank in (0, 1)]
    if not 1 <= count <= len(cases):
        raise ValueError(f"Requested {count} weights from {len(cases)} layer/rank pairs. Add --layers.")

    directory = Path(model_dir)
    index = directory / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    result = []
    with ExitStack() as stack:
        shards = {}

        def tensor_slice(name):
            file = directory / weight_map[name]
            if file not in shards:
                shards[file] = stack.enter_context(safe_open(str(file), framework="pt", device="cpu"))
            return shards[file].get_slice(name)

        for layer, rank in cases[:count]:
            prefix = f"model.language_model.layers.{layer}.{module}"
            weight_parts, scale_parts = [], []
            for name, segments in projection:
                w = tensor_slice(f"{prefix}.{name}.weight")
                sw = tensor_slice(f"{prefix}.{name}.weight_scale")
                width = sum(segments)
                if tuple(w.get_shape()) != (width, K):
                    raise ValueError(f"Invalid shape for {prefix}.{name}.weight: {w.get_shape()}")
                if tuple(sw.get_shape()) not in ((width,), (width, 1)):
                    raise ValueError(f"Expected one scale per output channel for {prefix}.{name}")
                offset = 0
                for size in segments:
                    half = size // 2
                    begin = offset + rank * half
                    end = begin + half
                    weight_parts.append(w[begin:end, :])
                    scale_parts.append(sw[begin:end].reshape(half, 1))
                    offset += size
            weight = torch.cat(weight_parts, dim=0).contiguous()
            scale = torch.cat(scale_parts, dim=0).to(torch.float32).contiguous()
            if weight.shape != (n, K) or weight.dtype != torch.int8 or scale.shape != (n, 1):
                raise ValueError(f"Expected INT8 W[{n},{K}] and FP32 scale[{n},1] at layer {layer}")
            result.append((f"layer{layer}/rank{rank}", weight, scale))
    return result
