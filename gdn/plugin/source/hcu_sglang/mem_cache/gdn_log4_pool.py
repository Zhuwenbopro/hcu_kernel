from dataclasses import dataclass
import logging
import os

import torch
from sglang.srt.mem_cache.memory_pool import MambaPool

logger = logging.getLogger(__name__)


def enabled():
    return os.environ.get("HCU_GDN_LOG4", "0") == "1"


@dataclass(kw_only=True, frozen=True)
class Log4State(MambaPool.SpeculativeState):
    log4_k: torch.Tensor
    log4_delta: torch.Tensor
    log4_decay: torch.Tensor


def check_geometry(params, steps, topk):
    shape = params.shape
    if (params.is_kda or steps != 4 or topk not in (1, None)
        or tuple(shape.temporal) != (24, 128, 128)
        or len(shape.conv) != 1 or tuple(shape.conv[0]) != (5120, 3)
        or getattr(shape, "num_k_heads_per_tp", 8) != 8
        or params.dtype.temporal != torch.float32 or params.dtype.conv != torch.bfloat16):
        raise ValueError("HCU_GDN_LOG4 requires linear VERIFY4, BF16 conv[5120,3] and FP32 GDN state[24,128,128] on each TP rank")


def allocate_records(layers, slots, device):
    shape = (layers, slots, 4)
    return dict(
        log4_k=torch.empty((*shape, 8, 128), dtype=torch.float32, device=device),
        log4_delta=torch.empty((*shape, 24, 128), dtype=torch.float32, device=device),
        log4_decay=torch.empty((*shape, 24), dtype=torch.float32, device=device),
    )


def scratch_bytes_per_layer():
    records = 4 * (8 * 128 + 24 * 128 + 24) * 4
    conv = 5120 * 6 * 2
    return records + conv


def scratch_rows(slots, ratio, max_requests):
    admission_cap = slots // ratio
    return min(admission_cap, max_requests) if max_requests is not None else admission_cap


def charged_bytes(slots, ratio, max_requests, persistent_bytes, scratch_bytes):
    scratch_slots = scratch_rows(slots, ratio, max_requests)
    return (slots + 1) * persistent_bytes + (scratch_slots + 1) * scratch_bytes


def around_memory_budget(original, config, total_rest_memory):
    if not enabled() or config.is_draft_worker:
        return original(config, total_rest_memory)
    from sglang.srt.runtime_context import get_context, get_exec, get_memory, get_schedule, get_spec
    mamba = get_exec().mamba
    spec = get_spec()
    schedule = get_schedule()
    tracking_supported = (
        mamba.enable_mamba_extra_buffer_lazy and not schedule.disable_overlap_schedule
    ) or (
        mamba.enable_mamba_extra_buffer and not mamba.enable_mamba_extra_buffer_lazy
        and schedule.disable_overlap_schedule
    )
    if (config.hybrid_gdn_config is None or config.pp_size != 1 or
        get_memory().disable_radix_cache or not tracking_supported or
        mamba.enable_linear_replayssm or mamba.enable_linear_replayssm_spec or
        schedule.page_size != 64):
        raise ValueError("HCU_GDN_LOG4 requires PP1 GDN with page_size 64 and extra_buffer_lazy (overlap) or extra_buffer (synchronous)")
    params = config.mambaish_config.mamba2_cache_params
    check_geometry(params, spec.speculative_num_draft_tokens, spec.speculative_eagle_topk)
    persistent_bytes = int(params.mamba_cache_per_req + config.extra_mamba_cache_bytes_per_req)
    scratch_bytes = scratch_bytes_per_layer() * len(params.layers)
    ratio = config._calculate_mamba_ratio()
    max_requests = schedule.max_running_requests
    if max_requests is not None:
        max_requests //= config.attn_dp_size
    if schedule.max_mamba_cache_size is not None:
        slots = schedule.max_mamba_cache_size // config.attn_dp_size
        source = "mamba_pool.per_dp_shard"
    else:
        budget = int(total_rest_memory * (1 << 30) * schedule.mamba_full_memory_ratio
                     / (1 + schedule.mamba_full_memory_ratio))
        lo, hi = 0, max(0, budget // persistent_bytes)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if charged_bytes(mid, ratio, max_requests, persistent_bytes, scratch_bytes) <= budget:
                lo = mid
            else:
                hi = mid - 1
        slots = lo
        source = "mamba_pool.memory_budget_spec"
    if slots < ratio:
        raise ValueError("insufficient memory for one GDN request and its radix/verify slots")
    get_context().override(source, max_mamba_cache_size=slots)
    charged = charged_bytes(slots, ratio, max_requests, persistent_bytes, scratch_bytes)
    logger.info("HCU GDN LOG4 budget: persistent_slots=%d scratch_slots=%d layers=%d "
                "bytes_per_scratch_slot_layer=%d charged_bytes=%d", slots + 1,
                scratch_rows(slots, ratio, max_requests) + 1, len(params.layers), scratch_bytes_per_layer(), charged)
    return total_rest_memory - charged / (1 << 30)
