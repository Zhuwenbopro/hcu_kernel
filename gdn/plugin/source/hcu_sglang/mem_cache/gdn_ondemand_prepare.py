import logging
import os

import torch

from . import gdn_ondemand_state as ownership

log = logging.getLogger(__name__)
GRID = 256
STATIC_POOL_REQUIRED = (
    "On-demand GDN checkpoints require a static Mamba slot pool "
    "with physical slot IDs (--enable-unified-memory is unsupported)"
)


def enabled():
    return os.environ.get("HCU_GDN_ONDEMAND_CHECKPOINT") == "1"


def validate_config(config):
    from sglang.srt.runtime_context import get_exec, get_memory, get_parallel, get_schedule, get_spec, mamba_track_grid

    if get_memory().enable_unified_memory:
        raise ValueError(STATIC_POOL_REQUIRED)

    mamba, parallel, schedule, spec = get_exec().mamba, get_parallel(), get_schedule(), get_spec()
    if (not mamba.enable_mamba_extra_buffer_lazy or schedule.disable_overlap_schedule
            or schedule.page_size != 64 or mamba_track_grid(64) != GRID
            or mamba.mamba_track_interval != GRID or mamba.enable_int8_mamba_checkpoint
            or parallel.attn_tp_size != 2 or config.pp_size != 1 or parallel.attn_dcp_size != 1
            or str(getattr(spec.speculative_algorithm, "name", spec.speculative_algorithm)).upper() not in ("EAGLE", "NEXTN")
            or spec.speculative_num_steps != 3 or spec.speculative_eagle_topk != 1
            or spec.speculative_num_draft_tokens != 4
            or getattr(schedule, "enable_mixed_chunk", False)):
        raise ValueError("On-demand checkpoints require TP2 PP1 NEXTN 3/1/4, page64 grid256, "
                         "FP32 checkpoints and overlapped extra_buffer_lazy without mixed-chunk decode")


def around_ratio(original, config):
    ratio = original(config)
    if config.is_draft_worker or config.hybrid_gdn_config is None:
        return ratio
    validate_config(config)
    return max(1, ratio - 1)


def after_req_pool_init(result, pool, *args, **kwargs):
    if getattr(pool.mamba_pool, "log4_enabled", False):
        if pool.mamba_v2p_table is not None or not pool.mamba_translate_is_fusable:
            raise ValueError(STATIC_POOL_REQUIRED)
        pool.hcu_gdn_ondemand = True
        pool.mamba_initial_tracking_slots = 0
        pool.hcu_untracked_row = torch.tensor([-1], device=pool.device, dtype=torch.int64)
        log.info("HCU_GDN_ONDEMAND_CHECKPOINT enabled initial_tracking_slots=0 grid=%d", GRID)
    return result


def around_allocate_tracking(original, pool, req):
    if not getattr(pool, "hcu_gdn_ondemand", False):
        return original(pool, req)
    ownership.begin(req)
    req.kv.mamba_ping_pong_track_buffer = pool.hcu_untracked_row.expand(
        pool.mamba_ping_pong_track_buffer_size
    ).clone()
    req.kv.mamba_next_track_idx = 0
    req.kv.mamba_last_track_idx = 0
    req.kv.mamba_prev_track_seqlen = None
    req.kv.mamba_last_track_seqlen = None


def track_pool(batch):
    pool = batch.req_to_token_pool
    return pool if getattr(pool, "hcu_gdn_ondemand", False) else None


def prefill_target(prefix, end, branch, chunk):
    latest = end // GRID * GRID
    if branch is not None and prefix < branch <= latest and branch % GRID == 0:
        latest = branch
    if latest <= prefix or (latest - prefix) % chunk:
        return None
    return latest


def verify_target(committed, steps):
    boundary = (committed // GRID + 1) * GRID
    return boundary if committed + 2 * steps >= boundary else None


def release_unsubmitted(batch):
    pending = getattr(batch, "_hcu_unsubmitted_leases", None)
    if pending is not None:
        for lease in pending:
            if lease is not None:
                ownership.discard(lease, reason="batch_replaced_before_launch")
        batch._hcu_unsubmitted_leases = None


def set_plan(batch, rows, phase):
    plan = tuple(rows)
    batch.mamba_lazy_spec_track_positions_cpu = plan
    batch._hcu_unsubmitted_leases = plan
    batch._hcu_plan_phase = phase


def track_slots(pool, plan):
    if not any(lease is not None for lease in plan):
        return None
    return torch.cat([pool.hcu_untracked_row if lease is None else lease.slot for lease in plan])


def around_prefill(original, batch):
    pool = track_pool(batch)
    if pool is None:
        return original(batch)
    release_unsubmitted(batch)
    batch._hcu_prefill_rows = []
    try:
        result = original(batch)
        rows = batch._hcu_prefill_rows
        if len(rows) != len(batch.reqs):
            raise RuntimeError("Prefill checkpoint rows were not prepared for the complete batch")
        slots = track_slots(pool, rows)
        if slots is not None:
            batch.mamba_track_indices = slots
        set_plan(batch, rows, "prefill")
    except BaseException:
        for lease in batch._hcu_prefill_rows:
            if lease is not None:
                ownership.discard(lease, reason="prefill_prepare_failed")
        raise
    finally:
        del batch._hcu_prefill_rows
    return result


def around_prefill_row(original, batch, req):
    pool = track_pool(batch)
    if pool is None:
        return original(batch, req)
    from sglang.srt.managers.schedule_batch import _MambaRadixCacheV2TrackEntry
    from sglang.srt.runtime_context import mamba_cache_chunk_size

    depth = prefill_target(req.prefix_len, req.extend_end, req.mamba_branching_seqlen,
                           mamba_cache_chunk_size())
    lease = ownership.reserve(pool, req, depth, phase="prefill", tree_cache=batch.tree_cache) if depth is not None else None
    batch._hcu_prefill_rows.append(lease)
    if lease is None:
        return _MambaRadixCacheV2TrackEntry(False, -1, -1)
    encoded = depth if depth == req.extend_end else depth + 1
    return _MambaRadixCacheV2TrackEntry(True, -1, encoded)


def around_spec_prepare(original, batch, mamba_track_interval, max_draft_tokens):
    pool = track_pool(batch)
    if pool is None:
        return original(batch, mamba_track_interval, max_draft_tokens)
    if mamba_track_interval != GRID or max_draft_tokens != 4:
        raise ValueError("On-demand VERIFY requires grid256 with four candidate positions")
    release_unsubmitted(batch)
    rows = []
    try:
        for req in batch.reqs:
            depth = verify_target(req.kv.kv_committed_len, max_draft_tokens)
            rows.append(ownership.reserve(pool, req, depth, tree_cache=batch.tree_cache) if depth is not None else None)
    except BaseException:
        for lease in rows:
            if lease is not None:
                ownership.discard(lease, reason="verify_prepare_failed")
        raise
    set_plan(batch, rows, "verify")


def around_track_indices(original, batch, track_positions=None):
    pool = track_pool(batch)
    if pool is None:
        return original(batch, track_positions)
    plan = track_positions if track_positions is not None else batch.mamba_lazy_spec_track_positions_cpu
    if plan is None or len(plan) != len(batch.reqs):
        raise RuntimeError("VERIFY needs a frozen checkpoint plan for each batch row")
    active = [lease if ownership.active(req, lease) else None
              for req, lease in zip(batch.reqs, plan, strict=True)]
    batch.mamba_track_indices = track_slots(pool, active)
    batch.mamba_track_buffer_indices = None


def around_run_batch(original, scheduler, batch, *args, **kwargs):
    pool = track_pool(batch)
    if pool is not None:
        pool._gdn_checkpoint_forward_stream = scheduler.forward_stream
    pending = getattr(batch, "_hcu_unsubmitted_leases", None)
    if pending is None:
        return original(scheduler, batch, *args, **kwargs)
    if batch._hcu_plan_phase == "prefill":
        current = [lease if ownership.active(req, lease) else None
                   for req, lease in zip(batch.reqs, pending, strict=True)]
        if any(old is not new for old, new in zip(pending, current)):
            set_plan(batch, current, "prefill")
            restore_prefill_metadata(batch, current)
    result = original(scheduler, batch, *args, **kwargs)
    if batch._hcu_plan_phase == "prefill":
        ownership.launched(batch._hcu_unsubmitted_leases)
    batch._hcu_unsubmitted_leases = None
    return result


def restore_prefill_metadata(batch, rows):
    mask = [lease is not None for lease in rows]
    encoded = [
        -1 if lease is None else lease.depth + int(lease.depth != req.extend_end)
        for lease, req in zip(rows, batch.reqs, strict=True)
    ]
    batch.mamba_prefill_track_mask_cpu = mask
    batch.mamba_track_seqlens_cpu = encoded
    batch.mamba_track_mask = torch.tensor(mask, dtype=torch.bool, device=batch.device)
    batch.mamba_track_seqlens = torch.tensor(encoded, dtype=torch.int64, device=batch.device)
    slots = track_slots(batch.req_to_token_pool, rows)
    batch.mamba_track_indices = slots if slots is not None else batch.req_to_token_pool.hcu_untracked_row.expand(len(rows))


def around_filter(original, batch, *args, **kwargs):
    plan = getattr(batch, "_hcu_unsubmitted_leases", None)
    if plan is None:
        return original(batch, *args, **kwargs)
    old = dict(zip(map(id, batch.reqs), plan, strict=True))
    result = original(batch, *args, **kwargs)
    remaining = [old.pop(id(req)) for req in batch.reqs]
    set_plan(batch, remaining, batch._hcu_plan_phase)
    if batch._hcu_plan_phase == "prefill":
        restore_prefill_metadata(batch, remaining)
    for lease in old.values():
        if lease is not None:
            ownership.discard(lease, reason="request_filtered_before_launch")
    return result


def around_merge(original, batch, other, *args, **kwargs):
    left = getattr(batch, "_hcu_unsubmitted_leases", None)
    right = getattr(other, "_hcu_unsubmitted_leases", None)
    if left is None and right is None:
        return original(batch, other, *args, **kwargs)
    new_plan = (left or (None,) * len(batch.reqs)) + (right or (None,) * len(other.reqs))
    result = original(batch, other, *args, **kwargs)
    other._hcu_unsubmitted_leases = None
    phase = batch._hcu_plan_phase if left is not None else other._hcu_plan_phase
    set_plan(batch, new_plan, phase)
    if phase == "prefill":
        restore_prefill_metadata(batch, new_plan)
    return result


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    pool = "sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool."
    batch = "sglang.srt.managers.schedule_batch.ScheduleBatch."
    registry = (
        ("sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._calculate_mamba_ratio", around_ratio),
        (pool + "_alloc_ping_pong_buffer", around_allocate_tracking),
        (batch + "prepare_for_extend", around_prefill),
        (batch + "_mamba_radix_cache_v2_req_prepare_for_extend", around_prefill_row),
        (batch + "mamba_lazy_spec_prepare", around_spec_prepare),
        ("sglang.srt.managers.schedule_batch.set_mamba_track_indices_from_reqs", around_track_indices),
        ("sglang.srt.managers.scheduler.Scheduler.run_batch", around_run_batch),
        (batch + "filter_batch", around_filter),
        (batch + "merge_batch", around_merge),
    )
    HookRegistry.register(pool + "__init__", after_req_pool_init, HookType.AFTER)
    for target, hook in registry:
        HookRegistry.register(target, hook, HookType.AROUND)
    ownership.register_hooks()
