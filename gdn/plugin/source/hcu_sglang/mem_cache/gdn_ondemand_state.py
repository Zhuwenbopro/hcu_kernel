from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from time import perf_counter_ns

log = logging.getLogger(__name__)
_counts = Counter()
_scope = ContextVar("gdn_checkpoint_scheduler", default=None)


@dataclass(eq=False)
class Epoch:
    leases: dict = field(default_factory=dict)
    ready: object = None


@dataclass(frozen=True, eq=False)
class Lease:
    epoch: Epoch
    pool: object
    slot: object
    depth: int
    phase: str


@dataclass
class ScheduleFence:
    stream: object
    fenced: bool = False


def counters():
    result = dict(_counts)
    result["outstanding_leases"] = _counts["reserved"] - _counts["leases_finished"]
    return result


def count(event):
    _counts[event] += 1
    if event in ("tree_inserted", "duplicate", "allocation_miss", "epoch_closed"):
        n = _counts[event]
        if n & (n - 1) == 0:
            log.info("HCU GDN on-demand checkpoint ownership %s", counters())


@contextmanager
def scheduled(stream):
    token = _scope.set(ScheduleFence(stream))
    try:
        yield
    finally:
        _scope.reset(token)


def fence(pool):
    current = _scope.get()
    if current is not None and current.fenced:
        return
    stream = current.stream if current is not None else getattr(pool, "_gdn_checkpoint_forward_stream", None)
    if stream is not None:
        start = perf_counter_ns()
        stream.synchronize()
        elapsed = perf_counter_ns() - start
        _counts["forward_stream_fences"] += 1
        _counts["forward_stream_wait_ns"] += elapsed
        _counts["forward_stream_max_wait_ns"] = max(_counts["forward_stream_max_wait_ns"], elapsed)
    if current is not None:
        current.fenced = True


def evict_checkpoint(tree_cache):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    tree_cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))


def begin(req):
    old = getattr(req, "_gdn_checkpoint_epoch", None)
    if old is not None:
        raise RuntimeError("previous GDN checkpoint epoch is still active")
    req._gdn_checkpoint_epoch = Epoch()
    count("epoch_opened")


def reserve(pool, req, depth, phase="verify", *, tree_cache):
    if depth <= 0 or depth % 256 or phase not in ("prefill", "verify"):
        raise ValueError("GDN checkpoint expects a positive multiple of 256 and a known phase")
    if req.skip_radix_cache_insert or depth <= req.kv.cache_protected_len:
        return None
    epoch = req._gdn_checkpoint_epoch
    slot = pool.mamba_allocator.alloc(1)
    if slot is None:
        fence(pool)
        evict_checkpoint(tree_cache)
        _counts["eviction_attempts"] += 1
        slot = pool.mamba_allocator.alloc(1)
        if slot is not None:
            count("eviction_recovered")
    if slot is None:
        count("allocation_miss")
        return None
    lease = Lease(epoch, pool, slot, depth, phase)
    epoch.leases[lease] = "reserved"
    count("reserved")
    return lease


def terminate(lease, reason, *, free):
    epoch = lease.epoch
    if lease not in epoch.leases:
        return
    if free:
        lease.pool.mamba_allocator.free(lease.slot)
    del epoch.leases[lease]
    if epoch.ready is lease:
        epoch.ready = None
    _counts["leases_finished"] += 1
    count(reason)


def discard(lease, reason="discarded"):
    if lease is not None:
        terminate(lease, reason, free=True)


def active(req, lease):
    return (isinstance(lease, Lease) and getattr(req, "_gdn_checkpoint_epoch", None) is lease.epoch
            and lease in lease.epoch.leases)


def launched(leases):
    for lease in leases:
        if lease is not None and lease.epoch.leases.get(lease) == "reserved":
            lease.epoch.leases[lease] = "launched"


def ready(req, lease):
    epoch = lease.epoch
    if epoch.ready is not None and epoch.ready is not lease:
        raise RuntimeError("earlier GDN checkpoint has not been consumed")
    epoch.leases[lease] = "confirmed"
    epoch.ready = lease


def batch_leases(batch):
    return getattr(batch, "mamba_lazy_spec_track_positions_cpu", None) or ()


def row_lease(batch, i):
    leases = batch_leases(batch)
    return leases[i] if i < len(leases) else None


def aborting(req):
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    return isinstance(req.finished_reason, FINISH_ABORT) or isinstance(req.to_finish, FINISH_ABORT)


def close_epoch(pool, req):
    epoch = req._gdn_checkpoint_epoch
    if epoch.leases:
        fence(pool)
    for lease in tuple(epoch.leases):
        discard(lease, "epoch_cancelled")
    req._gdn_checkpoint_epoch = None
    count("epoch_closed")


def around_free(original, pool, req, mamba_ping_pong_track_buffer_to_keep=None):
    if getattr(req, "_gdn_checkpoint_epoch", None) is None:
        return original(pool, req, mamba_ping_pong_track_buffer_to_keep)
    if mamba_ping_pong_track_buffer_to_keep is not None:
        raise RuntimeError("on-demand request cannot donate a ping-pong buffer")
    close_epoch(pool, req)
    kv = req.kv
    if kv.mamba_pool_idx is None:
        raise RuntimeError("GDN live slot was already released")
    pool.mamba_allocator.free(kv.mamba_pool_idx.unsqueeze(0))
    kv.mamba_pool_idx = None
    kv.mamba_ping_pong_track_buffer = None
    kv.mamba_next_track_idx = None
    kv.mamba_last_track_idx = None
    kv.mamba_last_track_seqlen = None
    kv.mamba_prev_track_seqlen = None
    kv.mamba_cow_src_index = None
    kv.mamba_needs_clear = False


def around_result(original, scheduler, batch, result):
    with scheduled(scheduler.forward_stream):
        return original(scheduler, batch, result)


def around_verify_result(original, processor, batch, result):
    leases = tuple(l for l in batch_leases(batch) if isinstance(l, Lease))
    try:
        return original(processor, batch, result)
    finally:
        for lease in leases:
            if lease in lease.epoch.leases:
                fence(lease.pool)
                discard(lease, "unconsumed_verify")


def around_update(original, processor, req, batch, result, i, known_boundary=False):
    epoch = getattr(req, "_gdn_checkpoint_epoch", None)
    if epoch is None:
        return original(processor, req, batch, result, i, known_boundary=known_boundary)
    lease = row_lease(batch, i)
    if not active(req, lease):
        return
    crossed, depth = processor._mamba_check_track_boundary(req, batch, result, i)
    if not crossed or depth != lease.depth:
        discard(lease, "unconfirmed_verify")
        return
    if (req.is_retracted or req.skip_radix_cache_insert or aborting(req)
        or depth > req.owned_kv_len() or depth <= req.kv.cache_protected_len):
        discard(lease, "ineligible_verify")
        return
    ready(req, lease)
    if not req.finished():
        req.refresh_fill_ids()
        processor.tree_cache.checkpoint(req, up_to=depth)


def around_prefill_result(original, processor, batch, result):
    leases = batch_leases(batch)
    for req, lease in zip(batch.reqs, leases):
        if not active(req, lease) or lease.phase != "prefill":
            continue
        if req.is_retracted or aborting(req) or req.skip_radix_cache_insert:
            continue
        if lease.depth > req.kv.cache_protected_len:
            ready(req, lease)
    return original(processor, batch, result)


def around_stash(original, scheduler, req):
    epoch = getattr(req, "_gdn_checkpoint_epoch", None)
    if epoch is None:
        return original(scheduler, req)
    with scheduled(scheduler.forward_stream):
        matches = [l for l, status in epoch.leases.items()
                   if l.phase == "prefill" and status in ("launched", "confirmed")
                   and req.kv.cache_protected_len < l.depth <= req.extend_end]
        if matches and not aborting(req) and not req.is_retracted and not req.skip_radix_cache_insert:
            ready(req, max(matches, key=lambda l: l.depth))
        return original(scheduler, req)


def around_prepare(original, component, req, insert_params, token_ids_len, is_finished):
    epoch = getattr(req, "_gdn_checkpoint_epoch", None)
    if epoch is None:
        return original(component, req, insert_params, token_ids_len, is_finished)
    lease = epoch.ready
    if lease is None:
        return 0
    if (lease.depth > token_ids_len or lease.depth <= req.kv.cache_protected_len
        or aborting(req) or req.skip_radix_cache_insert):
        return 0
    if component.int8_ckpt_pool is not None:
        raise ValueError("on-demand GDN checkpoints require the canonical full-precision Mamba pool")
    fence(lease.pool)
    insert_params.mamba_value = lease.slot
    return lease.depth


def around_cleanup(original, component, req, is_finished, insert_result=None, insert_params=None):
    epoch = getattr(req, "_gdn_checkpoint_epoch", None)
    if epoch is None:
        return original(component, req, is_finished, insert_result=insert_result, insert_params=insert_params)
    lease = epoch.ready
    if lease is not None and insert_params is not None and insert_params.mamba_value is lease.slot:
        if insert_result is not None and not insert_result.mamba_exist:
            terminate(lease, "tree_inserted", free=False)
        else:
            discard(lease, "duplicate" if insert_result is not None else "declined")
    if is_finished:
        component.cache.req_to_token_pool.free_mamba_cache(req)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    proc = "sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor"
    mamba = "sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent"
    for target, fn in (
        (scheduler + ".process_batch_result", around_result),
        (scheduler + ".stash_chunked_request", around_stash),
        (proc + ".process_batch_result_decode", around_verify_result),
        (proc + ".process_batch_result_prefill", around_prefill_result),
        (proc + "._mamba_prefix_cache_update", around_update),
        (mamba + ".prepare_for_caching_req", around_prepare),
        (mamba + ".cleanup_after_caching_req", around_cleanup),
        ("sglang.srt.mem_cache.memory_pool.HybridReqToTokenPool.free_mamba_cache", around_free),
    ):
        HookRegistry.register(target, fn, HookType.AROUND)
