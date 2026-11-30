import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import gdn_ondemand_state as state


class Allocator:
    def __init__(self, n=3):
        self.available = list(range(1, n+1))
        self.held = set()

    def alloc(self, n):
        assert n == 1
        if not self.available:
            return None
        value = self.available.pop(0)
        self.held.add(value)
        return [value]

    def free(self, slot):
        value, = slot
        self.held.remove(value)
        self.available.append(value)


def pending_rows(*values):
    return NS(mamba_lazy_spec_track_positions_cpu=values)


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        state._counts.clear()
        self.pool = NS(mamba_allocator=Allocator(), mamba_pool=NS(device="cpu"))
        self.stream = Mock()
        self.tree = Mock()
        self.req = self.new_request()
        self.abort = patch.object(state,"aborting",return_value=False)
        self.abort.start()
        self.addCleanup(self.abort.stop)
        self.ctx = state.scheduled(self.stream)
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        self.component = NS(int8_ckpt_pool=None,cache=NS(req_to_token_pool=self.pool))

    def new_request(self):
        req = NS(kv=NS(cache_protected_len=0), skip_radix_cache_insert=False,
                 is_retracted=False, finished=lambda:False, owned_kv_len=lambda:4096,
                 refresh_fill_ids=Mock(), extend_end=512)
        state.begin(req)
        return req

    def reserve(self, depth=256, req=None, phase="verify"):
        return state.reserve(self.pool,req or self.req,depth,phase,tree_cache=self.tree)

    def write(self, req, lease, duplicate=False, reject=False):
        state.ready(req,lease)
        insert = NS(mamba_value=None)
        self.assertEqual(state.around_prepare(None,self.component,req,insert,lease.depth,False),lease.depth)
        self.assertIs(insert.mamba_value,lease.slot)
        result = None if reject else NS(mamba_exist=duplicate)
        state.around_cleanup(None,self.component,req,False,insert_result=result,insert_params=insert)

    def test_independent_overlap_no_cross_followed_by_cross(self):
        a = self.reserve()
        b = self.reserve()
        self.assertIsNot(a.slot,b.slot)
        proc = NS(_mamba_check_track_boundary=lambda *args: (False,0))
        state.around_update(None,proc,self.req,pending_rows(a),object(),0)
        self.assertNotIn(a,a.epoch.leases)
        self.assertIn(b,b.epoch.leases)
        self.write(self.req,b)
        self.assertEqual(self.pool.mamba_allocator.held,set(b.slot))
        self.assertEqual(state.counters()["outstanding_leases"],0)

    def test_two_requests_share_node_without_overwrite_or_double_free(self):
        r2 = self.new_request()
        a,b = self.reserve(),self.reserve(req=r2)
        self.write(self.req,a)
        self.write(r2,b,duplicate=True)
        self.stream.synchronize.assert_called_once()
        self.assertEqual(self.pool.mamba_allocator.held,set(a.slot))
        self.assertEqual((state.counters()["tree_inserted"],state.counters()["duplicate"]),(1,1))
        state.discard(b)

    def test_abort_reuse_epoch_does_not_publish_previous_row(self):
        old = self.reserve()
        state.close_epoch(self.pool,self.req)
        state.begin(self.req)
        current = self.reserve()
        self.assertFalse(state.active(self.req,old))
        proc = Mock()
        state.around_update(None,proc,self.req,pending_rows(old),None,0)
        proc._mamba_check_track_boundary.assert_not_called()
        self.assertIn(current,current.epoch.leases)
        self.assertEqual(state.counters()["epoch_cancelled"],1)

    def test_declined_insert_and_admission_miss(self):
        a=self.reserve()
        self.write(self.req,a,reject=True)
        self.assertEqual(self.pool.mamba_allocator.held,set())
        self.pool.mamba_allocator=Allocator(1)
        b=self.reserve()
        with patch.object(state,"evict_checkpoint") as evict:
            self.assertIsNone(self.reserve())
            evict.assert_called_once_with(self.tree)
        self.assertIn(b,b.epoch.leases)
        self.assertEqual(state.counters()["allocation_miss"],1)

    def test_valid_eviction_retries_without_stealing_pending(self):
        self.pool.mamba_allocator=Allocator(2)
        published = self.reserve()
        self.write(self.req,published)
        pending = self.reserve()
        with patch.object(state,"evict_checkpoint",side_effect=lambda tree:self.pool.mamba_allocator.free(published.slot)):
            acquired=self.reserve()
        self.assertEqual(acquired.slot,published.slot)
        self.assertNotEqual(acquired.slot,pending.slot)
        self.assertEqual(state.counters()["eviction_recovered"],1)
        self.assertEqual(state.counters()["outstanding_leases"],2)

    def test_result_must_match_depth_and_committed_tokens(self):
        proc = Mock()
        proc._mamba_check_track_boundary.return_value=True,256
        for i,depth in enumerate((512,256)):
            lease=self.reserve(depth)
            self.req.owned_kv_len=lambda:255
            state.around_update(None,proc,self.req,pending_rows(lease),None,0)
            self.assertNotIn(lease,lease.epoch.leases)
        proc.tree_cache.checkpoint.assert_not_called()
        self.req.owned_kv_len=lambda:256
        lease=self.reserve()
        state.around_update(None,proc,self.req,pending_rows(lease),None,0)
        proc.tree_cache.checkpoint.assert_called_once_with(self.req,up_to=256)
        self.assertIs(self.req._gdn_checkpoint_epoch.ready,lease)

    def test_chunk_stash_selects_only_materialized_prefill(self):
        a=self.reserve(256,phase="prefill")
        b=self.reserve(512,phase="verify")
        native=Mock()
        state.around_stash(native,NS(forward_stream=self.stream),self.req)
        self.assertIsNone(self.req._gdn_checkpoint_epoch.ready)
        state.launched((a,))
        state.around_stash(native,NS(forward_stream=self.stream),self.req)
        self.assertIs(self.req._gdn_checkpoint_epoch.ready,a)
        self.assertEqual(b.epoch.leases[b],"reserved")

    def test_stopped_row_does_not_transfer_uncovered_boundary(self):
        lease=self.reserve()
        state.ready(self.req,lease)
        params=NS(mamba_value=None)
        self.assertEqual(state.around_prepare(None,self.component,self.req,params,255,True),0)
        self.assertIsNone(params.mamba_value)
        self.pool.free_mamba_cache=lambda req:state.close_epoch(self.pool,req)
        state.around_cleanup(None,self.component,self.req,True,insert_params=params)
        self.assertEqual(self.pool.mamba_allocator.held,set())

    def test_feature_off_preserves_upstream_paths(self):
        req=NS()
        orig=Mock(return_value=117)
        self.assertEqual(state.around_prepare(orig,self.component,req,None,15,False),117)
        self.assertEqual(state.around_free(orig,self.pool,req),117)
