from types import SimpleNamespace as S
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from hcu_sglang.mem_cache import gdn_ondemand_prepare as prep
from hcu_sglang.mem_cache import gdn_ondemand_state as state
from sglang.srt.layers.attention.mamba.prefill_track_metadata import build_prefill_track_plan
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool


class OnDemandPrepareTests(TestCase):
    def setUp(self):
        self.pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
        ReqToTokenPool.__init__(self.pool, size=4, max_context_len=1024, device="cpu",
                                enable_memory_saver=False)
        self.pool.mamba_allocator = MambaSlotAllocator(8, "cpu")
        self.pool.mamba_pool = S(log4_enabled=True, replayssm_write_pos=None, device="cpu")
        self.pool.enable_mamba_extra_buffer = True
        self.pool.enable_mamba_extra_buffer_lazy = True
        self.pool.mamba_ping_pong_track_buffer_size = 2
        self.pool.mamba_initial_tracking_slots = 1
        self.pool.req_index_to_mamba_index_mapping = torch.zeros(5, dtype=torch.int32)
        self.pool.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros((5,2), dtype=torch.int64)
        prep.after_req_pool_init(None,self.pool)
        self.pool._alloc_ping_pong_buffer = lambda req: prep.around_allocate_tracking(None,self.pool,req)
        self.tree = S()

    def req(self, start=0, end=0, committed=0, branch=None):
        req=S(kv=ReqKvInfo(), skip_radix_cache_insert=False, prefix_len=start,
              extend_end=end, mamba_branching_seqlen=branch)
        self.pool.alloc([req])
        req.kv.kv_committed_len=committed
        return req

    def batch(self,*reqs):
        return S(reqs=list(reqs),req_to_token_pool=self.pool,device="cpu",tree_cache=self.tree)

    def test_public_allocator_only_charges_one_live_slot_and_reuses_chunk(self):
        req=self.req()
        self.assertEqual(self.pool.mamba_allocator.available_size(),7)
        self.assertEqual(self.pool.mamba_initial_tracking_slots,0)
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(),[-1,-1])
        self.assertEqual(self.pool.req_index_to_mamba_ping_pong_track_buffer_mapping[req.kv.req_pool_idx].tolist(),[-1,-1])
        req.kv.kv_allocated_len=64
        self.pool.alloc([req])
        self.assertEqual(self.pool.mamba_allocator.available_size(),7)

    def test_prefill_final_and_intermediate_states_use_native_plan(self):
        reqs=(self.req(0,255),self.req(0,513),self.req(256,769,branch=512),self.req(0,256))
        batch=self.batch(*reqs)
        def prepare(batch):
            rows=[prep.around_prefill_row(None,batch,req) for req in batch.reqs]
            batch.mamba_prefill_track_mask_cpu=[r.track_mask for r in rows]
            batch.mamba_track_seqlens_cpu=[r.track_seqlen for r in rows]
        with patch("sglang.srt.runtime_context.mamba_cache_chunk_size",return_value=64):
            prep.around_prefill(prepare,batch)
        leases=batch.mamba_lazy_spec_track_positions_cpu
        self.assertEqual([l.depth if l else None for l in leases],[None,512,512,256])
        self.assertEqual(batch.mamba_track_indices.tolist(),[-1]+[l.slot.item() for l in leases[1:]])
        self.assertEqual(batch.mamba_track_seqlens_cpu,[-1,513,513,256])
        native=build_prefill_track_plan(batch.mamba_prefill_track_mask_cpu,batch.mamba_track_seqlens_cpu,
                                        [r.extend_end-r.prefix_len for r in reqs],
                                        [r.prefix_len for r in reqs],64, mamba2=False)
        self.assertEqual(list(native.final_rows),[3])
        self.assertEqual(list(native.h_rows),[1,2])

    def test_absolute_grid_branches_and_nonextractable_chunk(self):
        for start,end,branch,want in [(0,64,None,None),(64,255,None,None),(64,256,None,256),
                                    (64,769,128,768),(256,800,512,512),(300,768,None,None),
                                    (256,256,256,None)]:
            with self.subTest(start=start,end=end,branch=branch):
                self.assertEqual(prep.prefill_target(start,end,branch,64),want)

    def test_verify_has_distinct_wave_slots_and_suppresses_inactive_epoch(self):
        early=self.req(committed=247)
        near=self.req(committed=248)
        batch=self.batch(early,near)
        prep.around_spec_prepare(None,batch,256,4)
        one=batch.mamba_lazy_spec_track_positions_cpu
        self.assertIsNone(one[0])
        self.assertEqual(one[1].depth,256)
        prep.around_track_indices(None,batch,batch.mamba_lazy_spec_track_positions_cpu)
        self.assertEqual(batch.mamba_track_indices.tolist(),[-1,one[1].slot.item()])
        prep.around_run_batch(lambda owner,b:None,S(forward_stream=None),batch)
        prep.around_spec_prepare(None,batch,256,4)
        two=batch.mamba_lazy_spec_track_positions_cpu
        self.assertNotEqual(one[1].slot.item(),two[1].slot.item())
        self.assertTrue(state.active(near,one[1]))
        state.discard(two[1])
        prep.around_track_indices(None,batch,batch.mamba_lazy_spec_track_positions_cpu)
        self.assertIsNone(batch.mamba_track_indices)

    def test_filter_reorder_and_rollback_only_unsubmitted(self):
        a,b=self.req(committed=252),self.req(committed=254)
        batch=self.batch(a,b)
        prep.around_spec_prepare(None,batch,256,4)
        old=batch.mamba_lazy_spec_track_positions_cpu
        prep.around_filter(lambda x:setattr(x,"reqs",[b]),batch)
        self.assertEqual(batch.mamba_lazy_spec_track_positions_cpu,(old[1],))
        self.assertFalse(state.active(a,old[0]))
        self.assertTrue(state.active(b,old[1]))
        prep.release_unsubmitted(batch)
        self.assertFalse(state.active(b,old[1]))

    def test_no_boundary_has_no_slot_vector(self):
        batch=self.batch(self.req(committed=256),self.req(committed=23))
        with patch.object(state,"reserve") as reserve:
            prep.around_spec_prepare(None,batch,256,4)
        reserve.assert_not_called()
        prep.around_track_indices(None,batch,batch.mamba_lazy_spec_track_positions_cpu)
        self.assertIsNone(batch.mamba_track_indices)

    def test_overlap_slot_allowance_only_removed_on_target(self):
        config=S(is_draft_worker=False, hybrid_gdn_config=object())
        with patch.object(prep,"validate_config") as check:
            self.assertEqual(prep.around_ratio(lambda c:4,config),3)
            check.assert_called_once_with(config)
        config.is_draft_worker=True
        self.assertEqual(prep.around_ratio(lambda c:4,config),4)

    def test_explicit_slot_cap_still_rejects_unified_memory(self):
        from sglang.srt import runtime_context
        from sglang.srt.mem_cache import kv_cache_configurator as configurator

        config = S(is_draft_worker=False, hybrid_gdn_config=object(),
                   mambaish_config=object(), attn_dp_size=1, model_config=S(context_len=8192))
        config._calculate_mamba_ratio = lambda: prep.around_ratio(lambda _: 4, config)
        schedule = S(max_mamba_cache_size=192, max_running_requests=48)
        with patch.object(configurator, "get_schedule", return_value=schedule), patch.object(
            runtime_context, "get_memory", return_value=S(enable_unified_memory=True)
        ):
            with self.assertRaisesRegex(ValueError, "static Mamba slot pool"):
                configurator.KVCacheConfigurator.resolve_max_num_reqs(config, token_capacity=255296)

    def test_pool_with_nonidentity_translation_cannot_enable_tracking(self):
        for table, fusable in ((torch.tensor([0, 2, 1]), True), (None, False)):
            with self.subTest(has_table=table is not None, fusable=fusable):
                pool = S(mamba_pool=S(log4_enabled=True), mamba_v2p_table=table,
                         mamba_translate_is_fusable=fusable)
                with self.assertRaisesRegex(ValueError, "static Mamba slot pool"):
                    prep.after_req_pool_init(None, pool)
                self.assertFalse(hasattr(pool, "hcu_gdn_ondemand"))
