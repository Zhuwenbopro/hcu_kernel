from contextlib import ExitStack
from importlib.util import find_spec
from types import FunctionType, SimpleNamespace
from pathlib import Path
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("torch") and find_spec("sglang"), "requires torch and SGLang")
class Log4PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from hcu_sglang.mem_cache import gdn_log4_pool, mamba_pool
        from sglang.srt.mem_cache import memory_pool
        from sglang.srt import runtime_context

        cls.torch = torch
        cls.feature = gdn_log4_pool
        cls.native = memory_pool
        cls.runtime = runtime_context
        init = mamba_pool.__init__
        constructor = FunctionType(init.__code__, vars(memory_pool), "__init__", init.__defaults__)
        constructor.__kwdefaults__ = init.__kwdefaults__
        cls.constructor = staticmethod(constructor)

    def setUp(self):
        self.params = SimpleNamespace(
            shape=SimpleNamespace(
                temporal=(24, 128, 128), conv=[(5120, 3)], conv_kernel=4,
                num_k_heads_per_tp=8, disable_conv_window_dedup=False,
            ),
            dtype=SimpleNamespace(temporal=self.torch.float32, conv=self.torch.bfloat16),
            is_kda=False, use_hcu_kda=False, layers=[1, 2],
            mamba_cache_per_req=2 * (24 * 128 * 128 * 4 + 5120 * 3 * 2),
        )

    def build(self, enabled):
        native = self.native
        pool = object.__new__(native.MambaPool)
        with ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {"HCU_GDN_LOG4": str(int(enabled))}))
            stack.enter_context(patch.object(native.MambaPool, "_warmup_fused_copy_slot_kernel", lambda _: None))
            stack.enter_context(patch.object(native, "_is_cpu", False))
            stack.enter_context(patch.object(native, "conv_window_dedup_enabled", return_value=False))
            self.constructor(
                pool, size=3, spec_state_size=1, cache_params=self.params,
                mamba_layer_ids=self.params.layers, device="cpu",
                speculative_num_draft_tokens=4, speculative_eagle_topk=1,
            )
        return pool

    def test_log4_physical_storage_and_native_cow(self):
        pool = self.build(True)
        self.assertTrue(pool.log4_enabled)
        self.assertIsNone(pool.mamba_cache.intermediate_ssm)
        self.assertEqual(tuple(pool.log4_conv.shape), (2, 2, 5120, 6))
        state = pool.mamba_cache.at_layer_idx(1)
        self.assertEqual(state.intermediate_conv_window[0].stride(), (30720, 1, 6, 1))
        self.assertEqual(state.intermediate_conv_window[0].data_ptr(), pool.log4_conv[1].data_ptr())
        for key, shape in (("log4_k", (2, 4, 8, 128)), ("log4_delta", (2, 4, 24, 128)), ("log4_decay", (2, 4, 24))):
            with self.subTest(key=key):
                view = getattr(state, key)
                self.assertEqual(tuple(view.shape), shape)
                self.assertEqual(view.dtype, self.torch.float32)
                self.assertEqual(view.data_ptr(), getattr(pool, key)[1].data_ptr())
        tensors = (pool.log4_conv, pool.log4_k, pool.log4_delta, pool.log4_decay)
        physical_scratch = sum(t.numel() * t.element_size() for t in tensors)
        self.assertEqual(physical_scratch, 2 * 2 * self.feature.scratch_bytes_per_layer())
        expected = self.feature.charged_bytes(3, 3, 1, self.params.mamba_cache_per_req, physical_scratch // 2)
        self.assertEqual(int(pool.mem_usage * (1 << 30)), expected)
        source, destination = self.torch.tensor([1]), self.torch.tensor([2])
        state.temporal[1].fill_(2.5)
        state.conv[0][1].fill_(7)
        with patch.object(self.native.MambaPool, "_should_fuse_slot_ops", lambda _: False):
            pool.copy_from(source, destination)
        state.temporal[1].zero_()
        state.conv[0][1].zero_()
        self.assertTrue(self.torch.all(state.temporal[2] == 2.5))
        self.assertTrue(self.torch.all(state.conv[0][2] == 7))

    def test_disabled_uses_full_snapshots_and_original_budget(self):
        pool = self.build(False)
        self.assertFalse(pool.log4_enabled)
        self.assertFalse(hasattr(pool, "log4_k"))
        state = pool.mamba_cache
        self.assertIs(type(state), self.native.MambaPool.SpeculativeState)
        self.assertEqual(tuple(state.intermediate_ssm.shape), (2, 2, 4, 24, 128, 128))
        self.assertEqual(tuple(state.intermediate_conv_window[0].shape), (2, 2, 4, 5120, 3))
        self.assertTrue(state.intermediate_conv_window[0].is_contiguous())
        original = Mock(return_value=3.5)
        config = SimpleNamespace(is_draft_worker=False)
        with patch.dict("os.environ", {"HCU_GDN_LOG4": "0"}):
            self.assertEqual(self.feature.around_memory_budget(original, config, 4), 3.5)
        original.assert_called_once_with(config, 4)

    def get_budget(self, slots=160, max_requests=48, ratio=4, lazy=True, overlap=True, rest=2, dp=1):
        config = SimpleNamespace(
            is_draft_worker=False, hybrid_gdn_config=object(), pp_size=1, attn_dp_size=dp,
            extra_mamba_cache_bytes_per_req=32, _calculate_mamba_ratio=lambda: ratio,
            mambaish_config=SimpleNamespace(mamba2_cache_params=self.params),
        )
        context = Mock()
        values = dict(
            get_context=context, get_memory=SimpleNamespace(disable_radix_cache=False),
            get_spec=SimpleNamespace(speculative_num_draft_tokens=4, speculative_eagle_topk=1),
            get_schedule=SimpleNamespace(
                max_running_requests=max_requests, max_mamba_cache_size=slots,
                mamba_full_memory_ratio=1, page_size=64, disable_overlap_schedule=not overlap,
            ),
            get_exec=SimpleNamespace(mamba=SimpleNamespace(
                enable_mamba_extra_buffer=True, enable_mamba_extra_buffer_lazy=lazy,
                enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
            )),
        )
        with ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {"HCU_GDN_LOG4": "1"}))
            for key, value in values.items():
                stack.enter_context(patch.object(self.runtime, key, return_value=value))
            new_rest = self.feature.around_memory_budget(Mock(side_effect=AssertionError), config, rest)
        return context.override.call_args.kwargs["max_mamba_cache_size"], int((rest - new_rest) * (1 << 30))

    def test_budget_counts_admitted_rows_padding_and_dp_shards(self):
        for dp, ratio, lazy, overlap in ((1, 4, True, True), (2, 4, True, True), (1, 3, False, False)):
            with self.subTest(dp=dp, ratio=ratio):
                slots, charge = self.get_budget(dp=dp, ratio=ratio, lazy=lazy, overlap=overlap)
                self.assertEqual(slots, 160 // dp)
                scratch_rows = min(slots // ratio, 48 // dp) + 1
                self.assertEqual(charge, (slots + 1) * (self.params.mamba_cache_per_req + 32)
                                 + scratch_rows * 2 * 127360)

    def test_auto_budget_is_maximal_and_supports_default_max_requests(self):
        for request_cap in (48, None):
            with self.subTest(request_cap=request_cap):
                slots, charge = self.get_budget(slots=None, max_requests=request_cap)
                self.assertLessEqual(charge, 1 << 30)
                next_charge = self.feature.charged_bytes(
                    slots + 1, 4, request_cap, self.params.mamba_cache_per_req + 32, 2 * 127360
                )
                self.assertGreater(next_charge, 1 << 30)

    def test_geometry_and_tracking_reject_incompatible_modes(self):
        with self.assertRaises(ValueError):
            self.feature.check_geometry(self.params, 3, 1)
        self.params.dtype.temporal = self.torch.bfloat16
        with self.assertRaises(ValueError):
            self.feature.check_geometry(self.params, 4, 1)
        self.params.dtype.temporal = self.torch.float32
        with self.assertRaises(ValueError):
            self.get_budget(lazy=True, overlap=False)

def load_tests(loader, suite, pattern):
    if __name__ == "__main__" or not (find_spec("torch") and find_spec("sglang")):
        return suite

    def run_cpu_only_pool_suite():
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                   ROCR_VISIBLE_DEVICES="", HCU_ADAPTER_HOST="none", SGLANG_PLUGINS="",
                   OMP_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join([str(project), env.get("PYTHONPATH", "")])
        result = subprocess.run([sys.executable, __file__], env=env, cwd=project,
                                capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    return unittest.TestSuite([unittest.FunctionTestCase(run_cpu_only_pool_suite)])


if __name__ == "__main__":
    if find_spec("torch"):
        import torch

        torch.version.hip = None
        torch.version.cuda = None
    unittest.main(verbosity=2)
