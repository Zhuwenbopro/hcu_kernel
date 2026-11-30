from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention.linear import gdn_log4_serving as log4
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context


class Log4ServingTests(TestCase):
    def test_prefill_uses_previous_forward(self):
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: False))
        previous = Mock(return_value=object())
        model, hidden = object(), object()
        self.assertIs(log4.around_forward(previous, model, hidden, batch), previous.return_value)
        previous.assert_called_once_with(model, hidden, batch)

    def test_default_pool_uses_previous_commit(self):
        pool = SimpleNamespace(log4_enabled=False)
        linear = SimpleNamespace(req_to_token_pool=SimpleNamespace(mamba_pool=pool))
        hybrid = SimpleNamespace(linear_attn_backend=linear)
        args = [object() for _ in range(5)]
        previous = Mock(return_value=object())
        self.assertIs(log4.around_commit(previous, hybrid, *args), previous.return_value)
        previous.assert_called_once_with(hybrid, *args)

    def test_hybrid_commit_uses_only_actual_rows_and_translates_checkpoints(self):
        slots = torch.tensor([6, 2, -1, -1], dtype=torch.int32)
        accepted = torch.tensor([1, 3], dtype=torch.int32)
        virtual = torch.tensor([4, -1], dtype=torch.int64)
        physical = torch.tensor([21, -1], dtype=torch.int64)
        steps = torch.tensor([0, -1], dtype=torch.int32)
        pool = SimpleNamespace(log4_enabled=True)
        linear = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(mamba_pool=pool),
            forward_metadata=SimpleNamespace(mamba_cache_indices=slots),
            _translate_mamba_indices=Mock(return_value=physical),
        )
        hybrid = SimpleNamespace(linear_attn_backend=linear)
        previous = Mock()
        with (patch.object(log4.native, "commit") as commit,
              patch.object(log4.torch.cuda, "is_current_stream_capturing", return_value=False)):
            log4.around_commit(previous, hybrid, accepted, virtual, steps, None)
        previous.assert_not_called()
        linear._translate_mamba_indices.assert_called_once_with(virtual)
        owner, rows, last, ids, tracked = commit.call_args.args
        self.assertIs(owner, pool)
        self.assertEqual(rows.tolist(), [6, 2])
        self.assertEqual(rows.data_ptr(), slots.data_ptr())
        self.assertIs(last, accepted)
        self.assertIs(ids, physical)
        self.assertIs(tracked, steps)

    def test_verify_with_checkpoint_pool_uses_current_forward_context(self):
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
        req = SimpleNamespace(mamba_pool=SimpleNamespace(log4_enabled=False))
        backend = SimpleNamespace(linear_attn_backend=SimpleNamespace(req_to_token_pool=req))
        previous = Mock(return_value=object())
        model, hidden = object(), object()
        with forward_context(ForwardContext(backend)):
            actual = log4.around_forward(previous, model, hidden, batch)
        self.assertIs(actual, previous.return_value)
        previous.assert_called_once_with(model, hidden, batch)
