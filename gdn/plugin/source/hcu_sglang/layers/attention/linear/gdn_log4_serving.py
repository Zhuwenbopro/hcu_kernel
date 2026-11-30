"""Process-local GDN VERIFY4 hooks. Decode and prefill keep the normal Qwen path."""
from functools import lru_cache
import logging
import torch

from . import gdn_log4_front as front
from . import gdn_log4_native as native

log=logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _dispatch(phase, device, capture):
    log.info("HCU_GDN_LOG4 %s device=%s graph_capture=%s",phase,device,capture)


def around_forward(original,self,hidden_states,forward_batch):
    if not forward_batch.forward_mode.is_target_verify():
        return original(self,hidden_states,forward_batch)
    from sglang.srt.model_executor.forward_context import get_attn_backend
    backend=get_attn_backend()
    linear=getattr(backend,"linear_attn_backend",backend)
    req=linear.req_to_token_pool
    if not getattr(req.mamba_pool,"log4_enabled",False):
        return original(self,hidden_states,forward_batch)
    if forward_batch.spec_info.draft_token_num!=4 or self.attn.bias is not None or self.attn.activation not in ("silu","swish"):
        raise ValueError("GDN log4 expects linear VERIFY4 and a bias-free SiLU convolution")
    qkvz,ba=self._forward_input_proj(hidden_states)
    n=qkvz.shape[0]//4
    state=req.mamba2_layer_cache(self.attn.layer_id)
    slots=linear.forward_metadata.mamba_cache_indices[:n]
    prepared=front.launch(qkvz,ba,state.conv[0],state.intermediate_conv_window[0],self.attn.conv_weights,slots)
    y=native.update(prepared,state,slots,self.attn)
    z=prepared[3]
    # Qwen's ordinary BF16 gated norm and row-parallel output projection.
    y=self.norm(y.reshape(-1,128),z.reshape(-1,128)).reshape(qkvz.shape[0],24*128)
    _dispatch("VERIFY4",qkvz.device.index,torch.cuda.is_current_stream_capturing())
    return self.out_proj(y)[0]


def around_commit(original,self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,
                  model,req_pool_indices=None):
    linear=self.linear_attn_backend
    pool=linear.req_to_token_pool.mamba_pool
    if not getattr(pool,"log4_enabled",False):
        return original(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices)
    n=last_correct_step_indices.numel()
    slots=linear.forward_metadata.mamba_cache_indices[:n]
    ids=linear._translate_mamba_indices(mamba_track_indices) if mamba_track_indices is not None else None
    native.commit(pool,slots,last_correct_step_indices,ids,mamba_steps_to_track)
    _dispatch("ACCEPT_COMMIT",slots.device.index,torch.cuda.is_current_stream_capturing())
