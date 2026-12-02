"""HIP reference for exact fused per-row E4M3FN on a gfx938 TP2 pair."""

import torch
import torch.distributed as dist
from tp2_ar import TunedOneShotAllreduce, fused_grid


class Hip938QuantAllreduce(TunedOneShotAllreduce):
    _int8_backend = "hip938-int8-fp8"

    def __init__(
        self, group=None, device=None, max_size=4096 * 5120 * 2, *, library=None
    ):
        super().__init__(group, device, max_size, library=library)
        try:
            with torch.cuda.device(self.device):
                cap = self._osar.fused_int8_block_limit(self._ctx, 2)
            peer_caps = [None, None]
            dist.all_gather_object(peer_caps, cap, group=self.group)
            self._fp8_cap = min(peer_caps)
            if self._fp8_cap < 1:
                raise RuntimeError(
                    "build the gfx938 native library with FP8 mode before initialization"
                )
        except BaseException:
            self.close()
            raise

    def fused_fp8(self, x, residual, weight, eps):
        self._check_fused_args(x, residual, weight, None)
        m = x.shape[0]
        grid = min(m, fused_grid(m))
        if grid > self._fp8_cap:
            raise RuntimeError(
                f"FP8 grid requires {grid} resident CTAs, limit {self._fp8_cap}"
            )
        with torch.cuda.device(self.device):
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            scale = torch.empty((m, 1), device=self.device, dtype=torch.float32)
            updated = torch.empty_like(residual)
            rc = self._osar.run_fused_int8(
                self._ctx,
                x.data_ptr(),
                residual.data_ptr(),
                weight.data_ptr(),
                q.data_ptr(),
                scale.data_ptr(),
                updated.data_ptr(),
                m,
                5120,
                2 if weight.dtype == torch.bfloat16 else 1,
                eps,
                torch.cuda.current_stream(self.device).cuda_stream,
                grid,
                2,
            )
            if rc:
                raise RuntimeError(f"gfx938 HIP FP8 launch failed with status {rc}")
        return q, scale, updated
