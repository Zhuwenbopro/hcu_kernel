# gfx936 TP2 Gluon INT8

这个目录对应历史 INT8 快照。当前 gfx936 源码统一放在 [`tp2_gemma_quant`](../tp2_gemma_quant/)，BF16、INT8 和双输出用法及逐点对比见 [主 README](../README.md)。

`TunedGluonInt8` 使用按 M 调优的 Triton/Gluon kernel，在同一次发射中完成 TP2 AllReduce、residual add、Gemma RMSNorm 和逐 token INT8。输入与 residual 为连续、16 字节对齐的 BF16 `[M,5120]`，权重为 BF16 或 FP32 `[5120]`，M 支持 1～8192。返回 `(INT8 激活, FP32 scale[M,1], BF16 residual)`。实现保留了归一化结果的 BF16 舍入，与 HIP exact 路径对拍。[调优 kernel](tp2_gluon_tuned.py) · [16-wave 基线](tp2_gluon.py)

### 运行

在配有 gfx936、DTK hipcc、HCU PyTorch 和 Triton Gluon 的环境中，从本目录执行 `bash build.sh`。两个 rank 均使用同一两卡 CPU Gloo group，在各自的有序 GPU stream 上按相同顺序提交相同形状。以下代码在每个 rank 完成设备和进程组初始化后调用。

```python
from tp2_gluon_tuned import TunedGluonInt8

comm = TunedGluonInt8(group, device, max_size=8192 * 5120 * 2)
try:
    q, scale, updated_residual = comm.fused_int8(partial, residual, weight, 1e-6)
    comm.check_int8_status()
finally:
    comm.close()
```

### 复现正确性和计时

将 `HIP_VISIBLE_DEVICES` 设置为预留的两张可 P2P 访问的 gfx936 卡。五条路径的基准还需要与 DTK 配套的 SGLang HCU 插件、AITER、LightOp 和 safetensors，`MODEL_DIR` 指向 Qwen3.8-27B Channel INT8 checkpoint。

```bash
bash build.sh
torchrun --standalone --nproc-per-node=2 test_gluon_tuned_int8.py

export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu
export AITER_AR_TRANSPORT=auto AITER_AR_MAX_SIZE_MB=128 AITER_AR_SMALL_MESSAGE=off
torchrun --standalone --nproc-per-node=2 benchmark.py \
  --model "$MODEL_DIR" --first 1 --last 8192 --rounds 9 --output rerun
python report.py rerun
```

`report.py` 也可读取已归档的 gzip 原始计时。绘图依赖 Matplotlib 和 NumPy。已有调优版正确性测试在每个 rank 上通过了 38 次 eager 和 342 次 Graph 比较，包含计数器回绕、rank 提交错峰和对端超时。代码与 HIP IPC 辅助库源自 [gfx936 发布版本](https://github.com/Zhuwenbopro/hcu_kernel/tree/a2151589b53559f28c1bbc4055636caf2efb76c1/fusion_gfx936/allreduce_gemma_rmsnorm/tp2)。

### 实测数据与图

正确性以 HIP exact 为参考。两种 Gluon 和 HIP + LightOp 两段的三项输出均逐位一致。SGLang 框架路径作为性能对照，抽检中其 residual 一致，INT8 码和 scale 有差异。[逐路径校验统计](results/final/summary.json)

- [最终逐 M 数据](results/final/by-m.csv)覆盖原生 HIP exact、原 Gluon 16-wave、调优 Gluon、SGLang 框架和 HIP AR+norm 后独立量化。BW47 双卡核心 / HBM 为 1500 / 1800 MHz。各 M 取较慢 rank 的 9 轮中位数。[分段汇总](results/final/summary.json) · [延迟图](results/final/latency.png) · [加速比图](results/final/speedup.png)
- [rank 0](results/final/timing-rank0.csv.gz) 和 [rank 1](results/final/timing-rank1.csv.gz) 保留每次采样的 M、方法、轮次、图中调用次数、延迟和框架 AR 路由。正确性和时钟采样同目录存放。[边界复测](results/recheck/)
- [调优扫描原始数据](results/tuning-data.tar.gz)按实验分目录，包含启动成本、grid、规约和跨 lane 指令、wave 数量、按 M 选路及 payload 对照。另附调优前的[四路延迟图](results/baseline/latency.png)、[四路加速比图](results/baseline/speedup.png)和 grid 实验的[延迟图](results/grid/verify-latency.png)、[比值图](results/grid/verify-ratios.png)。
