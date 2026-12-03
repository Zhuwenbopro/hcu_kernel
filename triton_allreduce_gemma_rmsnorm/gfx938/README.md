# gfx938 TP2 AllReduce、Gemma RMSNorm 与逐 token 量化

这个目录对应历史 INT8 / FP8 快照。当前 gfx938 源码统一放在 [`tp2_gemma_quant`](../tp2_gemma_quant/)，BF16、量化和双输出用法及逐点对比见 [主 README](../README.md)。

在同一台 gfx938 机器的两个进程上，分别输入 BF16 AllReduce 分片和本 rank 的 residual。每个 rank 发射一个 GPU kernel，返回量化激活、逐行反量化 scale 和更新后的 BF16 residual。输入形状为连续的 `[M,5120]`，M 为 1 到 8192。Gemma 权重可以是连续 BF16 或 FP32 向量。INT8 和 FP8 都保留归一化结果的中间 BF16 舍入。

- `quant938_release.py` 提供 Gluon 优化版，以及按 M 和输出格式选择 wave 和 CTA grid 的 `configuration`。Gloo 在初始化时交换 HIP IPC 句柄。kernel 将本地输入写入双缓冲，从对端读数据，并用 GPU 信号同步。两个 rank 应以相同顺序、相同形状和量化格式发射，单通信器各用一条有序 stream。
- `hip938.py` 提供单 kernel 的 HIP 对照。INT8 默认 exact 模式。FP8 是动态、对称、逐 token 的 `torch.float8_e4m3fn`。每行输出一个 FP32 scale，FP8 取 `amax/448`，全零行的 scale 为 0。INT8 按 LightOp 的 1e-10 下限计算 `max(amax,1e-10)/127`，码值按最近偶数舍入。
- 先在 gfx938 的 DTK 容器里执行 `bash build.sh`，由 `native/` 源码构建 `lib/` 下的共享库。Gluon 也使用同一套原生 HIP IPC 资源管理。
- `validate_release.py` 将输出的三个张量与 HIP BF16 融合加 LightOp 逐字节比较。覆盖零、舍入边界、负零、次正规数、极值、无穷、NaN、epoch 回绕、rank 错峰和丢失对端。先初始化并预热通信器，再捕获 HIP Graph。

## 使用

以下代码由两个 rank 分别执行。已有模型使用已有的两卡 CPU Gloo group 传入 `group`。如需 M=8192，初始化时需要为每个 staging slot 配置 80 MiB。

```python
import os
import torch
import torch.distributed as dist

from quant938_release import Gfx938QuantAllreduce

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
device = torch.device("cuda", rank)
comm = Gfx938QuantAllreduce(dist.group.WORLD, device, max_size=8192 * 5120 * 2)
try:
    x = torch.randn(64, 5120, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.zeros(5120, device=device, dtype=torch.bfloat16)
    q8, scale8, updated = comm.fused_int8(x, residual, weight, 1e-6)
    qfp, scalefp, updated = comm.fused_fp8(x, residual, weight, 1e-6)
    comm.check_quant_status()
finally:
    comm.close()
    dist.destroy_process_group()
```

## 复现

在本目录执行，先将 `HIP_VISIBLE_DEVICES` 设置为已预留的、可互相 P2P 访问的两张 gfx938 卡。记录使用 nmz26 物理卡 5、6，核心 1350 MHz，HBM 875 MHz。

```bash
bash build.sh
export OMP_NUM_THREADS=1
HCU_ADAPTER_HOST=none SGLANG_PLUGINS='' torchrun --standalone --nproc-per-node=2 validate_release.py

export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu
export AITER_AR_TRANSPORT=auto AITER_AR_MAX_SIZE_MB=128 AITER_AR_SMALL_MESSAGE=off
torchrun --standalone --nproc-per-node=2 benchmark.py \
  --sizes 1-8192 --methods i.port,i.hip,i.final,i.split,i.stack,f.hip,f.final,f.split,f.stack \
  --rounds 9 --seed 720362 --out rerun
python report.py rerun
```

同一 M 内比较由相同两卡、core/HBM 频率及输入驱动的 HIP Graph replay。一次 Graph 内连续发射 8 次（M≤128）、4 次（M≤1024）或 2 次（更大 M）。每轮取两端耗时中较大者，9 轮取中位数。M 和同一轮的实现顺序都按固定随机种子打乱。计时包含设备通信、等待及计算，不含初始化、JIT、捕图或 Python 每次提交。

| 方法名 | 路径 |
|---|---|
| `i.port` | gfx936 的已发布 Gluon INT8 选路在 gfx938 编译执行 |
| `i.hip`、`f.hip` | 原生 HIP 单 kernel，INT8 exact 或 FP8 E4M3FN |
| `i.final`、`f.final` | gfx938 调优 Gluon 单 kernel |
| `i.split`、`f.split` | HIP AllReduce + residual + Gemma RMSNorm，写出 BF16 激活，再单独调用 LightOp |
| `i.stack`、`f.stack` | SGLang 的 AITER IPC 或 RCCL AllReduce，接 Gemma residual RMSNorm 和 LightOp |

默认加载 Qwen3.8-27B Channel INT8 checkpoint 第 0 层实际权重，两种输出格式共用该权重，输入和 residual 由固定种子生成。通过 `--model` 可改用本机 Qwen3.6-27B Channel FP8 checkpoint。框架路径使用自己的归约和舍入顺序，实际输出差异和 AR transport 可从原始检查与计时 CSV 查阅。此测试测算子。

## 本次实测记录

[结果报告](results/final/REPORT.md) · [延迟图](results/final/latency.png) · [加速比图](results/final/speedup.png) · [逐 M 数据](results/final/by-m.csv) · [正确性测试结果](results/validation.txt) · [复测原始数据](results/confirmation/) · [双向拷贝对照](results/copyref/by-m.csv)

[调优扫描原始数据](results/tuning-data.tar.gz)包含 grid、wave、打包加法、寄存器复用、行最大值规约和访存顺序的对照。最终测量和 40 点复测目录中的逐 rank 原始计时采用 gzip 压缩，`report.py` 可直接读取。

## 参考实现

[GDN 的 gfx936/gfx938 分派](https://github.com/Zhuwenbopro/hcu_kernel/blob/4b24a6dde7845cff2c4f76dc8caad8d5b3e287d5/gdn/triton/verify.py) · [LightOp INT8](https://github.com/HYGON-AI/lightop/blob/master/python/lightop/quant/int8.py) · [LightOp 逐 token FP8](https://github.com/HYGON-AI/lightop/blob/master/csrc/kernels/per_token_quant/per_token_quant_fp8.cu)
