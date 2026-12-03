# Triton/Gluon TP2 AllReduce + Gemma RMSNorm 与逐 token 量化

当前实现来自 `sglang-plugin-das` 的 `dcb65291a93e4a0d58f0290692a93c72059d561f`，独立源码位于 [`tp2_gemma_quant/`](tp2_gemma_quant/)，沿用来源的 [Apache 2.0 许可](tp2_gemma_quant/LICENSE)。两个 rank 各自输入连续 BF16 `[M, 5120]` 的局部分片和 residual。每个 rank 发射一个 Gluon kernel，完成 AllReduce、residual add、Gemma RMSNorm，并按调用参数选择输出。初始化使用 HIP IPC 共享双缓冲和信号，两个 rank 通过 CPU Gloo group 交换句柄。独立算子需要 HCU 版 PyTorch、Triton Gluon 和系统 HIP runtime。

| 调用 | 返回值 | 架构 |
|---|---|---|
| `quantize=False` | BF16 norm、BF16 updated residual | gfx936、gfx938 |
| 默认量化 | INT8 或 FP8 激活、FP32 `[M, 1]` scale、BF16 updated residual | gfx936 INT8，gfx938 INT8 / FP8 E4M3FN |
| `emit_bf16=True` | 量化输出、FP32 scale、BF16 updated residual、BF16 norm | gfx936 INT8，gfx938 INT8 / FP8 E4M3FN |

### 使用当前实现

从本目录运行。以下代码由 `torchrun --standalone --nproc-per-node=2` 启动的两个 rank 分别执行。选择支持 P2P 的两张同架构卡，两个 rank 在各自有序 stream 上用相同模式和形状提交。

```python
import os

import torch
import torch.distributed as dist

from tp2_gemma_quant import AllReduceGemmaRMSNormPerTokenQuant

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
device = torch.device("cuda", rank)
dist.init_process_group("gloo")
comm = AllReduceGemmaRMSNormPerTokenQuant(
    dist.group.WORLD,
    device,
    quant_dtype=torch.int8,  # gfx938 also supports torch.float8_e4m3fn
    weight_dtype=torch.bfloat16,
    norm_input_dtype=torch.float32,
)
try:
    partial = torch.randn(64, 5120, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(partial)
    weight = torch.zeros(5120, device=device, dtype=torch.bfloat16)
    norm, updated = comm.try_forward(partial, residual, weight, 1e-6, quantize=False)
    q, scale, updated, norm = comm.try_forward(
        partial, residual, weight, 1e-6, emit_bf16=True
    )
    comm.check_quant_status()
finally:
    comm.close()
    dist.destroy_process_group()
```

`norm_input_dtype=torch.float32` 对应 Qwen3.8-27B 在 LightOp 上的归一化口径。AllReduce 结果先存为 BF16，residual 加法后保留 FP32 用于归一化，更新后的 residual 单独写成 BF16。量化从舍入后的 BF16 norm 生成码值和 scale。传入 BF16 norm 输入模式可按 BF16 residual 舍入后的口径计算。gfx938 上复现 FP8 模型的 BF16-only 选路时，构造参数也使用 `quant_dtype=torch.float8_e4m3fn`。默认最多接受 8192 行。输入或设备条件超出实现的准入范围时，`try_forward` 返回 `None`，调用方可回退到拆分路径。

BF16 输出的 FP32 norm 输入路径采用各架构的调优选路。gfx936 的 M=81–128 使用 `ceil(M/2)` 个 CTA，M=161–192 使用 128 个 CTA。gfx938 的 FP8 communicator 在 M=81–98 为每行发射一个 CTA。这些区间都使用 8 wave/CTA。运行时按两个 rank 各自预热得到的驻留上限取较小值，决定该形状能否使用新选路。

### 当前版本性能对比

| 图例 | 计入的操作 |
|---|---|
| Current Gluon | 归约、residual add、Gemma RMSNorm，以及所选量化输出，由一次 kernel 发射完成 |
| AITER fused AR + norm | AITER IPC 输入拷贝和 Gemma 融合，量化组后接同样的 LightOp 逐 token 量化 |
| Original AR + LightOp norm | SGLang 普通通信选路（AITER IPC 或 RCCL）、LightOp Gemma residual RMSNorm，量化组再接 LightOp 逐 token 量化 |

每个 M 的各路径共用生成的 BF16 输入、residual 和 Qwen3.8-27B 对应 checkpoint 的第 0 层 Gemma 权重。HIP Graph 内按 M 执行 6 次（≤256）、4 次（257–1024）或 2 次（≥1025）调用。每个采样先取两 rank 中较大的设备事件耗时，除以调用次数，再取 5 轮的中位数。每次 Graph 调用使用独立 residual 槽，重置在计时区外。速比为同一 M 的基线延迟除以 Gluon 延迟。AITER 在 M≤12 使用单阶段 Gemma 融合，M=13–6553 使用双阶段。64 MiB 上限来自 AITER 的融合准入检查，原路径从 M=6554 起由 RCCL 执行 AllReduce。计时口径是这一组算子在 GPU 上的耗时。

下表的加速比是逐点速比的几何平均，每个 M 等权。延迟列为当前 Gluon 的单次调用时间。

| 架构 | 输出 | M=1（µs） | M=8192（µs） | 相对 AITER（M=1–6553） | 相对原路径（M=1–8192） |
|---|---|---:|---:|---:|---:|
| gfx936 | BF16 norm | 8.99 | 933.44 | 1.295× | 1.376× |
| gfx936 | INT8 | 10.45 | 924.80 | 1.420× | 1.501× |
| gfx936 | INT8 + BF16 norm | 10.45 | 926.08 | 1.412× | 1.493× |
| gfx938 | BF16 norm | 10.56 | 806.72 | 1.329× | 1.676× |
| gfx938 | INT8 | 12.16 | 802.00 | 1.490× | 1.837× |
| gfx938 | INT8 + BF16 norm | 12.32 | 810.32 | 1.473× | 1.817× |
| gfx938 | FP8 E4M3FN | 12.19 | 836.40 | 1.424× | 1.755× |
| gfx938 | FP8 E4M3FN + BF16 norm | 12.24 | 830.40 | 1.423× | 1.757× |

#### gfx936

BW47 两张 80 CU 的 BW1000，实测核心 / HBM 为 1499 / 1800 MHz。全量计时逐点比较了 BF16、INT8 和 INT8 双输出。[逐 M 延迟与选路](results/current/gfx936/by-m.csv) · [统计、抽检与软件版本](results/current/gfx936/summary.json)

![gfx936 BF16、INT8 和 INT8 双输出逐点延迟](results/current/gfx936/latency.png)

![gfx936 BF16、INT8 和 INT8 双输出逐点加速比](results/current/gfx936/speedup.png)

#### gfx938

nmz26 两张 64 CU 的 BW1100 经单跳 HSW 互连，锁定核心 / HBM 为 1200 / 875 MHz，负载采样为 1199 / 875 MHz。全量计时在重新预留的独立双卡上完成，覆盖 BF16、INT8、FP8 和两种量化双输出。[逐 M 延迟与选路](results/current/gfx938/by-m.csv) · [统计、抽检与软件版本](results/current/gfx938/summary.json)

![gfx938 BF16、INT8 和 FP8 各输出模式的逐点延迟](results/current/gfx938/latency.png)

![gfx938 BF16、INT8 和 FP8 各输出模式的逐点加速比](results/current/gfx938/speedup.png)

#### 数值抽检与计时波动

两个架构各抽检 27 个 M。Gluon 的 updated residual 与原路径逐位一致，BF16 norm 最大差 1 ULP，INT8/FP8 最大差 1 个相邻码，FP32 scale 最大相对误差为 0。每个 M 都检查了 Gluon 对端同步状态。全量扫描中，各模式的 Gluon 中位延迟在每个可比的 M 都低于对应的基线。同频独立复测覆盖 gfx936 的 37 个形状和 gfx938 的 90 个形状，每点 9 轮。

gfx938 的首轮扫描与其他服务共用测试卡，表格和图片采用重新预留显存并核对显存归属后的独立双卡扫描。

#### 复现方法

实测环境为 SGLang 0.5.22、PyTorch 2.13.0、Triton 3.7.0、HIP 7.2.26365、AITER 0.1.8（`719082`）及 LightOp 0.6.0（`ecd21d`）。`MODEL_DIR` 分别指向对应架构使用的 Qwen3.8-27B INT8 或 FP8 checkpoint。从本目录运行，先固定并记录已预留卡的核心和显存频率。

```bash
export HIP_VISIBLE_DEVICES="$GPU_PAIR"
export OMP_NUM_THREADS=1 HCU_SLIMQUANT=0
export AITER_AR_TRANSPORT=auto AITER_AR_SMALL_MESSAGE=off
torchrun --standalone --nproc-per-node=2 benchmark_current.py \
  --model "$MODEL_DIR" --out rerun --sizes 1-8192 --rounds 5
python report_current.py rerun --output curves
```

### 历史量化快照

以下目录保留此前单独输出量化结果的实现、验证入口和实测记录。

| 架构 | 量化格式 | 实现与复现 | 逐 M 数据 | 图 |
|---|---|---|---|---|
| gfx936 | INT8 | [使用说明](gfx936/) · [调优 kernel](gfx936/tp2_gluon_tuned.py) | [五条路径](gfx936/results/final/by-m.csv) | [延迟](gfx936/results/final/latency.png) · [加速比](gfx936/results/final/speedup.png) |
| gfx938 | INT8、FP8 E4M3FN | [使用说明](gfx938/) · [调优 kernel](gfx938/quant938_release.py) | [九条路径](gfx938/results/final/by-m.csv) · [实验报告](gfx938/results/final/REPORT.md) | [延迟](gfx938/results/final/latency.png) · [加速比](gfx938/results/final/speedup.png) |

### 已测性能

两台机器各自扫描全部 8192 个整数 M。针对每个 M，在双卡 HIP Graph 中计时，逐轮取较慢的 rank，再取 9 轮中位数。加速比采用同机 SGLang AR + Gemma RMSNorm + LightOp 逐 token 量化的延迟除以融合延迟，对各 M 等权取几何平均。测量使用模型第 0 层 Gemma 权重和生成的 BF16 输入。

| 架构与输出格式 | 核心 / HBM（MHz） | M=1（µs） | M=8192（µs） | 相对同机框架的几何平均加速比 |
|---|---:|---:|---:|---:|
| gfx936 INT8 | 1500 / 1800 | 10.36 | 924.72 | 1.500× |
| gfx938 INT8 | 1350 / 875 | 10.76 | 768.88 | 1.558× |
| gfx938 FP8 E4M3FN | 1350 / 875 | 10.82 | 770.32 | 1.534× |

最终结果目录同时包含两端逐轮的原始计时（`.csv.gz`）、正确性检查、分段汇总和 PNG/SVG 图。两个架构的频率和选路各自记录。调优阶段的原始扫描可从各架构的结果目录下载。[gfx936 结果](gfx936/results/) · [gfx938 结果](gfx938/results/)
