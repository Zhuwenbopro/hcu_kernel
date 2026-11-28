# gfx936 INT8 Attention GEMM

支持 Qwen3.8-27B TP2 的单 rank `in_proj_qkvz` 和 `qkv_proj`，路由范围为 **M=1–81,920**。输入 X 始终是连续行主序 INT8，权重 W 在首次使用相应路径时打包。每个输出使用 INT32 点积，FP32 缩放后写出 BF16。

| 投影 | X | 逻辑 W | 输出 Y |
|---|---|---|---|
| `in_proj_qkvz` | `[M, 5120]` | `[8192, 5120]` | `[M, 8192]` |
| `qkv_proj` | `[M, 5120]` | `[7168, 5120]` | `[M, 7168]` |

激活 scale 由调用方提供，为每行一个 FP32 值。权重 scale 为每个输出通道一个 FP32 值。两种 scale 都可以传一维向量或连续的列向量。同一实例复用不变的 W 和权重 scale。

## 构建与调用

在 80 CU 的 gfx936 上，用 DTK 环境下与测量一致的 HIP/PyTorch 和 Triton。测量环境的 HIP 版本为 `7.2.26365`。

```bash
source /opt/dtk/env.sh
python -m gemm_gfx936.attention_int8_gfx936.build
```

`build` 用固定寄存器汇编生成代码对象，并核验与实测对象的 SHA-256 一致。小 M 的 `knasm_early_vmload` 随附对应汇编和经校验的 HSACO，指令和 ABI 与实测一致，使用 Triton 的物理 `W[K,N]` ABI。

```python
import torch

from gemm_gfx936.attention_int8_gfx936 import AttentionInt8

# w_nk is the single-rank INT8 checkpoint weight; x is contiguous row-major INT8.
op = AttentionInt8(w_nk, scale_w)
out = torch.empty((x.size(0), w_nk.size(0)), dtype=torch.bfloat16, device=x.device)
op(x, scale_x, out=out)
print(op.route(x.size(0)))
```

HIP Graph 采集前，用要采集的形状和路由预热一次。预热完成权重布局打包、HSACO 加载和必要的 Triton 编译。Graph 使用调用方预分配的 `out`。可用 `op.launch(route, x, scale_x, out)` 在相同输入上复跑包内的显式路由。

冻结的逐点策略包含普通 tile、分组 CTA、去空 CTA、提前发 W load 和混合 M tile。分块路由对 X、scale 和 Y 取连续行切片，按同一流顺序写入对应的输出区间。

## 性能

BW47 固定频率实测为核心 **1499 MHz**、HBM **1800 MHz**。新增的 `M=20,481–81,920` 两路各有 **61,440** 个逐点计时，各有 **21** 个形状用真实 TP2 权重独立复测。端点另用另一层的两个 TP rank 交叉验证，BF16 输出与 INT32 参考逐位一致。

| `M=81,920` | 实测最快 | LightOP | 加速比 |
|---|---:|---:|---:|
| `in_proj_qkvz` | 9.378 ms | 11.355 ms | **1.211×** |
| `qkv_proj` | 8.235 ms | 9.897 ms | **1.202×** |

QKVZ 端点的冻结策略采用 **9.423 ms** 的 4×20K 分块。实测最快的单次 `em_wearly_a128x512_m_grouped_g10` 为 **9.378 ms**，相对分块的 0.49% 差异低于本轮使用的 0.8% 换路由门槛。QKV 端点的冻结策略已经采用单次 `g10`。

[逐点数据、独立复测样本和绘图说明](results/attention-int8-tp2-80k/README.md)

![LightOP 与最佳实现的延迟](results/attention-int8-tp2-80k/latency.png)

![相对 LightOP 的加速比](results/attention-int8-tp2-80k/speedup.png)

LightOP 在 `M≤4096` 为逐点实测，较大 M 的点表示实测代表形状。两张比较图在 80K 复测点使用已校验且实测最快的候选，在其他点使用逐点选路的实测值。

## 复跑

```bash
python -m gemm_gfx936.attention_int8_gfx936.benchmark --n 8192 --m 1 32 128 1281 4096 20480 40960 81920 --weights 2
python -m gemm_gfx936.attention_int8_gfx936.benchmark --n 7168 --m 4096 20480 40960 81920 --weights 2 --compare-lightop
```

默认使用随机 INT8 输入和权重。指定 `--model-dir` 可从调用者自己的 W8A8 checkpoint 读取真实 TP2 权重，`--layers` 可选择模型层。基准用 256 行独立 INT32 点积核验 BF16，检查 X 和输出保护区，并记录 HIP Graph 实测样本。启用 LightOP 对照需要安装 LightOP 并按其环境配置 gfx936 汇编目录。
