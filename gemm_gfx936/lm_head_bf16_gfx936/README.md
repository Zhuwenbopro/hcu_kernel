# gfx936 BF16 LM head

Qwen3.8-27B TP2 的单 rank 前向算子。最新 `DirectXLMHead` 路径覆盖 `M=1–20480`，直接读取调用方的连续 BF16 `X[M,5120]`，并共用一份连续 BF16 `W[5120,124160]`。乘加使用 FP32，输出为 BF16 `Y[M,124160]`。

## Direct-X 构建与调用

从仓库根目录运行。验证环境为 gfx936、DTK 26.10、PyTorch 2.11.0（HIP 7.2.26365）和 Triton 3.6.0。显式 rocBLAS solution ID 依赖 gfx936 的 Tensile 方案表。此次验证的 BF16 NN 方案表 SHA256 为 `d378d5e2c929e5b31d7c50828e762c5429de33f58d2b0fa3bd8b56d529261b1d`。

```bash
python3 -m gemm_gfx936.lm_head_bf16_gfx936.build
python3 -m gemm_gfx936.lm_head_bf16_gfx936.build_direct_rolling
```

```python
from gemm_gfx936.lm_head_bf16_gfx936.direct_x import DirectXLMHead

# 在加载 TP rank 分片时准备唯一一份连续 KN 布局。
weight_kn = weight_nk_cpu.T.contiguous().to("cuda")
head = DirectXLMHead(weight_kn)
logits = head(hidden_states)
```

`head` 持有传入的 W。每 rank 权重为 1,271,398,400 B，调用直接使用 X 的 `(5120,1)` stride。需要复用输出时传入独立、连续、同设备的 BF16 `out[M,124160]`。HIP Graph 捕获前在调用流上用目标形状执行 `head.prepare(x, out=out)`，完成模块预加载和 Triton 首次编译。

## Direct-X 选路与复测

- M=1 使用单次派发 GEMV。M=65–80 使用 BM80，M=81–96 使用 BM96，同一 CTA 内的 64 行主块与 16/32 行尾块共享每个 K 步的 W。
- 小 M 的其余范围结合 rolling MMAC 与 Triton；大 M 按形状选择 rocBLAS 的 tile 和 N 方向分段。20K 路径可以整段执行 M，包括输出跨越 4 GiB 的边界。
- [逐形状策略](direct-x-policy.json) 对应 [M=1–20480 配对数据](results/direct-x-20k/paired.csv)。M≤4096 以当轮的旧 Direct-X 为基线，M>4096 以相同 X/W 布局的两段 rocBLAS 为基线。

| 范围 | 逐点几何平均加速比 | 省时超过 1% 的形状 |
|---|---:|---:|
| M=1–4096 | 1.0250× | 1,895 |
| M=4097–20480 | 1.0090× | 5,326 |

同卡核心/HBM 固定为 1300/1800 MHz。M=1 从 1.056 降至 1.005 ms，M=65 从 1.193 降至 1.143 ms，M=20480 实测 74.707 ms。真实 checkpoint 的两个 TP rank 通过 FP32 精度检查和 HIP Graph 重放。延迟图以同卡实测 378.45 TFLOP/s 的 BF16 峰值归一化算力利用率。

[验证摘要](results/direct-x-20k/benchmark-summary.json) · [全范围延迟](results/direct-x-20k/latency.png) · [小 M 放大](results/direct-x-20k/latency-small.png) · [逐点加速比](results/direct-x-20k/speedup.png)

```bash
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.benchmark_direct \
  --preset small --arms direct --graph --samples 11 --output-dir build/direct-x-small
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate_direct \
  --checkpoint /path/to/checkpoint --rank 0 --m 1-4,63-98,128
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate_direct_wide
```

`benchmark_direct` 的逐点计时范围是 M≤4096。复跑已发布曲线时，按 CSV 的基线类型比较。`validate_direct_wide` 使用公开的 Direct-X 入口检查 4K 交接、4 GiB 输出边界和 M=20480。

## 原有 `LMHead` 接口与历史数据

Qwen3.8-27B TP2 的单 rank 前向算子。计算 `Y = X @ W`，覆盖 `1 <= M <= 20480`。X、W 和 Y 均为 BF16，乘加或规约使用 FP32。列数固定为每 rank 124160，输入维度固定为 5120，输出可交给上层 TP 通讯和 logits 处理。

### 构建与调用

在 gfx936 HCU 上使用含 HIP、rocBLAS 和 LLVM 工具的 DTK 环境，以及配套的 HCU 版 PyTorch 和 Triton。实测使用 DTK 26.10 nightly-1112、PyTorch 2.11.0 和 Triton 3.6.0。显式 rocBLAS 方案编号 2534、2218 依赖该版本的方案表。在更换 DTK、编译器或框架后，用审计入口核对新生成的 ISA 和实际派发，再比较性能。

从仓库根目录运行。

```bash
python3 -m gemm_gfx936.lm_head_bf16_gfx936.build
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate --preset 20k
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.audit
```

```python
from gemm_gfx936.lm_head_bf16_gfx936 import K, MAX_M, N, LMHead, route

# 在加载 rank 的 [N,K] checkpoint 分片时生成一份连续 [K,N] GPU 权重。
weight_kn = weight_nk_cpu.T.contiguous().to("cuda")
head = LMHead(weight_kn)
logits = head(hidden_states)  # BF16 [M,N]
```

W 必须是行连续 `[K,N]`，stride 为 `(N,1)`。X 必须是连续 `[M,K]`。张量同设备、16 字节对齐。算子持有传入的 W，构造时新增权重显存为 0 B。每 rank 的 W 为 1,271,398,400 B，所有派发路径共用其存储。

调用方可预分配连续 BF16 `[out_rows,N]`，行数由 `route(M, tuned=...)[3]` 给出，算子返回 `out[:M]`。X 工作区为连续 BF16 `[K,work_rows]`，行数通过 `workspace_rows(M, tuned=...)` 查询。两种缓冲区与 X、W 以及彼此的存储必须分离。算子在输入设备的当前流派发。跨流共享权重、输入或缓冲区时，由调用方建立生产、调用、消费之间的流依赖，保证各张量在 GPU 工作完成前有效。并发调用各自持有输出和工作区。

### 派发

| M | 实现 | 输出 tile `T_M × T_N` | K 步长 |
|---:|---|---:|---:|
| 1 | HIP GEMV | 1 × 512 | 全 K |
| 2 | HIP GEMV | 2 × 512 | 全 K |
| 3 | Triton GEMM | 16 × 128 | 128 |
| 4–14 | rocBLAS 2534 | 64 × 448 | 16 |
| 15–64 | rocBLAS 2218 | 64 × 256 | 32 |
| 65–128 | Triton GEMM | 128 × 256 | 32 |
| 129–20480 | 转置 X + PyTorch GEMM | 256 × 256 | 16 |

前两条 GEMV 路径在一个 workgroup 内沿 K 规约，N 向每组覆盖 512 列。M≥129 时，`P=16*ceil(M/16)`，X 在线转置到 `workspace[K,P]`，尾部补零，再调用 `torch.mm(workspace.T, W, out=out)`。其余路径直接使用 X，`P=M`。大 M 实测目标为 `256×256×16`，原服务目标为 `256×256×32`。在 M=20480，两者各派发 38800 个 workgroup。

### 性能复现

```bash
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.benchmark --m 1,2,3,4,15,65,129,4096,20479,20480
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.benchmark --preset dense-4k --csv build/lm-head-4k.csv
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.benchmark --preset long-sample --csv build/lm-head-20k.csv
```

每个测量使用等值的合成输入和权重。原服务基线为 `torch.mm(X, W_NK.T)`，物理 W 为连续 `[N,K]`。优化版与基线在同一卡上交替测试，重用同一块 GPU 权重分配。每个 M 预热一次，取 5 个 HIP event 区间的中位数。在打乱 M 后按批次交替基线与优化的执行顺序。计时覆盖 X 在线转置、尾部补零和输出写回。权重布局转换、上传和分配在计时区间外。

以字节计算 I/O 地板。令 `Xb=2PK`、`Wb=2KN`、`Yb=2PN`、`gM=ceil(P/T_M)`、`gN=ceil(N/T_N)`。原服务基线取 `P=M`，输出 tile 为 `256×256`。

```text
T_floor = (Xb + Wb + Yb + E) / 1.5e12 + ((gM - 1)*Wb + (gN - 1)*Xb) / 6e12
```

E 为在线 X 变换的 HBM 字节数。转置路径读原 X 并写入补齐后的工作区，`E=2K(M+P)`，其余路径 E 为 0。比值 `T_floor / T_measured` 由模型计算。

#### BW1000 实测

| M | 原服务 | 统一 W | I/O 地板 | 地板 / 实测 |
|---:|---:|---:|---:|---:|
| 1 | 1.522 ms | 0.994 ms | 0.848 ms | 85.3% |
| 64 | 1.563 ms | 1.065 ms | 0.911 ms | 85.6% |
| 4096 | 15.057 ms | 13.445 ms | 8.171 ms | 60.8% |
| 8192 | 30.596 ms | 27.263 ms | 15.707 ms | 57.6% |
| 16384 | 60.966 ms | 54.419 ms | 30.779 ms | 56.6% |
| 20000 | 75.621 ms | 67.304 ms | 37.617 ms | 55.9% |
| 20480 | 76.170 ms | 68.035 ms | 38.315 ms | 56.3% |

M=1–4096 全整数测量，首轮 4053 点更快，中位加速 1.104×。对首轮 43 个较慢点另做三轮复测，129 次配对均更快。长段在同型号的另一张卡上采样 257 个 M，包含 128 行间隔及 256 行边界两侧，全部更快，中位加速 1.114×。4K 交接点分别在两张卡上实测。

M=20480 的 X 转置独立计时为 0.567 ms。M=20479 与它使用相同的 P 和 GEMM 目标，但 X 转置走通用跨步拷贝，转置加补零独立计时为 2.827 ms。M=20480 的 BF16 输出为 5,085,593,600 B，PyTorch 峰值分配为 6,809,976,832 B。

独立 FP32 参考对比覆盖了 M=1–256 和 4 个较长 M 的全部约 48.16 亿个输出。20K 校验覆盖 `2^31` 个输出元素边界两侧、补零尾行和隐式分配路径，抽查 47,331,712 个输出。两组 FP32 对比均零超阈，容限为 `abs(got-ref) <= 0.04 + 0.0044*abs(ref)`。实测摘要、依赖版本和 ISA 资源见 [results.json](results.json)。

### 后续调优

在 DTK 26.10 nightly-1112 环境下构建可选调优路径。构建会反汇编 7 个 rolling code object，检查固定寄存器、LDS、scratch 和稳态循环中 W 的发射顺序。审计记录位于 `build/rolling/audit.json`。

```bash
python3 -m gemm_gfx936.lm_head_bf16_gfx936.build --tuned
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate --preset tuned --graph
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.validate --preset 20k --tuned --graph
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.audit --tuned --dispatch-only --m 1,4,33,65,128,192,193,256,257,512,754,768,1009,1024,1125,2049
HIP_VISIBLE_DEVICES=0 python3 -m gemm_gfx936.lm_head_bf16_gfx936.benchmark --tuned --preset dense-2k --csv build/lm-head-merged-2k.csv
```

```python
from gemm_gfx936.lm_head_bf16_gfx936 import LMHead, route, workspace_rows

head = LMHead(weight_kn, tuned=True)
logits = head(hidden_states)
```

开启调优后，所有派发仍直接读取同一份连续 W[K,N]。

- M=2–192 使用固定寄存器的双槽 rolling 汇编。W 通过向量 load 进入 LDS，下一段 W 的读取与当前 K 步的 BF16 MMAC 重叠。每个 M 沿 N 发射 3 或 4 段。
- M=256–512 按词表切分并写入 Y 的各自列区间。M=256 使用 7 段，M=512 使用 160/160/160/5 个 256 列单元。各段使用 rocBLAS 自动选路。
- `active-x-policy.json` 记录实测选中的形状。一个 Triton kernel 转置 X 并补齐工作区，rocBLAS 自动选择单段或两段各自的内核，只计算实际 M 行。route 返回 M，workspace_rows 返回向上对齐到 16 的行数。已有调用方传入的 16 行对齐输出也可复用，其尾部写零。
- M=753–768、1009–1024 使用自动 rocBLAS 选路。命中 active-X 表时只计算实际 M 行，其余形状使用通用 packed-X GEMM。
- M=2049–20480 使用通用 packed-X GEMM，按 16 行对齐，覆盖输出元素数跨越 2^31 的边界。

历史调优数据见 [tuned-results.json](tuned-results.json)。新旧派发表的性能需在相同 DTK 与卡上对照。
