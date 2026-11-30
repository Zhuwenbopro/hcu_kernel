# gfx936 GDN VERIFY4 前移归一化、衰减门和 Triton 后端

实验使用 Qwen3.8-27B TP2 的单 rank 形状，每请求 4 个候选位置，8 个 Q/K head、24 个 V head，head dim 128。编译和测试在 BW47 的 gfx936 BW1000 64G 卡 2 上执行，DTK 26.10、HIP 7.2.26365、Torch 2.11.0、Triton 3.6，实测核心/HBM 1500/1800 MHz。结果范围为独立算子单测和微基准。

## 改动与延迟

1. **前移 Q/K**。Triton 保留 Conv1D + SiLU 之后的 BF16 舍入，再用 FP32 算归一化和 Q scale。归一化 K 直接写到 `log4_k`，VERIFY 和提交回放共读该缓冲。
2. **前移衰减门**。Triton 从 `ba` 读取 `a`，计算 `x = a + dt_bias` 和 `gamma = exp(-exp(A_log) * softplus20(x))`。FP32 `gamma` 直接写到 `log4_decay`，`x` 留在寄存器，省掉单独写出的 `a`。实现复现 HIP 的补偿对数和指数下溢缩放。
3. **调优 VERIFY**。HIP 比较每 CTA 16 行和 32 行。Triton 扫行数、wave 数和 Gluon 布局，选出 8 行／1 wave64 和 16 行／2 wave64 做完整复测。四步递推使用同一份 FP32 Q/K、β、γ，保存逐步 FP32 δ 和 BF16 输出。两种后端复用同一个接受后回放和写回。 [LightOp 调优流程](https://github.com/HYGON-AI/lightop/blob/183d217235e539ee255ef220424fb06d73501680/.agents/skills/lightop-kernel-agent-loop/SKILL.md)

| 比较 | 逐位单测 | 前端 + VERIFY 延迟降幅 | 再加接受后提交的延迟降幅 |
| --- | ---: | ---: | ---: |
| 前移 Q/K vs 原始 Log4 | 14/14 | 12.83% / 12.81% | 7.56% / 7.96% |
| 再前移 γ vs 只前移 Q/K | 16/16 | 12.98% / 12.98% | 7.27% / 7.57% |
| HIP 32 行 vs HIP 16 行 | 16/16 | −3.32% / −3.35% | −2.07% / −2.68% |
| Triton 8 行／1 wave vs HIP 16 行 | 16/16 | 11.03% / 11.18% | 5.93% / 5.96% |
| Triton 16 行／2 wave vs HIP 16 行 | 16/16 | 8.18% / 8.36% | 4.61% / 4.41% |

降幅按 BS1–48 的延迟比取等权几何平均，依次列正序、反序，正值表示候选用时更短。同一轮内按档随机交错各实现，使用 GPU event 计 7 轮，每轮 5 次 Graph replay，每张图包含 3 次调用，取单次延迟中位数。逐位校验覆盖 VERIFY 输出、回放记录、提交后的 live 和 checkpoint，包含 padding。γ 前移及后续实现还覆盖 Softplus 阈值和次正规值。 [Q/K 数据](results/qk-prenorm/summary.json) · [γ 数据](results/decay-prenorm/summary.json) · [CTA 与 Triton 数据](results/cta-triton/summary.json)

Triton 8 行的 VERIFY 单段降幅为 **13.65% / 13.56%**，两轮 48/48 档获益。HIP 32 行在 BS1 从 11.20 增至 16.26 µs，BS32 为 118.96 → 118.79 µs，BS48 为 173.18 → 169.14 µs，取同一轮正序数据。 [逐档对照](results/cta-triton/by-batch.csv)

## BS32 访存和寄存器

| VERIFY | HIP 16 行 | HIP 32 行 | Triton 8 行／1 wave |
| --- | ---: | ---: | ---: |
| CTA 数 | 6,144 | 3,072 | 12,288 |
| Dispatch 分配 VGPR（每线程） | 40 | 52 | 64 |
| `SQ_INSTS_VMEM_RD` | 638,976 | 442,368 | 442,368 |
| `SQ_INSTS_LDS` | 1,966,080 | 1,966,080 | 1,130,496 |
| `TCC_EA_RDREQ` 各通道之和 | 815,553 | 815,570 | 815,556 |

HIP 两版每 wave、每步各有一条 Q/K 向量读，CTA 减半使这两条的累计发射数从 196,608 降至 98,304。HIP 的代码对象 VGPR 为 38 → 49。采样的 VERIFY dispatch 均无 scratch。Triton 8 行版比 HIP 少 42.5% 的 LDS 类指令。外部读请求计数在三版间接近，按请求数计量。PMC 按独立 eager dispatch 采集，每组取 5 次的中位数，Graph 延迟来自单独的计时运行。 [PMC 汇总](results/cta-triton/pmc/summary.json) · [HIP16 ISA](results/cta-triton/isa/hip16.isa) · [HIP32 ISA](results/cta-triton/isa/hip32.isa) · [Triton 布局](results/cta-triton/isa/language-8-1.ttgir)

## 复现

在仓库根目录执行以下命令。准备脚本从本仓 `gdn/plugin/source` 复制相关文件，并依次应用三份实验补丁。运行环境需要带 gfx936 支持的 DTK `hipcc`、HIP Torch、Triton 和 GNU `patch`。设备编号按环境设置，只保留一种设备可见性变量。

```bash
WORK="$(mktemp -d)/verify4"
python gdn/experiments/verify4-prenorm/prepare.py --out "$WORK"
export ROCR_VISIBLE_DEVICES=2
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export VERIFY4_FRONT_NORM_WARPS=2
export TRITON_CACHE_DIR="$WORK/triton-cache"
export SGLANG_HCU_LOG4_BUILD_DIR="$WORK/compiler-cache"

(
  cd "$WORK/qk-prenorm"
  python bench.py verify --out results/bitwise.json
  python bench.py perf --seed 37 --out results/sweep-forward.json
  python bench.py perf --seed 53 --reverse --out results/sweep-reverse.json
)
(
  cd "$WORK/decay-prenorm"
  python bench.py verify --out results/bitwise.json
  python bench.py perf --seed 37 --out results/sweep-forward.json
  python bench.py perf --seed 53 --reverse --out results/sweep-reverse.json
)
(
  cd "$WORK/cta-triton"
  python bench_hip.py verify --out results/hip-bitwise.json
  python bench_hip.py perf --seed 37 --out results/hip-forward.json
  python bench_hip.py perf --seed 53 --reverse --out results/hip-reverse.json
  for arm in language-8-1 language-16-2; do
    python bench.py verify --arms "$arm" --out "results/final-$arm-bitwise.json"
  done
  arms="hip32,language-8-1,language-16-2"
  python bench.py perf --arms "$arms" --seed 37 --out results/final-forward.json
  python bench.py perf --arms "$arms" --seed 53 --reverse --out results/final-reverse.json
  python summarize_all.py
)
```

筛选入口为 `tune.py --tag tune --arms <配置列表>`，计时前执行逐位测试，配置名按 `language|gluon|exact-行数-wave数` 拼接，例如 `language-8-1`。复现 PMC 时，可在 `cta-triton` 目录依次对各臂执行以下命令。

```bash
for arm in hip16 hip32 language-8-1 language-16-2; do
  mkdir -p "results/pmc/$arm"
  hipprof --pmc read --pmc-type 3 -o "results/pmc/$arm/pmc" \
    python probe_perf.py "$arm" --batch 32
done
python parse_pmc.py
```
