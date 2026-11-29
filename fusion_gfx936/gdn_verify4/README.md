# Gated DeltaNet 线性 VERIFY4（gfx936）

`own_hip_inv_beta` 是 Qwen3.8-27B TP2 单 rank 的两段实现。融合前端在一次 Triton 调用里拆分投影、完成四步因果卷积并直接写出连续 Q/K/V，同时算好 Q/K 逆范数和门值 β。自有 HIP 接着完成四步 Gated DeltaNet（GDN）状态更新。BW1000 上，BS=1–48 共 48 个整数点的整段延迟，相对原始 `split + conv → AITER Triton` 几何平均降低 **9.34%**，相对原始 `split + conv → AITER HIP` 降低 **20.93%**。两组比较均为 48/48 点更快。这里测量的是单层算子链，服务吞吐和模型输出精度未测。[逐点 CSV](run/chain_bs1_48.csv) · [逐轮采样](run/bs1_48.json)

## 输入、输出和状态

设 batch 为 `B`，每个请求线性验证四个 token，`N=4B`。单 rank 有 8 个 Q/K head、24 个 V head，head 维度 128。前端输入为 BF16 投影 `[N,8192]` 和 `[N,48]`。

1. 前端在每个通道上用三个历史值和当前投影做宽度 4 的 depthwise Conv1D 和 SiLU，结果舍入 BF16。Q/K 各按 `[1,N,8,128]` 写出，V 按 `[1,N,24,128]` 写出，三个视图各自连续。前端还写出 Z、b、a，从舍入后的 Q/K 计算 FP32 `1/sqrt(sum(x²)+1e-6)`，并写出 FP32 `β = sigmoid(b)`。[前端源码](front/front.py)
2. HIP 读取逆范数，在使用 Q/K 时完成归一化并对 Q 乘 `1/sqrt(128)`。每个 V head 读取自己的 `A_log` 和 `dt_bias`，直接将 BF16 bias 转为寄存器中的 FP32，计算衰减门。每一步先衰减状态，再用 K 预测 V、按 β 缩放残差作秩一更新，最后用该步状态和 Q 做点积，输出 BF16 `[1,N,24,128]`。[HIP 内核](hip/own_gdn.hip) · [Python 接口](hip/own_hip.py)
3. 这一版沿用 `extra_buffer` 的状态布局。前端将第四步的三值历史写到 live conv slot，并向独立 scratch slot 写四份 `[5120,3]` BF16 窗口。HIP 从 live SSM 读 `S0`，在 scratch 中依次写出 `S1…S4` 四份 `[24,128,128]` FP32 状态。接受位置确定后，scatter 再把对应窗口和 SSM 写回。该实现限于线性 VERIFY4，树状草稿、环状 conv 缓冲和仅存 `S4` 的方案均未实现。[两轮接受与写回测试](bench/commit_roundtrip.py)

## 对照与耗时

`packed` 使用原始 split、Conv1D 和带行间距的 Q/K/V 视图。`dense` 使用融合前端直接产生连续 Q/K/V。`own_hip_dense` 在 update 内计算逆范数和 β，`own_hip_inv`、`own_hip_beta` 各前移一项，`own_hip_inv_beta` 同时前移两项。`own_dense`、`own_inv`、`own_beta` 和 `own_inv_beta` 是采用自有 Triton update 的对照。[基准驱动](bench/run.py) · [自有 Triton update](update/my_update.py)

| 整段中位延迟（µs） | BS=1 | BS=16 | BS=32 | BS=48 |
| --- | ---: | ---: | ---: | ---: |
| 原始前端 → AITER Triton | 31.70 | 131.33 | 263.77 | 366.27 |
| 原始前端 → AITER HIP | 39.80 | 161.24 | 300.09 | 401.13 |
| 连续 Q/K/V → AITER Triton | 27.96 | 127.84 | 254.05 | 355.80 |
| 连续 Q/K/V → AITER HIP | 24.38 | 141.66 | 277.94 | 377.73 |
| 连续 Q/K/V → 自有 HIP | 25.44 | 138.28 | 254.72 | 366.51 |
| 连续 Q/K/V、仅逆范数前移 → 自有 HIP | 25.65 | 129.35 | 241.77 | 346.66 |
| 连续 Q/K/V、仅 β 前移 → 自有 HIP | 24.94 | 130.51 | 241.05 | 344.27 |
| **连续 Q/K/V、逆范数、β → 自有 HIP** | **24.81** | **126.30** | **238.31** | **337.93** |

在同一个自有 HIP 基线上，单独前移逆范数、单独前移 β、两者一起前移，整段延迟几何平均分别降低 5.35%、5.13%、**7.71%**。相对连续 Q/K/V → AITER HIP，主方案 44/48 点更快，BS=1 时 AITER HIP 略快。另一组 BS=32 分段计时中，两者同时前移让前端从 15.59 增至 16.79 µs，让自有 HIP update 从 238.75 降至 221.28 µs。表中整段数据来自独立的 BS=1–48 扫描。[汇总](run/summary.json) · [分段采样](run/perf4.json) · [HIP 行数调优](run/row_tuning.json) · [前端单 warp 对照](run/front1perf.json)

在单张 BW1000 64G 上计时，实测核心 1500 MHz、HBM 1800 MHz。测试使用固定张量和 GPU Graph replay，conv 初始历史设成第四步将写回的值，以便每次回放从同一状态开始。每个 batch 预热后为各方案单独捕图，每图包含三次整段计算。七轮采样逐轮打乱执行顺序，每轮用 GPU event 测五次 graph replay，除以 15 得单次延迟，再取七轮中位数。48 点汇总按各点延迟比取几何平均。[时钟采样](run/clocks.log) · [软件版本和基线源码哈希](run/environment.txt)

BS=32 的独立 eager trace 中，原始前端 → AITER HIP 有 7 个 GPU kernel，其中三个拷贝整理 Q/K/V，一个将 BF16 `dt_bias` 转 FP32。连续 Q/K/V → AITER HIP 剩 3 个，换为自有 HIP 后剩 2 个。两种自有 HIP 路径均为一发前端加一发 update。可在此查看四份压缩 Chrome trace 与逐次发射记录。[原始 traces](run/profile32/) · [kernel 对照](run/profile32/profile-summary.json)

## 逐位校验范围

- 基准为原始前端 → AITER Triton。BS=`1,7,16,31,32,48`，每档两个随机种子。主方案在 12/12 组中，前端 Q/K/V/Z/b/a、conv 历史和四份窗口、四步 BF16 输出、四份 FP32 SSM 快照及 live SSM 均通过逐位检查。AITER HIP 两种前端在这 12 组均与 Triton 有差异，最大输出绝对误差 `1.2207e-4`、快照 `3.5763e-7`。[逐张量结果](run/final_check.json)
- BS=7、32 的末请求设为 padding，live 和 scratch slot 同时为 `-1`。主方案两组均通过。Q/K/V 和输出逐位比较有效行，填充行这四项的值未定义。其余检查仍覆盖 Z/b/a、状态池和未写 scratch 的哨兵值。[padding 结果](run/padded.json)
- 真实权重测试读取 Qwen3.8-27B checkpoint 全部 48 个线性注意力层的 `A_log`、`dt_bias`，取两个 TP2 分片，在同一张卡上逐个测试。BS=2，投影、卷积权重和初始状态为合成输入。`own_hip_dense` 与 `own_hip_inv_beta` 的输出及快照均无逐位差异。[权重校验](run/check_gate_weights.json)
- BS=8 的两轮测试调用 SGLang 的接受与 checkpoint scatter，覆盖接受第 1–4 步、较早的 checkpoint、第二轮重排请求和重新分配 scratch slot。两轮提交后的 conv 和 SSM 均逐位通过。[两轮结果](run/commit_roundtrip.json)

## 复现

在当前目录执行 `python bench/verify_archive.py`，仅需 Python 标准库即可从归档复核 48 个 batch 的计时、正确性记录和四份 trace。要从归档数据重新生成 CSV 和汇总 JSON，可将输出写入新目录。

```bash
OUT=$(mktemp -d "${TMPDIR:-/tmp}/gdn-verify4-summary-XXXXXX")
python bench/summarize.py --run-dir run --output-dir "$OUT/summary"
```

在具备 DTK `hipcc` 的 gfx936 Linux 节点上，从当前目录运行下面的 Bash。选定一张空闲卡，使用可以导入 ROCm PyTorch、Triton、SGLang、HCU adapter、AITER 和 safetensors 的 Python 环境。真实权重校验需要指定含 `model.safetensors.index.json` 和权重分片的模型目录。`OUT` 为本次复现单独创建。[原始环境](run/environment.txt)

```bash
set -eu
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export ROCR_VISIBLE_DEVICES="${DEVICE_ID:-0}"
source run/selection.sh        # OWN_HIP_ROWS=2
source run/front_choice.sh     # VERIFY4_FRONT_NORM_WARPS=2
bash hip/build.sh              # 可通过 HIPCC 指定 hipcc 可执行文件
OUT=$(mktemp -d "${TMPDIR:-/tmp}/gdn-verify4-XXXXXX")
echo "$OUT"

python bench/run.py --mode check --with-own-hip --batches 1,7,16,31,32,48 \
  --seeds 37,53 --output "$OUT/final_check.json"
python bench/run.py --mode check --with-own-hip --pad-last --batches 7,32 \
  --seeds 53 --output "$OUT/padded.json"
python bench/commit_roundtrip.py --seed 53 --candidate own_hip_inv_beta \
  --output "$OUT/commit_roundtrip.json"

ARMS=aiter_triton_packed,aiter_triton_dense,aiter_hip_packed,aiter_hip_dense,own_hip_dense,own_hip_inv,own_hip_beta,own_hip_inv_beta
python bench/run.py --mode perf --with-own-hip --arms "$ARMS" --stages chain \
  --batches "$(seq -s, 1 48)" --seeds 37 --rounds 7 --repeats 5 --inner 3 \
  --output "$OUT/bs1_48.json"
python bench/run.py --mode perf --with-own-hip --stages front,update,chain \
  --batches 1,16,32,48 --seeds 37 --rounds 11 --repeats 7 --inner 3 \
  --output "$OUT/perf4.json"
python bench/profile_arms.py --batch 32 --seed 37 --out-dir "$OUT/profile32"

# 有 checkpoint 时可单独复验 48 个 GDN 层的门参数。
if [[ -n "${MODEL_DIR:-}" ]]; then
  python bench/check_gate_weights.py --model "$MODEL_DIR" --output "$OUT/check_gate_weights.json"
fi
python bench/tune_rows.py --output "$OUT/row_tuning.json"
```
