# Qwen Gated DeltaNet 四步回放与按需 radix checkpoint

本目录保存 Qwen3.8-27B TP2 在 gfx936 上的 SGLang GDN VERIFY4 实现。BW47 实测在 KV 容量 255,296 token、page size 64、实际 batch 48 下，Mamba 预分配池可从每 rank 192 槽缩至 144 槽。每张卡启动占用下降约 **3.44 GiB**，BS48 的采样峰值下降约 **3.68 GiB**。

## VERIFY4 独立算子实验

Q/K 归一化、衰减门前移和 VERIFY 后端调优的源码补丁、逐位校验、两轮 BS1–48 计时及 BS32 硬件计数器见 [VERIFY4 算子实验](experiments/verify4-prenorm/README.md)。以预计算 Q/K 和 γ 的 HIP 16 行配置为基线，Triton 8 行／1 wave64 的 VERIFY 延迟在两轮分别下降 13.65% 和 13.56%，含接受后提交的算子链分别下降 5.93% 和 5.96%。

采样后的 [Triton 融合提交实验](experiments/log4-triton-commit/README.md) 用一次 kernel launch 提交 live SSM 和 Conv 历史，并验证关闭 Radix 时自动跳过 checkpoint。

## 数据路径

1. 融合 split 和四步 causal Conv1D，直接写连续 BF16 Q/K/V，以及 FP32 的 Q/K 逆范数和 β。Conv 保留每通道六个 BF16 值，涵盖四个候选窗口。
2. HIP GDN 输出四个候选 token 的注意力结果，并保存每步的归一化 K、按 β 缩放的残差和衰减系数。采样后从 live FP32 SSM 回放已接受的步数，再提交 live SSM 和 conv 历史。
3. 按需策略每请求分配一个 live 槽。接近 256-token 边界时借临时槽。真实接受跨界时把边界的 SSM 和 conv 写入临时槽，并转交已有 radix KV 树。未跨界、重复节点和取消请求归还临时槽。前缀命中后沿用节点状态和写时复制。Prefill 每个 chunk 最多提取一个对齐的检查点。

[前端](plugin/source/hcu_sglang/layers/attention/linear/gdn_log4_front.py) · [HIP 回放](plugin/source/hcu_sglang/layers/attention/linear/csrc/gdn_log4.hip) · [调度接入](plugin/source/hcu_sglang/mem_cache/gdn_ondemand_prepare.py) · [槽所有权与 radix 提交](plugin/source/hcu_sglang/mem_cache/gdn_ondemand_state.py)

## Plugin 集成

[版本清单](plugin/revisions.json) 对应 SGLang、adapter 和实际测量的 plugin 版本。四步回放与按需分配各有一份相对于 plugin 仓库根目录的补丁，涵盖新增实现、已有入口修改和测试。从清单里的 `plugin_replay_parent` 依次应用两份补丁。从 `plugin_replay` 只需应用第 2 份。补丁包含开发指南源码。Plugin 的 `architecture.html` 可用 `python tools/build_guide.py` 生成。

| 补丁 | 内容 |
| --- | --- |
| [0001 四步回放](plugin/patches/0001-log4-replay.patch) | 融合前端、HIP 验证和接受后回放、Mamba 工作区与模型入口 |
| [0002 按需 radix checkpoint](plugin/patches/0002-on-demand-radix-checkpoints.patch) | 临时槽预约、实际跨界提交、释放与去重、静态池校验和回归 |

新文件以原目录结构保存于 [plugin/source](plugin/source)，包含源码和定向测试。改动过的共享入口以补丁保存。原始算子阶段的独立实现和微基准见 [VERIFY4 算子归档](../fusion_gfx936/gdn_verify4)。

对照 A 启用 `HCU_GDN_LOG4=1`。方案 B 再启用 `HCU_GDN_ONDEMAND_CHECKPOINT=1`。已验证配置为静态 FP32 Mamba 池、TP2、PP1、NEXTN 3/1/4、overlap、`--mamba-radix-cache-strategy extra_buffer_lazy --page-size 64 --mamba-track-interval 256`。本次 144 槽补测额外设置 `--max-mamba-cache-size 144 --max-running-requests 48 --max-total-tokens 255296`。

## BW47 实测

| 方案 | Mamba 槽/rank | HCU 0 / 1 启动 GiB | HCU 0 / 1 采样峰值 GiB | BS48 TPOT ms | BS48 输出 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 四步回放 | 192 | 50.85 / 50.68 | 52.26 / 52.09 | 25.53 | 1,295.65 |
| B 按需 checkpoint | 192 | 50.85 / 50.68 | 52.26 / 52.08 | 25.68 | 1,289.17 |
| B 按需 checkpoint | 144 | 47.41 / 47.24 | 48.58 / 48.40 | 26.20 | 1,268.26 |

192 槽的 A/B 在 1–48 每个整数档都跑到了目标 batch，1,176 对请求的 1,024 个输出 token ID 全相同。主扫描的等权几何均值 TPOT 下降 0.05%，吞吐下降 0.03%。144 槽只复测 BS48，48 条输出与两臂 192 槽对照逐 token 一致，相对 B192 的该次单波 TPOT 上升 2.02%，吞吐下降 1.62%。

48 条总长不到 256 的短请求，活跃槽中位数从 96 降至 48。常规 BS48 从 144 降至 96。父请求仍在生成时，子请求的前缀命中从 192 增至 256 token，两臂各自的热冷输出相同。复杂树的一个冷热输出差异在 A、B 上逐 token 相同，差异统计见报告。

[完整报告](results/bw47/RESULTS.md) · [逐档指标](results/bw47/bench/comparison/by_batch.csv) · [两轮配对](results/bw47/bench/comparison-repeat4/main-vs-repeat.csv) · [验证与显存数据](results/bw47/validation.json)
