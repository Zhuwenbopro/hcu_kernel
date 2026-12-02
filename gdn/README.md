# Qwen GDN VERIFY4 Triton 算子

[gdn/triton](triton/README.md) 集中保存 Qwen GDN TP2 的三份完整算子源码，包含 gfx936 和 gfx938 的 launch 配置。
验证范围是独立算子链。

| 阶段 | 源码 | 配置 |
| --- | --- | --- |
| 前处理 | [front.py](triton/front.py) | 四步 Conv1D + SiLU，计算 Q/K 归一化、β 和 γ |
| VERIFY | [verify.py](triton/verify.py) | gfx936 每 CTA 8 个 V 行、1 个 wave64，gfx938 每 CTA 32 个 V 行、4 个 wave64 |
| 融合提交 | [commit.py](triton/commit.py) | SSM CTA 每块 8 个 V 行、4 个 wave64。同一次 launch 提交 Conv 历史，batch 只改变 grid |

## Plugin 补丁

| 补丁 | 内容 |
| --- | --- |
| [0001 四步回放](plugin/patches/0001-log4-replay.patch) | 四步回放、前端、Mamba 工作区和模型入口 |
| [0002 按需 radix checkpoint](plugin/patches/0002-on-demand-radix-checkpoints.patch) | 临时槽预约、跨界提交、释放与去重 |

[版本清单](plugin/revisions.json) 标明两份补丁对应的 SGLang、adapter 和 plugin 版本。
从清单中的 `plugin_replay_parent` 依次应用两份补丁，从 `plugin_replay` 只应用第 2 份。
[历史模型实验数据](results/bw47/RESULTS.md) 对应这两份补丁。
