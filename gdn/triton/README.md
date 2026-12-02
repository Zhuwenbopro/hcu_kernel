# Log4 三个 Triton 算子

前处理把四个投影位置变成 VERIFY 所需的 Q、K、V、β 和 γ，并写入 K、
γ 和 Conv 六值窗口。VERIFY 输出四步 Y 和 δ，并保留活跃状态供回放。
采样后的提交根据最后接受位置写回 live SSM 和 Conv 历史。
`disable_radix_cache=True` 会选择 `TRACK=False` 并跳过 checkpoint 写入。

三个 .py 文件包含可直接阅读和调用的完整源码。测试使用 Git 历史中的
冻结参考，通过逐位比较校验前处理、VERIFY 输出与日志、live 池及 checkpoint。

## Launch 配置

VERIFY 按输入张量所在的设备选 tile。gfx938 每个 CTA 处理 32 个 V 行，
使用 4 个 wave64。gfx936 每个 CTA 处理 8 个 V 行，使用 1 个 wave64。
两种架构的 COMMIT 都从 grid 拆出请求、tile 和层，batch 不再参与编译特化，
Radix checkpoint 开关仍分别编译。

## 复现逐位验证

在 gfx936 DTK 环境中选好测试卡，使用支持 HIP 的 PyTorch、Triton 和
HIP 编译器，从仓库根目录运行。参考链固定在 `75d336d` 的 FP32 Q/K、γ
前移版本，VERIFY 和 SSM 回放用 HIP，Conv 提交用 Triton。

```
work=$(mktemp -d)
mkdir "$work/baseline"
git archive 75d336d24e0e7ff6254afb07553614634e30ee9b gdn | tar -x -C "$work/baseline"
python "$work/baseline/gdn/experiments/verify4-prenorm/prepare.py" --out "$work/reference"
export PYTHONPATH="$work/reference/cta-triton"
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export VERIFY4_FRONT_NORM_WARPS=2
export SGLANG_HCU_LOG4_BUILD_DIR="$work/hip-build"
export TRITON_CACHE_DIR="$work/triton-cache"
python -m gdn.triton.test_log4 --out "$work/bitwise.json"
```

[gfx936 原始整链逐位结果](results/bitwise.json) 覆盖 Radix 开关、32 位和 64 位索引、
padding、多层状态、接受首步或全部四步、部分接受及无效 checkpoint。

[插件中的原始调优记录](https://github.com/HYGON-AI/sglang-plugin-das/blob/dfec11e948af57fa86b44b89275d1765e79f55a6/docs/hcu-sglang-development.md#2026-12-02-gfx938-verify-%E8%B0%83%E4%BC%98)
记录了 gfx938 VERIFY 23 个 Graph batch 的正反序对拍及延迟，以及两种架构
COMMIT BS1–64 的逐位结果与编译数。gfx938 VERIFY 的延迟几何平均下降
13.74%，BS32 的 48 层合计从 5.572 ms 降至 4.604 ms。
