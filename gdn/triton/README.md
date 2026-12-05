# Log4 三个 Triton 算子

前处理把四个投影位置变成 VERIFY 所需的 Q、K、V、β 和 γ，并写入 K、
γ 和 Conv 六值窗口。VERIFY 输出四步 Y 和 δ，并保留活跃状态供回放。
采样后的提交根据最后接受位置写回 live SSM 和 Conv 历史。
`disable_radix_cache=True` 会选择 `TRACK=False` 并跳过 checkpoint 写入。

三个 .py 文件包含可直接阅读和调用的完整源码。测试使用 Git 历史中的
冻结参考，通过逐位比较校验前处理、VERIFY 输出与日志、live 池及 checkpoint。

## TP2 形状

两种布局共用四位置 VERIFY、每卡 8 个 Q/K head 和 128 维 head。FRONT 从门控参数确定
V head 数，VERIFY 和 COMMIT 从输入及状态池确定 V head 数。

| 布局 | 每卡 V head 数 | 每个 K head 对应的 V head 数 | Conv 通道数 | 每槽 FP32 SSM |
| --- | ---: | ---: | ---: | --- |
| Qwen GDN 原布局 | 24 | 3 | 5120 | 24×128×128 |
| Qwen4-35B-A3B | 16 | 2 | 4096 | 16×128×128 |

启动接口与四步 Conv 日志契约相同。每请求的六值 Conv 窗口使用 `[Conv 通道数, 6]`，
live Conv 历史为 `[Conv 通道数, 3]`。此目录提供独立算子，服务端接入另由插件负责。

FRONT 默认返回 `(q, k, v, z, b, None, None, None, beta)`，其中 `b` 是原始
BF16 门控输入。调用方只需要归一化结果和 FP32 `beta` 时，可传入
`return_raw_b=False` 取得 `(q, k, v, z, beta)`。VERIFY 可直接接收这两种返回值。

## Launch 配置

| 阶段 | gfx938、16 个 V head | gfx938、24 个 V head | gfx936 |
| --- | --- | --- | --- |
| FRONT | BS1–8 每 CTA 处理两个位置。BS9 起每 CTA 处理四个位置，对齐时打包读权重和写窗口，并预取四个位置的投影 | 每 CTA 处理四个位置 | 每 CTA 处理四个位置 |
| VERIFY | BS1–39 用 32 行，BS40 起用 64 行，均为 4 个 wave64。BS1–16 将上一位置的输出归约错开调度 | 32 行、4 个 wave64 | 8 行、1 个 wave64 |
| COMMIT | 32 行、2 个 wave64 | 8 行、4 个 wave64 | 8 行、4 个 wave64 |

FRONT 打包要求权重地址 8 字节对齐、Conv 窗口地址 4 字节对齐。非对齐或
Torch Compile 捕获时使用普通读写。COMMIT 从 grid 拆出请求、tile 和层，
按 Radix checkpoint 开关分别编译。

## 复现逐位验证

在 gfx936 DTK 环境中选好测试卡，使用支持 HIP 的 PyTorch、Triton 和
HIP 编译器，从仓库根目录运行。参考链固定在 `75d336d` 的 FP32 Q/K、γ
前移版本，VERIFY 和 SSM 回放用 HIP，Conv 提交用 Triton。

```
work=$(mktemp -d)
mkdir "$work/baseline"
git archive 75d336d24e0e7ff6254afb07553614634e30ee9b gdn | tar -x -C "$work/baseline"
find "$work/baseline/gdn" -type f \( -name '*.py' -o -name '*.hip' -o -name '*.patch' \) \
  -exec sed -i 's/\r$//' {} +
python "$work/baseline/gdn/experiments/verify4-prenorm/prepare.py" --out "$work/reference"
export PYTHONPATH="$work/reference/cta-triton"
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export VERIFY4_FRONT_NORM_WARPS=2
export SGLANG_HCU_LOG4_BUILD_DIR="$work/hip-build"
export TRITON_CACHE_DIR="$work/triton-cache"
python -m gdn.triton.test_log4 --out "$work/bitwise.json"
python -m gdn.triton.test_log4 --value-heads 16 --out "$work/qwen4-bitwise.json"
```

Qwen4 对拍逐组保留冻结参考的前两个 V head，并投影对应的 Conv 通道、门控参数和状态。
这样两种布局为每个保留的 V head 读取同一个 K head，也能验证非紧凑投影行 stride 和
两种 Conv 历史布局。16 个 V head 的测试覆盖 BS8/9、BS16/17 和 BS39/40，包含
FRONT 五项返回值经过 VERIFY 和 COMMIT 的完整调用。

在 gfx938 上，VERIFY 使用冻结的 Triton 版本作为参考。该参考每 CTA 固定处理 32 行。
FRONT 和 COMMIT 使用上面构建的参考链。将临时参考的 HIP 编译架构改为
`gfx938`，并取出冻结的 VERIFY：

```
sed -i 's/--offload-arch=gfx936/--offload-arch=gfx938/' \
  "$work/reference/cta-triton/hip16/gdn_log4_native.py"
git show 4b24a6d:gdn/triton/verify.py > "$work/verify-4b24a6d.py"
python -m gdn.triton.test_log4 --verify-reference "$work/verify-4b24a6d.py" \
  --out "$work/bitwise.json"
python -m gdn.triton.test_log4 --verify-reference "$work/verify-4b24a6d.py" \
  --value-heads 16 --out "$work/qwen4-bitwise.json"
```

[gfx936 原始整链逐位结果](results/bitwise.json) 覆盖 Radix 开关、32 位和 64 位索引、
padding、多层状态、接受首步或全部四步、部分接受及无效 checkpoint。

[插件中的原始调优记录](https://github.com/HYGON-AI/sglang-plugin-das/blob/dfec11e948af57fa86b44b89275d1765e79f55a6/docs/hcu-sglang-development.md#2026-12-02-gfx938-verify-%E8%B0%83%E4%BC%98)
记录了 gfx938 VERIFY 23 个 Graph batch 的正反序对拍及延迟，以及两种架构
COMMIT BS1–64 的逐位结果与编译数。gfx938 VERIFY 的延迟几何平均下降
13.74%，BS32 的 48 层合计从 5.572 ms 降至 4.604 ms。
