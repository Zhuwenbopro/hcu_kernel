# Log4 三个 Triton 算子

前处理把四个投影位置变成 VERIFY 所需的 Q、K、V、β 和 γ，并写入 K、
γ 和 Conv 六值窗口。VERIFY 输出四步 Y 和 δ，并保留活跃状态供回放。
采样后的提交根据最后接受位置写回 live SSM 和 Conv 历史。
`disable_radix_cache=True` 会选择 `TRACK=False` 并跳过 checkpoint 写入。

三个 .py 文件包含可直接阅读和调用的完整源码。测试使用 Git 历史中的
冻结参考，通过逐位比较校验前处理、VERIFY 输出与日志、live 池及 checkpoint。

## 复现逐位验证

在 gfx936 DTK 环境中选好测试卡，使用支持 HIP 的 PyTorch、Triton 和
HIP 编译器，从仓库根目录运行。参考链固定在 `75d336d` 的 FP32 Q/K、γ
前移版本，VERIFY 和 SSM 回放用 HIP，Conv 提交用 Triton。

```
work=$(mktemp -d)
mkdir "$work/baseline"
git archive `75d336d`24e0e7ff6254afb07553614634e30ee9b gdn | tar -x -C "$work/baseline"
python "$work/baseline/gdn/experiments/verify4-prenorm/prepare.py" --out "$work/reference"
export PYTHONPATH="$work/reference/cta-triton"
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export VERIFY4_FRONT_NORM_WARPS=2
export SGLANG_HCU_LOG4_BUILD_DIR="$work/hip-build"
export TRITON_CACHE_DIR="$work/triton-cache"
python -m gdn.triton.test_log4 --out "$work/bitwise.json"
```

[整链逐位结果](results/bitwise.json) 覆盖 Radix 开关、32 位和 64 位索引、
padding、多层状态、接受首步或全部四步、部分接受及无效 checkpoint。
