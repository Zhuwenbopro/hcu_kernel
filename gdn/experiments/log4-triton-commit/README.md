# Log4 Triton 融合提交

这个独立算子实验沿用 [Triton VERIFY4](../verify4-prenorm/README.md) 的日志布局。
采样后的提交通过一次 Triton kernel launch 写回 live SSM 和 Conv 历史。
SSM CTA 用四个 wave64 处理一个 V head 的八行 FP32 状态，按接受位置回放
K、衰减与残差。另一组 CTA 从六值窗口取出对应的三点 Conv 历史。

调用 `launch` 时传入 `disable_radix_cache=True`，自动选择编译期 `TRACK=False`。
live 状态仍按接受位置更新。即便传入有效 checkpoint 索引，也会跳过 checkpoint 读写。
Radix 开启且提供两张 tracking 索引表时，按接受范围提交 checkpoint。

## 复现逐位单测

在 gfx936 的 DTK 环境中，用带 HIP 支持的 PyTorch、Triton 和 HIP 编译器运行。
先选择测试设备，再从本仓库根目录执行以下命令。

```
work=$(mktemp -d)
python gdn/experiments/verify4-prenorm/prepare.py --out "$work/verify4"
experiment=gdn/experiments/log4-triton-commit
export PYTHONPATH="$work/verify4/cta-triton"
export HCU_ADAPTER_HOST=none SGLANG_PLUGINS=''
export VERIFY4_FRONT_NORM_WARPS=2
export SGLANG_HCU_LOG4_BUILD_DIR="$work/hip-build"
export TRITON_CACHE_DIR="$work/triton-cache"

python "$experiment/test_radix_commit.py" --disable-radix-cache --out "$work/radix-off.json"
python "$experiment/test_radix_commit.py" --out "$work/radix-on.json"
```

单测用合成输入生成 VERIFY 日志，以仓库中的 HIP 回放与 Triton Conv 提交为参考。
两个开关状态各测八项，包含普通 Triton 与 Gluon 实现、32 位与 64 位索引、
padding、拒绝、首步和末步接受，以及多层状态。关 Radix 时额外校验
自动选中的 kernel 与显式 `TRACK=False` 的编译产物一致。

[关闭 Radix 的逐位结果](results/radix-off.json) · [开启 Radix 的逐位结果](results/radix-on.json)
