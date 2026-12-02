# Triton/Gluon TP2 AllReduce + Gemma RMSNorm + 逐 token 量化

两个 rank 分别输入连续 BF16 `[M, 5120]` 的局部分片和 residual。每个 rank 发射一个 GPU kernel，完成 AllReduce、residual add、Gemma RMSNorm 和量化，输出量化激活、逐行 FP32 scale 和更新后的 BF16 residual。Gluon 是 Triton 的低层编程接口。初始化使用 HIP IPC 共享双缓冲和信号，由 CPU Gloo group 交换句柄。

| 架构 | 量化格式 | 实现与复现 | 逐 M 数据 | 图 |
|---|---|---|---|---|
| gfx936 | INT8 | [使用说明](gfx936/) · [调优 kernel](gfx936/tp2_gluon_tuned.py) | [五条路径](gfx936/results/final/by-m.csv) | [延迟](gfx936/results/final/latency.png) · [加速比](gfx936/results/final/speedup.png) |
| gfx938 | INT8、FP8 E4M3FN | [使用说明](gfx938/) · [调优 kernel](gfx938/quant938_release.py) | [九条路径](gfx938/results/final/by-m.csv) · [实验报告](gfx938/results/final/REPORT.md) | [延迟](gfx938/results/final/latency.png) · [加速比](gfx938/results/final/speedup.png) |

### 已测性能

两台机器各自扫描全部 8192 个整数 M。针对每个 M，在双卡 HIP Graph 中计时，逐轮取较慢的 rank，再取 9 轮中位数。加速比采用同机 SGLang AR + Gemma RMSNorm + LightOp 逐 token 量化的延迟除以融合延迟，对各 M 等权取几何平均。测量使用模型第 0 层 Gemma 权重和生成的 BF16 输入。

| 架构与输出格式 | 核心 / HBM（MHz） | M=1（µs） | M=8192（µs） | 相对同机框架的几何平均加速比 |
|---|---:|---:|---:|---:|
| gfx936 INT8 | 1500 / 1800 | 10.36 | 924.72 | 1.500× |
| gfx938 INT8 | 1350 / 875 | 10.76 | 768.88 | 1.558× |
| gfx938 FP8 E4M3FN | 1350 / 875 | 10.82 | 770.32 | 1.534× |

最终结果目录同时包含两端逐轮的原始计时（`.csv.gz`）、正确性检查、分段汇总和 PNG/SVG 图。两个架构的频率和选路各自记录。调优阶段的原始扫描可从各架构的结果目录下载。[gfx936 结果](gfx936/results/) · [gfx938 结果](gfx938/results/)
