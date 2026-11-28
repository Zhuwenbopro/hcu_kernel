# Qwen3.8-27B INT8 TP2 attention through M=81,920

The two projections use a row-major INT8 activation matrix with K=5,120. Each TP rank has N=8,192 for `in_proj_qkvz` and N=7,168 for `qkv_proj`. Latencies are kernel times in microseconds unless the figure or table labels milliseconds.

| Projection at M=81,920 | Fastest single dispatch | Four 20K chunks | LightOP | LightOP / fastest |
| --- | ---: | ---: | ---: | ---: |
| `in_proj_qkvz` | 9.378 ms | 9.423 ms | 11.355 ms | 1.211× |
| `qkv_proj` | 8.235 ms | 8.356 ms | 9.897 ms | 1.202× |

At M=81,920 the QKVZ router retains the four 20K chunks. The fastest single dispatch saves about 0.49% in the primary holdout, below the 0.8% route-change threshold used for this sweep. The QKV router selects the early-W-load grouped g10 kernel.

## Measurement and validation

- BW47 gfx936 ran the QKVZ sweep on GPU 7, the QKV sweep on GPU 0, and the 80K LightOP measurements on GPU 1. The sampled core and HBM clocks were 1,499 and 1,800 MHz. See [clock counts and runtime versions](environment.json).
- The first 20,480 M values per projection come from the completed 20K experiment after rechecking isolated timing spikes. The 80K sweep adds exactly 61,440 points per projection for M=20,481–81,920. The dense rows use one generated weight tensor and HIP Graph event timing. Rows whose first sample fell outside the pilot band record two further samples and use the median.
- The 80K holdout measures 21 shapes per projection with two real TP rank weights and checks the complete BF16 output against an independent INT32 reference. A separate weight pool verifies ten boundary shapes per projection. QKV's 17 isolated timing excursions were retimed with the same route and the five-round median.
- LightOP is measured point by point through M=4,096 and at representative M values beyond that boundary. The 80K LightOP runs record 14 shapes per projection including the M=20,480 seam, with bitwise BF16 checks for two real TP weights.
- The figures use the fastest verified timing at 80K holdout shapes and use the selected measured latency elsewhere. They use the 80K LightOP measurement at the seam. Acceleration is LightOP latency divided by best latency at the same N and M. Beyond 4K, the LightOP and acceleration points are drawn only where measured.

## Files

- [Full per-M result table](per-m.csv.gz) contains 163,840 rows. `current_us` and `route` are the selected result, `dense_us` and `dense_route` preserve the 80K dense timing at rows replaced by independent checks, and `best_direct_us` records the fastest single dispatch when measured. `timing_source`, `verification`, `before_source` and `lightop_source` identify measurement provenance.
- [Result summary](summary.json) includes the independent anchor timings and route counts.
- [Latency](latency.png) and [speedup](speedup.png) are the published comparison figures.
- [Raw records](raw) contain the 80K smoke, pilot, dense, holdout, cleanup, second-weight-pool and LightOP replay timings by projection. The QKVZ cleanup archive is empty because the peak detector selected no points.
- [SHA-256 checksums](SHA256SUMS) cover the result files.

Run `python plot.py` from this directory with Matplotlib installed. The figures are written to `redrawn/`. Use `--output-dir` to choose a different directory.
