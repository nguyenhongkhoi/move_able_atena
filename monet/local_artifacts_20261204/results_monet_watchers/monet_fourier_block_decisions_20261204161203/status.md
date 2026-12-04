# MONET Fourier — monet_fourier_block_decisions_20261204161203

Trạng thái: **đã xong** [LOG], Busan, launcher PID 28784.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| fourier | nominal | 11.2452 | 0.000% | +0.0000 | — |
| block_ranker | nominal | 11.2639 | 0.000% | +0.0187 | — |
| fourier | unseen_aod | 7.5596 | 0.000% | +0.0000 | — |
| block_ranker | unseen_aod | 7.5751 | 0.000% | +0.0155 | — |
| fourier | jam_corr_080 | 11.0941 | 0.000% | +0.0000 | — |
| block_ranker | jam_corr_080 | 11.1100 | 0.000% | +0.0158 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| fourier | 8.960 | 13.821 |
| block_ranker | 9.076 | 13.700 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

| Điều kiện | Phương án | Số block | Gain cả block | Tỷ lệ gain > 0,10 |
|---|---|---:|---:|---:|
| nominal | fourier | 1000 | +0.0000 | 0.0% |
| nominal | short_step | 1000 | -0.0606 | 20.4% |
| nominal | alternate | 1000 | +0.0168 | 21.3% |
| nominal | oracle_per_block | 1000 | +0.1863 | 33.5% |
| unseen_aod | fourier | 1000 | +0.0000 | 0.0% |
| unseen_aod | short_step | 1000 | -0.0630 | 16.7% |
| unseen_aod | alternate | 1000 | +0.0227 | 20.0% |
| unseen_aod | oracle_per_block | 1000 | +0.1688 | 29.5% |
| jam_corr_080 | fourier | 1000 | +0.0000 | 0.0% |
| jam_corr_080 | short_step | 1000 | -0.0569 | 21.3% |
| jam_corr_080 | alternate | 1000 | +0.0223 | 21.9% |
| jam_corr_080 | oracle_per_block | 1000 | +0.1969 | 34.3% |

## [LOG] status

```text
2026-12-04T16:12:46.5907815+09:00 LAUNCH_PID=28784 CPU_AFFINITY=16
2026-12-04T16:12:46.6378472+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T16:12:46.6663891+09:00 WORKER block_audit PID=5236
2026-12-04T16:12:46.6807842+09:00 WORKER block_train PID=27356
2026-12-04T16:25:25.2590798+09:00 START timing PID=28784
2026-12-04T16:25:58.8330189+09:00 DONE timing EXIT=0
2026-12-04T16:25:58.8340161+09:00 ALL_DONE EXIT=0
```

## [LOG] status_block_audit

```text
2026-12-04T16:12:46.8851224+09:00 START smoke_block_audit PID=5236
2026-12-04T16:12:56.4873164+09:00 DONE smoke_block_audit EXIT=0
2026-12-04T16:12:56.4883162+09:00 START full_block_audit PID=5236
2026-12-04T16:21:42.3284012+09:00 DONE full_block_audit EXIT=0
```

## [LOG] status_block_train

```text
2026-12-04T16:12:46.8921266+09:00 START smoke_block_train PID=27356
2026-12-04T16:13:05.2200736+09:00 DONE smoke_block_train EXIT=0
2026-12-04T16:13:05.2215797+09:00 START smoke_block_validate PID=27356
2026-12-04T16:13:14.3224598+09:00 DONE smoke_block_validate EXIT=0
2026-12-04T16:13:14.3249682+09:00 START full_block_train PID=27356
2026-12-04T16:20:01.4395883+09:00 DONE full_block_train EXIT=0
2026-12-04T16:20:01.4410946+09:00 START full_block_validate PID=27356
2026-12-04T16:25:25.2265259+09:00 DONE full_block_validate EXIT=0
```

## [LOG] full_block_audit

```text
```

## [LOG] full_block_train

```text
```

## [LOG] full_block_validate

```text
```

## [LOG] timing

```text
```
