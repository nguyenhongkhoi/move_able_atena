# MONET Fourier — monet_fourier_position_map_20261204131307

Trạng thái: **đã xong** [LOG], Busan, launcher PID 8596.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| cache_exact | nominal | 11.2452 | 0.000% | +0.0000 | -0.8551 |
| cache_exact | unseen_aod | 7.5596 | 0.000% | +0.0000 | — |
| cache_explore | nominal | 11.2335 | 0.000% | -0.0117 | -0.8668 |
| cache_explore | unseen_aod | 7.5562 | 0.000% | -0.0034 | — |
| cache_revisit | nominal | 10.9863 | 0.000% | -0.2589 | -1.1140 |
| cache_revisit | unseen_aod | 7.5262 | 0.000% | -0.0335 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| fourier+base | 13.207 | 15.215 |
| cache_exact | 8.927 | 13.822 |
| cache_explore | 9.527 | 14.324 |
| cache_revisit | 9.436 | 14.280 |
| gs_full | 36.986 | 37.830 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

## [LOG] status

```text
2026-12-04T13:13:22.6998154+09:00 LAUNCH_PID=8596 CPU_AFFINITY=16
2026-12-04T13:13:22.7378713+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T13:13:22.7665685+09:00 WORKER cache_exact PID=22032
2026-12-04T13:13:22.7765843+09:00 WORKER cache_explore PID=7512
2026-12-04T13:13:22.7865175+09:00 WORKER cache_revisit PID=36572
2026-12-04T13:16:27.8109425+09:00 START timing PID=8596
2026-12-04T13:18:44.9088949+09:00 DONE timing EXIT=0
2026-12-04T13:18:44.9098934+09:00 ALL_DONE EXIT=0
```

## [LOG] status_cache_exact

```text
2026-12-04T13:13:22.9918001+09:00 START smoke_cache_exact PID=22032
2026-12-04T13:13:27.8863667+09:00 DONE smoke_cache_exact EXIT=0
2026-12-04T13:13:27.8883655+09:00 START full_cache_exact PID=22032
2026-12-04T13:16:13.3741163+09:00 DONE full_cache_exact EXIT=0
```

## [LOG] status_cache_explore

```text
2026-12-04T13:13:22.9938003+09:00 START smoke_cache_explore PID=7512
2026-12-04T13:13:27.3137582+09:00 DONE smoke_cache_explore EXIT=0
2026-12-04T13:13:27.3152637+09:00 START full_cache_explore PID=7512
2026-12-04T13:16:27.7738676+09:00 DONE full_cache_explore EXIT=0
```

## [LOG] status_cache_revisit

```text
2026-12-04T13:13:23.0083313+09:00 START smoke_cache_revisit PID=36572
2026-12-04T13:13:27.6763026+09:00 DONE smoke_cache_revisit EXIT=0
2026-12-04T13:13:27.6788259+09:00 START full_cache_revisit PID=36572
2026-12-04T13:16:17.2367322+09:00 DONE full_cache_revisit EXIT=0
```

## [LOG] full_cache_exact

```text
DONE cache_exact nominal 11.245192193532699
PARITY_PASS nominal 200
DONE cache_exact unseen_aod 7.55960864871766
PARITY_PASS unseen_aod 200
```

## [LOG] full_cache_explore

```text
DONE cache_explore nominal 11.233470999295156
DONE cache_explore unseen_aod 7.556219032819681
```

## [LOG] full_cache_revisit

```text
DONE cache_revisit nominal 10.986327309044064
DONE cache_revisit unseen_aod 7.526155368854807
```

## [LOG] timing

```text
DONE fourier+base nominal 11.153980966244292
DONE cache_exact nominal 11.153980966244292
DONE cache_explore nominal 11.351432440378714
DONE cache_revisit nominal 10.837209003725517
DONE gs_full nominal 12.929690621823056
PARITY_PASS nominal 10
```
