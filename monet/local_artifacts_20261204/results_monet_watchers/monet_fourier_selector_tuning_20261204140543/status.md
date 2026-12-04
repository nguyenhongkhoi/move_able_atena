# MONET Fourier — monet_fourier_selector_tuning_20261204140543

Trạng thái: **đã xong** [LOG], Busan, launcher PID 25876.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| pairwise_rank | nominal | 11.1954 | 0.000% | -0.0498 | -0.9049 |
| pairwise_rank | unseen_aod | 7.4483 | 0.000% | -0.1113 | — |
| calibrated_guard | nominal | 11.1372 | 0.000% | -0.1080 | -0.9631 |
| calibrated_guard | unseen_aod | 7.4247 | 0.000% | -0.1349 | — |
| early_risk | nominal | 11.2179 | 0.000% | -0.0273 | -0.8824 |
| early_risk | unseen_aod | 7.5426 | 0.000% | -0.0170 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| cache_exact | 9.059 | 14.007 |
| pairwise_rank | 9.590 | 14.562 |
| calibrated_guard | 10.008 | 15.719 |
| early_risk | 9.168 | 14.373 |
| gs_full | 36.820 | 37.809 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

| Run | Điều kiện | Số trạng thái | Có bước tốt | Top K | Chọn tốt | Chọn hại | Gain cục bộ |
|---|---|---:|---:|---:|---:|---:|---:|
| pairwise_rank | nominal | 700 | 290 | 146 | 17 | 5 | +0.0175 |
| pairwise_rank | unseen_aod | 700 | 342 | 171 | 33 | 9 | +0.0162 |
| calibrated_guard | nominal | 700 | 290 | 208 | 44 | 13 | +0.0376 |
| calibrated_guard | unseen_aod | 700 | 342 | 244 | 61 | 15 | +0.0349 |
| early_risk | nominal | 700 | 290 | 159 | 4 | 6 | +0.0004 |
| early_risk | unseen_aod | 700 | 342 | 182 | 4 | 4 | +0.0013 |

## [LOG] status

```text
2026-12-04T14:06:35.2723428+09:00 LAUNCH_PID=25876 CPU_AFFINITY=16
2026-12-04T14:06:35.3068175+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T14:06:35.3357441+09:00 WORKER pairwise_rank PID=24472
2026-12-04T14:06:35.3445649+09:00 WORKER calibrated_guard PID=23640
2026-12-04T14:06:35.3530701+09:00 WORKER early_risk PID=11808
2026-12-04T14:16:17.8567947+09:00 START timing PID=25876
2026-12-04T14:18:29.2706327+09:00 DONE timing EXIT=0
2026-12-04T14:18:29.2716337+09:00 ALL_DONE EXIT=0
```

## [LOG] status_pairwise_rank

```text
2026-12-04T14:06:35.5611479+09:00 START smoke_pairwise_rank PID=24472
2026-12-04T14:06:53.1436482+09:00 DONE smoke_pairwise_rank EXIT=0
2026-12-04T14:06:53.1456477+09:00 START full_pairwise_rank PID=24472
2026-12-04T14:16:17.8304594+09:00 DONE full_pairwise_rank EXIT=0
```

## [LOG] status_calibrated_guard

```text
2026-12-04T14:06:35.5631508+09:00 START smoke_calibrated_guard PID=23640
2026-12-04T14:06:46.3516449+09:00 DONE smoke_calibrated_guard EXIT=0
2026-12-04T14:06:46.3526448+09:00 START full_calibrated_guard PID=23640
2026-12-04T14:15:47.5377394+09:00 DONE full_calibrated_guard EXIT=0
```

## [LOG] status_early_risk

```text
2026-12-04T14:06:35.5731475+09:00 START smoke_early_risk PID=11808
2026-12-04T14:06:49.8323525+09:00 DONE smoke_early_risk EXIT=0
2026-12-04T14:06:49.8344683+09:00 START full_early_risk PID=11808
2026-12-04T14:15:23.6346517+09:00 DONE full_early_risk EXIT=0
```

## [LOG] full_pairwise_rank

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE pairwise_rank 0 672
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE pairwise_rank 1 648
DONE pairwise_rank nominal 11.195378876060067
BANK_SEED_DONE pairwise_rank nominal 200000
DONE pairwise_rank unseen_aod 7.448308402833477
BANK_SEED_DONE pairwise_rank unseen_aod 200000
```

## [LOG] full_calibrated_guard

```text
BANK_SEED_DONE calibrated_guard nominal 234000
BANK_SEED_DONE calibrated_guard nominal 234001
BANK_SEED_DONE calibrated_guard nominal 234002
CALIBRATION_DONE {'checks': 3, 'minimum_gain': 0.0, 'rate_guard': 0.35, 'slots_after_pilot': 30, 'states': 1008, 'changed': 105, 'useful_chosen': 56, 'harmful_chosen': 26, 'gain': 0.02183445543050766, 'selected': True}
DONE calibrated_guard nominal 11.137238025457625
BANK_SEED_DONE calibrated_guard nominal 200000
DONE calibrated_guard unseen_aod 7.424713567309641
BANK_SEED_DONE calibrated_guard unseen_aod 200000
```

## [LOG] full_early_risk

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE early_risk 0 672
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE early_risk 1 648
DONE early_risk nominal 11.217898687282297
BANK_SEED_DONE early_risk nominal 200000
DONE early_risk unseen_aod 7.542595048536586
BANK_SEED_DONE early_risk unseen_aod 200000
```

## [LOG] timing

```text
DONE cache_exact nominal 11.153980966244292
DONE pairwise_rank nominal 11.277580527021737
DONE calibrated_guard nominal 11.476485329502273
DONE early_risk nominal 11.372194409013895
DONE gs_full nominal 12.929690621823056
```
