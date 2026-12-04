# MONET Fourier — monet_fourier_layout_tuning_20261204134736

Trạng thái: **đã xong** [LOG], Busan, launcher PID 28468.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| scale_active | nominal | 11.2173 | 0.000% | -0.0279 | -0.8830 |
| scale_active | unseen_aod | 7.5606 | 0.000% | +0.0009 | — |
| local_pair | nominal | 11.2480 | 0.000% | +0.0028 | -0.8523 |
| local_pair | unseen_aod | 7.5643 | 0.000% | +0.0047 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| cache_exact | 8.867 | 13.651 |
| scale_active | 9.888 | 16.041 |
| local_pair | 10.990 | 16.508 |
| gs_full | 36.364 | 37.079 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

| Điều kiện | Trạng thái | Có ứng viên tốt | Top 2 | Qua ngưỡng dự đoán | Qua lọc rate | Chọn tốt | Chọn hại |
|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | 2750 | 1271 | 655 | 132 | 51 | 49 | 72 |
| unseen_aod | 2750 | 1285 | 612 | 114 | 46 | 38 | 107 |

## [LOG] status

```text
2026-12-04T13:47:53.1363801+09:00 LAUNCH_PID=28468 CPU_AFFINITY=16
2026-12-04T13:47:53.1824166+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T13:47:53.2099017+09:00 WORKER gate_diagnosis PID=2980
2026-12-04T13:47:53.2189144+09:00 WORKER scale_active PID=28392
2026-12-04T13:47:53.2284366+09:00 WORKER local_pair PID=32944
2026-12-04T13:56:14.3032517+09:00 START timing PID=28468
2026-12-04T13:58:10.2090032+09:00 DONE timing EXIT=0
2026-12-04T13:58:10.2100012+09:00 ALL_DONE EXIT=0
```

## [LOG] status_gate_diagnosis

```text
2026-12-04T13:47:53.4412242+09:00 START smoke_gate_diagnosis PID=2980
2026-12-04T13:48:11.7237181+09:00 DONE smoke_gate_diagnosis EXIT=0
2026-12-04T13:48:11.7257182+09:00 START full_gate_diagnosis PID=2980
2026-12-04T13:56:14.2795702+09:00 DONE full_gate_diagnosis EXIT=0
```

## [LOG] status_scale_active

```text
2026-12-04T13:47:53.4412242+09:00 START smoke_scale_active PID=28392
2026-12-04T13:48:03.6928867+09:00 DONE smoke_scale_active EXIT=0
2026-12-04T13:48:03.6948859+09:00 START full_scale_active PID=28392
2026-12-04T13:54:15.5394484+09:00 DONE full_scale_active EXIT=0
```

## [LOG] status_local_pair

```text
2026-12-04T13:47:53.4458245+09:00 START smoke_local_pair PID=32944
2026-12-04T13:48:03.0969446+09:00 DONE smoke_local_pair EXIT=0
2026-12-04T13:48:03.0995625+09:00 START full_local_pair PID=32944
2026-12-04T13:56:00.1212534+09:00 DONE full_local_pair EXIT=0
```

## [LOG] full_gate_diagnosis

```text
DIAGNOSIS_SEED_DONE nominal 200000
DIAGNOSIS_SEED_DONE nominal 200001
DIAGNOSIS_SEED_DONE nominal 200002
DIAGNOSIS_SEED_DONE nominal 200003
DIAGNOSIS_SEED_DONE unseen_aod 200000
DIAGNOSIS_SEED_DONE unseen_aod 200001
DIAGNOSIS_SEED_DONE unseen_aod 200002
DIAGNOSIS_SEED_DONE unseen_aod 200003
```

## [LOG] full_scale_active

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE 0 1440
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE 1 1440
DONE scale_active nominal 11.217299195050265
DONE scale_active unseen_aod 7.560552880406383
```

## [LOG] full_local_pair

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE 0 4320
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE 1 4320
DONE local_pair nominal 11.248001763516356
DONE local_pair unseen_aod 7.564299901601726
```

## [LOG] timing

```text
DONE cache_exact nominal 11.153980966244292
DONE scale_active nominal 11.153222305909633
DONE local_pair nominal 11.164731054670028
DONE gs_full nominal 12.929690621823056
```
