# MONET Fourier — monet_fourier_phase_features_20261204152924

Trạng thái: **đã xong** [LOG], Busan, launcher PID 40732.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| phase_fourier | nominal | 10.9283 | 0.000% | -0.3169 | -1.1720 |
| phase_fourier | unseen_aod | 7.3377 | 0.000% | -0.2219 | — |
| phase_geometry_mlp | nominal | 10.8472 | 0.000% | -0.3980 | -1.2531 |
| phase_geometry_mlp | unseen_aod | 7.2388 | 0.000% | -0.3208 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| cache_exact | 9.057 | 13.998 |
| phase_fourier | 10.303 | 15.920 |
| phase_geometry_mlp | 10.714 | 15.819 |
| gs_full | 36.380 | 37.379 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

| Run | Điều kiện | Số trạng thái | Có bước tốt | Top K | Chọn tốt | Chọn hại | Gain cục bộ |
|---|---|---:|---:|---:|---:|---:|---:|
| phase_fourier | nominal | 700 | 290 | 181 | 22 | 8 | +0.0084 |
| phase_fourier | unseen_aod | 700 | 342 | 169 | 22 | 8 | +0.0051 |
| phase_geometry_mlp | nominal | 700 | 290 | 190 | 16 | 10 | +0.0089 |
| phase_geometry_mlp | unseen_aod | 700 | 342 | 196 | 28 | 17 | +0.0086 |

## [LOG] status

```text
2026-12-04T15:29:44.9525832+09:00 LAUNCH_PID=40732 CPU_AFFINITY=16
2026-12-04T15:29:44.9941598+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T15:29:45.0328058+09:00 WORKER phase_fourier PID=34584
2026-12-04T15:29:45.0428295+09:00 WORKER phase_geometry_mlp PID=38908
2026-12-04T15:37:08.1831500+09:00 START timing PID=40732
2026-12-04T15:39:04.8852405+09:00 DONE timing EXIT=0
2026-12-04T15:39:04.8862439+09:00 ALL_DONE EXIT=0
```

## [LOG] status_phase_fourier

```text
2026-12-04T15:29:45.2602210+09:00 START smoke_phase_fourier PID=34584
2026-12-04T15:29:57.5282618+09:00 DONE smoke_phase_fourier EXIT=0
2026-12-04T15:29:57.5302651+09:00 START full_phase_fourier PID=34584
2026-12-04T15:37:07.2206922+09:00 DONE full_phase_fourier EXIT=0
```

## [LOG] status_phase_geometry_mlp

```text
2026-12-04T15:29:45.2617263+09:00 START smoke_phase_geometry_mlp PID=38908
2026-12-04T15:29:59.5665605+09:00 DONE smoke_phase_geometry_mlp EXIT=0
2026-12-04T15:29:59.5680637+09:00 START full_phase_geometry_mlp PID=38908
2026-12-04T15:37:08.1600309+09:00 DONE full_phase_geometry_mlp EXIT=0
```

## [LOG] full_phase_fourier

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE phase_fourier 0 672
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE phase_fourier 1 648
DONE phase_fourier nominal 10.92830747389106
BANK_SEED_DONE phase_fourier nominal 200000
DONE phase_fourier unseen_aod 7.337693890089125
BANK_SEED_DONE phase_fourier unseen_aod 200000
```

## [LOG] full_phase_geometry_mlp

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE phase_geometry_mlp 0 672
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE phase_geometry_mlp 1 648
DONE phase_geometry_mlp nominal 10.847229598992254
BANK_SEED_DONE phase_geometry_mlp nominal 200000
DONE phase_geometry_mlp unseen_aod 7.238766016657231
BANK_SEED_DONE phase_geometry_mlp unseen_aod 200000
```

## [LOG] timing

```text
DONE cache_exact nominal 11.153980966244292
DONE phase_fourier nominal 10.959788188114002
DONE phase_geometry_mlp nominal 10.880036002650547
DONE gs_full nominal 12.929690621823056
```
