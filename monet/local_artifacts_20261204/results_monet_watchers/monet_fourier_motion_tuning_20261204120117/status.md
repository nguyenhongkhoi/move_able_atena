# MONET Fourier — monet_fourier_motion_tuning_20261204120117

Trạng thái: **đã xong** [LOG], Busan, launcher PID 13880.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| fixed_candidates | nominal | 10.0509 | 0.000% | -1.1943 | -2.0494 |
| fixed_candidates | unseen_aod | 7.1743 | 0.000% | -0.3853 | — |
| learned_steps | nominal | 9.9615 | 0.000% | -1.2837 | -2.1388 |
| learned_steps | unseen_aod | 7.0441 | 0.000% | -0.5155 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| fourier+base | 13.118 | 15.191 |
| fixed_candidates | 15.352 | 19.172 |
| learned_steps | 14.684 | 19.182 |
| gs_full | 36.557 | 37.241 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

## [LOG] status

```text
2026-12-04T12:01:51.1242835+09:00 LAUNCH_PID=13880 CPU_AFFINITY=16
2026-12-04T12:01:51.1648722+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T12:01:51.2004825+09:00 WORKER fixed_candidates PID=38328
2026-12-04T12:01:51.2093171+09:00 WORKER learned_steps PID=17740
2026-12-04T12:07:36.0606008+09:00 START timing PID=13880
2026-12-04T12:09:54.7727790+09:00 DONE timing EXIT=0
2026-12-04T12:09:54.7737783+09:00 ALL_DONE EXIT=0
```

## [LOG] status_fixed_candidates

```text
2026-12-04T12:01:51.4114338+09:00 START smoke_fixed_candidates PID=38328
2026-12-04T12:01:55.7833581+09:00 DONE smoke_fixed_candidates EXIT=0
2026-12-04T12:01:55.7853576+09:00 START full_fixed_candidates PID=38328
2026-12-04T12:04:55.6748650+09:00 DONE full_fixed_candidates EXIT=0
```

## [LOG] status_learned_steps

```text
2026-12-04T12:01:51.4199411+09:00 START smoke_learned_steps PID=17740
2026-12-04T12:01:57.7201097+09:00 DONE smoke_learned_steps EXIT=0
2026-12-04T12:01:57.7212083+09:00 START full_learned_steps PID=17740
2026-12-04T12:07:36.0385393+09:00 DONE full_learned_steps EXIT=0
```

## [LOG] full_fixed_candidates

```text
DONE fixed_candidates nominal 10.050876036547528
DONE fixed_candidates unseen_aod 7.174283387996813
```

## [LOG] full_learned_steps

```text
DATA_DONE 0 224000
DATA_DONE 0 224001
DATA_DONE 0 224002
FIT_DONE 0 2880
DATA_DONE 1 224010
DATA_DONE 1 224011
DATA_DONE 1 224012
FIT_DONE 1 2880
DONE learned_steps nominal 9.961515743122368
DONE learned_steps unseen_aod 7.044102495766671
```

## [LOG] timing

```text
DONE fourier+base nominal 11.153980966244292
DONE fixed_candidates nominal 9.500577169195994
DONE learned_steps nominal 9.736362575521508
DONE gs_full nominal 12.929690621823056
```
