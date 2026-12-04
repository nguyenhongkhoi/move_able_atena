# MONET Fourier — monet_fourier_rollout_candidates_20261204132853

Trạng thái: **đã xong** [LOG], Busan, launcher PID 28380.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| rollout_proposer | nominal | 11.2084 | 0.000% | -0.0368 | -0.8920 |
| rollout_proposer | unseen_aod | 7.4513 | 0.000% | -0.1083 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| fourier+base | 13.486 | 15.654 |
| cache_exact | 9.343 | 14.510 |
| rollout_proposer | 9.941 | 15.387 |
| gs_full | 37.030 | 37.857 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

| Điều kiện | Số trạng thái | Gain oracle qua rollout | Tỷ lệ gain > 0,10 |
|---|---:|---:|---:|
| nominal | 2000 | 0.2405 | 50.8% |
| unseen_aod | 2000 | 0.2198 | 48.6% |

## [LOG] status

```text
2026-12-04T13:29:10.0724544+09:00 LAUNCH_PID=28380 CPU_AFFINITY=16
2026-12-04T13:29:10.1134970+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T13:29:10.1414438+09:00 WORKER oracle_inventory PID=16804
2026-12-04T13:29:10.1509448+09:00 WORKER rollout_proposer PID=13148
2026-12-04T13:34:55.9273796+09:00 START timing PID=28380
2026-12-04T13:36:58.2241355+09:00 DONE timing EXIT=0
2026-12-04T13:36:58.2251353+09:00 ALL_DONE EXIT=0
```

## [LOG] status_oracle_inventory

```text
2026-12-04T13:29:10.3623482+09:00 START smoke_oracle_inventory PID=16804
2026-12-04T13:29:17.4940274+09:00 DONE smoke_oracle_inventory EXIT=0
2026-12-04T13:29:17.4950266+09:00 START full_oracle_inventory PID=16804
2026-12-04T13:33:36.7951827+09:00 DONE full_oracle_inventory EXIT=0
```

## [LOG] status_rollout_proposer

```text
2026-12-04T13:29:10.3623482+09:00 START smoke_rollout_proposer PID=13148
2026-12-04T13:29:19.0122116+09:00 DONE smoke_rollout_proposer EXIT=0
2026-12-04T13:29:19.0147246+09:00 START full_rollout_proposer PID=13148
2026-12-04T13:34:55.8934477+09:00 DONE full_rollout_proposer EXIT=0
```

## [LOG] full_oracle_inventory

```text
COLLECT_DONE nominal 0 200000
COLLECT_DONE nominal 0 200001
COLLECT_DONE nominal 0 200002
COLLECT_DONE nominal 0 200003
ORACLE_DONE nominal 2000 0.24053206094712196
COLLECT_DONE unseen_aod 0 200000
COLLECT_DONE unseen_aod 0 200001
COLLECT_DONE unseen_aod 0 200002
COLLECT_DONE unseen_aod 0 200003
ORACLE_DONE unseen_aod 2000 0.2198242716048612
```

## [LOG] full_rollout_proposer

```text
COLLECT_DONE nominal 0 226000
COLLECT_DONE nominal 0 226001
FIT_DONE 0 5760
COLLECT_DONE nominal 1 226010
COLLECT_DONE nominal 1 226011
FIT_DONE 1 5760
DONE rollout_proposer nominal 11.208351863319054
DONE rollout_proposer unseen_aod 7.4512844576729025
```

## [LOG] timing

```text
DONE fourier+base nominal 11.153980966244292
DONE cache_exact nominal 11.153980966244292
DONE rollout_proposer nominal 10.97801515832278
DONE gs_full nominal 12.929690621823056
PARITY_PASS nominal 10
```
