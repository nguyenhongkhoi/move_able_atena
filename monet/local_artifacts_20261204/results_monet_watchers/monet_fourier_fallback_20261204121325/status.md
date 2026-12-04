# MONET Fourier — monet_fourier_fallback_20261204121325

Trạng thái: **đã xong** [LOG], Busan, launcher PID 25164.

| Run | Điều kiện | R_bar | Viol | Δ với Fourier | Δ với PGA–WMMSE |
|---|---|---:|---:|---:|---:|
| lookahead_gate | nominal | 11.0308 | 0.000% | -0.2144 | -1.0695 |
| lookahead_gate | unseen_aod | 7.5023 | 0.000% | -0.0573 | — |
| curvature_gate | nominal | 11.2529 | 0.000% | +0.0077 | -0.8474 |
| curvature_gate | unseen_aod | 7.5641 | 0.000% | +0.0045 | — |

| Run | Tổng AP trung bình (ms/slot) | p95 (ms/slot) |
|---|---:|---:|
| fourier+base | 13.292 | 15.374 |
| lookahead_gate | 16.102 | 19.298 |
| curvature_gate | 14.935 | 22.161 |
| gs_full | 36.721 | 37.495 |

[CSV] Xem summary, paired, position_audit_mean và latency trong thư mục này.

## [LOG] status

```text
2026-12-04T12:13:50.0119043+09:00 LAUNCH_PID=25164 CPU_AFFINITY=16
2026-12-04T12:13:50.0550276+09:00 GPU NVIDIA GeForce RTX 4090, 0, 64, 24075
2026-12-04T12:13:50.1256070+09:00 WORKER lookahead_gate PID=20360
2026-12-04T12:13:50.1351103+09:00 WORKER curvature_gate PID=22352
2026-12-04T12:18:11.8960245+09:00 START timing PID=25164
2026-12-04T12:20:32.9294521+09:00 DONE timing EXIT=0
2026-12-04T12:20:32.9309563+09:00 ALL_DONE EXIT=0
```

## [LOG] status_lookahead_gate

```text
2026-12-04T12:13:50.3368133+09:00 START smoke_lookahead_gate PID=20360
2026-12-04T12:14:00.7245416+09:00 DONE smoke_lookahead_gate EXIT=0
2026-12-04T12:14:00.7265415+09:00 START full_lookahead_gate PID=20360
2026-12-04T12:18:11.8717748+09:00 DONE full_lookahead_gate EXIT=0
```

## [LOG] status_curvature_gate

```text
2026-12-04T12:13:50.3438133+09:00 START smoke_curvature_gate PID=22352
2026-12-04T12:14:01.4804330+09:00 DONE smoke_curvature_gate EXIT=0
2026-12-04T12:14:01.4829427+09:00 START full_curvature_gate PID=22352
2026-12-04T12:17:39.0005364+09:00 DONE full_curvature_gate EXIT=0
```

## [LOG] full_lookahead_gate

```text
DATA_DONE lookahead_gate 0 225000
DATA_DONE lookahead_gate 0 225001
FIT_DONE lookahead_gate 0 7200
DATA_DONE lookahead_gate 1 225010
DATA_DONE lookahead_gate 1 225011
FIT_DONE lookahead_gate 1 7200
DONE lookahead_gate nominal 11.030790372644168
DONE lookahead_gate unseen_aod 7.502347337223805
```

## [LOG] full_curvature_gate

```text
DATA_DONE curvature_gate 0 225000
DATA_DONE curvature_gate 0 225001
FIT_DONE curvature_gate 0 960
DATA_DONE curvature_gate 1 225010
DATA_DONE curvature_gate 1 225011
FIT_DONE curvature_gate 1 720
DONE curvature_gate nominal 11.252895794813844
DONE curvature_gate unseen_aod 7.564075292766391
```

## [LOG] timing

```text
DONE fourier+base nominal 11.153980966244292
DONE lookahead_gate nominal 11.003144392991492
DONE curvature_gate nominal 11.232463801087768
DONE gs_full nominal 12.929690621823056
```
