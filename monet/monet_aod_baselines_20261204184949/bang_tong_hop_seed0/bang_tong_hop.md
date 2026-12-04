# MONET full-duplex — seed 0

Batch `monet_aod_baselines_20261204184949` [CSV].
N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot. Mỗi mốc dùng 100 episode × 150 slot, seed base 200000.
Mỗi ô AoD ghi covert sum rate (bit/s/Hz) / tỷ lệ slot vi phạm.

| AoD μ | **Fourier + physics (Proposed)** | MLP + physics (ablation) | PGA–WMMSE | FPA–WMMSE | Mao MA-PDA | Hung-PPO | Hung-TD3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,00 | **13,1069 / 0%** | 13,1157 / 0% | 14,1186 / 0% | 11,5122 / 0% | 6,0239 / 51,35% | 0,0406 / 95,00% | 0,0000 / 100% |
| 0,05 | **7,6712 / 0%** | 7,5849 / 0% | 7,4454 / 0% | 7,0121 / 0% | 1,5787 / 87,51% | 0,0419 / 94,88% | 0,0001 / 99,99% |
| 0,10 | **2,6581 / 0%** | 2,6207 / 0% | 2,4825 / 0% | 2,5057 / 0% | 0,6754 / 94,68% | 0,0434 / 94,79% | 0,0000 / 100% |
| 0,15 | **1,0510 / 0%** | 1,0139 / 0% | 0,9926 / 0% | 0,9876 / 0% | 0,3427 / 97,40% | 0,0407 / 94,97% | 0,0000 / 100% |
| 0,20 | **0,4624 / 0%** | 0,4702 / 0% | 0,4418 / 0% | 0,4468 / 0% | 0,2271 / 98,22% | 0,0424 / 94,79% | 0,0000 / 100% |
| **ms/slot** | **14,06** | 14,10 | 38,69 | 15,67 | 232,31 | 1,88 | 1,80 |

Thời gian đo trên CPU một luồng, batch 1, AoD danh định.
Fourier + physics, MLP + physics và PGA–WMMSE được đo trên cùng CPU, cùng lượt. Các baseline còn lại được đo trên CPU khác.

Nguồn [CSV theo seed](by_seed.csv).
