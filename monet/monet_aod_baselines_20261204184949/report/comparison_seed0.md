# MONET full-duplex — seed 0

Batch `monet_aod_baselines_20261204184949` [CSV].
N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot. Mỗi mốc dùng 100 episode × 150 slot, seed base 200000.

## Covert sum rate mỗi slot (bit/s/Hz)

| Virtual AoD μ | **Fourier + physics (Proposed)** | MLP + physics (ablation) | PGA–WMMSE | Mao MA-PDA | Hung-PPO | Hung-TD3 | FPA-WMMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 13.1069 | 13.1157 | 14.1186 | 6.0239 | 0.0406 | 0.0000 | 11.5122 |
| 0.05 | 7.6712 | 7.5849 | 7.4454 | 1.5787 | 0.0419 | 0.0001 | 7.0121 |
| 0.10 | 2.6581 | 2.6207 | 2.4825 | 0.6754 | 0.0434 | 0.0000 | 2.5057 |
| 0.15 | 1.0510 | 1.0139 | 0.9926 | 0.3427 | 0.0407 | 0.0000 | 0.9876 |
| 0.20 | 0.4624 | 0.4702 | 0.4418 | 0.2271 | 0.0424 | 0.0000 | 0.4468 |

## Tỷ lệ slot vi phạm covert

| Virtual AoD μ | **Fourier + physics (Proposed)** | MLP + physics (ablation) | PGA–WMMSE | Mao MA-PDA | Hung-PPO | Hung-TD3 | FPA-WMMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.00% | 0.00% | 0.00% | 51.35% | 95.00% | 100.00% | 0.00% |
| 0.05 | 0.00% | 0.00% | 0.00% | 87.51% | 94.88% | 99.99% | 0.00% |
| 0.10 | 0.00% | 0.00% | 0.00% | 94.68% | 94.79% | 100.00% | 0.00% |
| 0.15 | 0.00% | 0.00% | 0.00% | 97.40% | 94.97% | 100.00% | 0.00% |
| 0.20 | 0.00% | 0.00% | 0.00% | 98.22% | 94.79% | 100.00% | 0.00% |

## Thời gian xử lý mỗi slot

CPU một luồng, batch 1, AoD danh định. Các phương pháp có thể được đo trên CPU khác nhau.

| Phương pháp | ms/slot | Episode |
|---|---:|---:|
| **Fourier + physics (Proposed)** | 14.06 | 10 |
| MLP + physics (ablation) | 14.10 | 10 |
| PGA–WMMSE | 38.69 | 10 |
| Mao MA-PDA | 232.31 | 3 |
| Hung-PPO | 1.88 | 10 |
| Hung-TD3 | 1.80 | 10 |
| FPA-WMMSE | 15.67 | 10 |
