# Đối chứng MONET theo virtual AoD

[CSV] Bảng gốc `monet_virtual_aod_review_grid_20261204174517`. Ablation `monet_mlp_physics_ablation_20261204181656`.
Covert sum rate của ba user theo slot, lấy trung bình trên 100 episode × 150 slot.
N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot.
[CSV] PPO-MLP `monet_ppo_mlp_aod_table_20261204183958 (20261203_011849_ppo_mlpm_ma_monet_fd_N6_seed0/best_model.pt)`, đánh giá từ checkpoint validation.


| Virtual AoD μ | Fourier + physics | MLP + physics | PGA–WMMSE | Fourier − PGA | MLP − Fourier | ms/slot (Fourier / MLP / PGA) | PPO-MLP | PPO-MLP − Fourier |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | **13.1069** | 13.1157 | 14.1186 | -1.0117 | +0.0087 | 14.06 / 14.10 / 38.69 | 14.2815 | +1.1746 |
| 0.05 | **7.6712** | 7.5849 | 7.4454 | +0.2258 | -0.0863 | 14.06 / 14.10 / 38.69 | 7.5362 | -0.1350 |
| 0.10 | **2.6581** | 2.6207 | 2.4825 | +0.1757 | -0.0374 | 14.06 / 14.10 / 38.69 | 2.5108 | -0.1473 |
| 0.15 | **1.0510** | 1.0139 | 0.9926 | +0.0584 | -0.0371 | 14.06 / 14.10 / 38.69 | 0.9930 | -0.0581 |
| 0.20 | **0.4624** | 0.4702 | 0.4418 | +0.0206 | +0.0078 | 14.06 / 14.10 / 38.69 | 0.4454 | -0.0170 |

Thời gian tham chiếu CPU, batch 1, AoD danh định [CSV] Fourier + physics 13,76 ms/slot, PGA–WMMSE 36,99 ms/slot.
Đo cùng lượt [CSV], CPU một luồng, batch 1, AoD danh định, gồm tạo quan sát, chọn vị trí và xử lý tại AP. Fourier + physics 14.06, MLP + physics 14.10, PGA–WMMSE 38.69 ms/slot.
PPO-MLP đo riêng trên cùng máy và giao thức [CSV], 38.49 ms/slot.
