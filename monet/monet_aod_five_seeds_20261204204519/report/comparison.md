# MONET full-duplex — seed 0–4

Batch `monet_aod_five_seeds_20261204204519` [CSV]. Đã thu 175/175 dòng phương pháp × seed × AoD.
N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot. Mỗi seed có bộ kênh riêng, 100 episode × 150 slot mỗi mốc, dùng chung giữa các phương pháp.
Fourier và MLP dùng chung beamformer và ranker nền cố định. Bộ mask và bộ xếp hạng physics được huấn luyện lại theo seed. Hai bản Hùng được huấn luyện lại theo seed.
Các ô ghi covert sum rate trung bình ± độ lệch chuẩn giữa các seed (bit/s/Hz). Số trong ngoặc là số seed đã có.

| Virtual AoD μ | **Fourier + physics (Proposed)** | MLP + physics (ablation) | PGA–WMMSE | Mao MA-PDA | Hung-PPO | Hung-TD3 | FPA-WMMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 13.0411 ± 0.0936 (5) | 13.0446 ± 0.0667 (5) | 14.0762 ± 0.1228 (5) | 6.1209 ± 0.0827 (5) | 0.0339 ± 0.0138 (5) | 0.0022 ± 0.0033 (5) | 11.5816 ± 0.1860 (5) |
| 0.05 | 7.5615 ± 0.1355 (5) | 7.5487 ± 0.1187 (5) | 7.4644 ± 0.1872 (5) | 1.6680 ± 0.1791 (5) | 0.0346 ± 0.0134 (5) | 0.0024 ± 0.0041 (5) | 6.9761 ± 0.1652 (5) |
| 0.10 | 2.5722 ± 0.1021 (5) | 2.5183 ± 0.0997 (5) | 2.4067 ± 0.1428 (5) | 0.7266 ± 0.1388 (5) | 0.0357 ± 0.0138 (5) | 0.0021 ± 0.0033 (5) | 2.4043 ± 0.1513 (5) |
| 0.15 | 0.9659 ± 0.0752 (5) | 0.9532 ± 0.0711 (5) | 0.9101 ± 0.0969 (5) | 0.3928 ± 0.0983 (5) | 0.0352 ± 0.0124 (5) | 0.0025 ± 0.0038 (5) | 0.9104 ± 0.0908 (5) |
| 0.20 | 0.4233 ± 0.0456 (5) | 0.4221 ± 0.0501 (5) | 0.4029 ± 0.0490 (5) | 0.2597 ± 0.0707 (5) | 0.0349 ± 0.0143 (5) | 0.0025 ± 0.0034 (5) | 0.4058 ± 0.0505 (5) |
