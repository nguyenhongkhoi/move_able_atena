# Watcher MONET

Cập nhật 03/12/2026 19:53:43 (giờ máy code).

## PyTorch CUDA trên Netlab — Tạm dừng theo dõi

[LOG đã lưu] `monet_pytorch_cuda_20261203174952`, PID 30808. Chờ xác nhận trước khi truy vấn hoặc sử dụng Netlab.

## Ngân sách GS-Full — Xong

[CSV] `monet_gs_budget_20261203174348`. Validation 200000, 200 tập. Timing batch 1, 10 tập đo sau 1 tập làm nóng.

| PGA | WMMSE | R_bar | Giảm rate | Vi phạm | Tổng ms | PGA ms | WMMSE ms | Chi ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 8 | 12.7055 | 0.0000 | 0.00% | 36.965 | 27.933 | 8.373 | 0.235 |
| 10 | 3 | 12.4951 | 0.2104 | 0.00% | 32.839 | 28.786 | 3.388 | 0.237 |
| 10 | 1 | 12.3454 | 0.3601 | 0.00% | 29.940 | 28.071 | 1.210 | 0.237 |
| 3 | 8 | 12.2429 | 0.4626 | 0.00% | 19.460 | 10.330 | 8.466 | 0.236 |
| 3 | 3 | 12.0389 | 0.6667 | 0.00% | 14.138 | 10.143 | 3.317 | 0.247 |
| 3 | 1 | 11.8955 | 0.8101 | 0.00% | 11.924 | 10.090 | 1.188 | 0.226 |
| 1 | 8 | 12.0261 | 0.6794 | 0.00% | 14.484 | 5.185 | 8.594 | 0.241 |
| 1 | 3 | 11.8175 | 0.8881 | 0.00% | 9.089 | 5.112 | 3.307 | 0.241 |
| 1 | 1 | 11.6584 | 1.0472 | 0.00% | 6.979 | 5.103 | 1.218 | 0.233 |

Ngân sách đã cân nhắc theo kết quả GS-Full: (10,1), (3,8). Ngân sách đã duyệt cho Hybrid seed 0 là (3,8), chạy trên RTX 5060 Ti.

## Ablation Hybrid seed 0 — Cần kiểm tra

- [LOG] RTX 4090 Busan, PID 39052, `monet_qimarl_ablation_s0_20261203173633/logs/full.status.log` · TimeoutExpired
- [LOG] RTX 3060, PID 11480, `monet_qimarl_ablation_s0_20261203173633/logs/full.status.log` · SSH exit 255
- [LOG] RTX 4060 Ti, PID 28856, `monet_qimarl_ablation_s0_20261203173633/logs/full.status.log` · SSH exit 255

## Hybrid seed 0 (3,8) — Cần kiểm tra

- [LOG] RTX 5060 Ti, PID 4120, `monet_hybrid_budget_only38_20261203181506/logs/status.log` · SSH exit 255
