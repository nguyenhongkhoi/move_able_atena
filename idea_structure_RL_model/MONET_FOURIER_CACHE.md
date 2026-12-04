# MONET full-duplex — Fourier với cache chính xác

Bản cố định dùng Fourier để đề xuất cấu hình anten, một beamformer học trên nền MMSE và phép co công suất covert. Tại mỗi slot, bộ chọn chấm năm cấu hình sau khi áp ràng buộc vị trí. Trong một pilot block, cấu hình trùng chính xác được dùng lại điểm rate ước lượng, còn chi phí dịch chuyển được tính lại từ vị trí hiện tại.

## Mốc validation

| Điều kiện | Rate (bit/s/Hz) | Vi phạm quan sát được |
|---|---:|---:|
| Chuẩn | 11,2452 | 0% |
| AoD lớn | 7,5596 | 0% |

Run `monet_fourier_position_map_20261204131307` dùng seed train 0, seed base validation 200000, 200 episode mỗi điều kiện, (N=6), (K=3), (P_{max}=30) dBm và (P_J=20) dBm. Benchmark batch 1 trên CPU một luồng ghi **8,93 ms/slot trung bình** và **13,82 ms p95**. CSV và ba checkpoint gốc nằm ở commit `7ba475742f42a51aa609ccabcc839b096db2e4e8` trên nhánh `results`, trong `monet/fourier_cache_exact_2026-12-04`.

## Tái lập validation

Các lệnh giả định repo code đang ở `main` và Python có thư viện theo `requirements.txt`.

```powershell
git fetch origin results
git worktree add --detach ../monet-fourier-artifacts 7ba475742f42a51aa609ccabcc839b096db2e4e8
$assets = Resolve-Path ../monet-fourier-artifacts/monet/fourier_cache_exact_2026-12-04
python code/Rl_code/evaluate_fourier_cache.py --checkpoint-dir $assets --out results/fourier_cache_validation --device cuda:0 --episodes 200 --batch 50 --seed-base 200000
python code/Rl_code/evaluate_fourier_cache.py --checkpoint-dir $assets --out results/fourier_cache_timing --timing --episodes 10 --batch 1 --seed-base 200000
```

File `sum_rate_by_slot.csv` báo kết quả tại từng chỉ số slot, lấy trung bình qua các episode tại đúng chỉ số đó. Chỉ số chính `sum_rate` cộng `log2(1 + SINR)` qua các user, nhân với phần thời gian còn lại sau di chuyển và gán 0 cho slot vi phạm covert. `viol_rate` báo tỷ lệ vi phạm và `unadjusted_sum_rate` là tốc độ trước hai bước hiệu chỉnh, dùng để chẩn đoán. Các cột tốc độ dùng đơn vị bit/s/Hz. Đánh giá cuối của các baseline MONET xuất cùng ba cột cho từng điểm quét.

Lệnh đầu ghi rate và tỷ lệ vi phạm trên hai điều kiện. Lệnh thứ hai đo độ trễ ở điều kiện chuẩn, CPU một luồng, batch 1, bỏ một episode warm-up khỏi số độ trễ. Mỗi lệnh yêu cầu một thư mục output mới. `manifest.json` lưu SHA-256 của các checkpoint để đối chiếu.
