# Fourier + physics tại virtual AoD bằng 0

Mục tiêu là thu hẹp khoảng hụt 1,035 bit/s/Hz so với PGA–WMMSE trong bảng năm seed. Dùng checkpoint seed 0 của Fourier + physics để sàng lọc tại AoD 0 với 6 anten và 3 user. AP phát ở 30 dBm, warden jam pilot và mọi slot dữ liệu ở 20 dBm.

| Method | Chọn vị trí | Beam thực thi |
|---|---|---|
| `physics` | Fourier + physics gốc | Beam học cố định |
| `pga_wmmse` | PGA đầy đủ | WMMSE đầy đủ |
| `physics_wmmse` | Fourier + physics gốc | WMMSE đầy đủ |
| `pga_frozen` | PGA đầy đủ | Beam học cố định |
| `physics_warm1` | Fourier + physics gốc | Beam học, thử thêm một vòng WMMSE với beam học làm khởi tạo |

Hai bản đổi chéo đo ảnh hưởng khi thay một thành phần trong hệ thống chạy đủ episode. Beam mới có thể đổi CQI và quyết định ở slot sau. Vì vậy các chênh lệch phản ánh từng cấu hình trên cả quỹ đạo. Trong `physics_warm1`, quyết định chọn vị trí dùng nguyên selector gốc. Sau khi chốt vị trí, chỉ nhận beam cập nhật nếu rate trên CSI mà AP có, sau khi nhân `chi`, cao hơn. Môi trường áp lại chi và đo covert trên kênh thật như đối chứng.

## Chạy trên máy thí nghiệm

Checkout `exp/monet-fourier-zero-aod`. Đặt `$PilotPython` là Python của venv, `$PilotAssets` là thư mục `monet/fourier_cache_exact_2026-12-04` và `$FourierRankers` là `repo/full/rankers.pt` từ run `monet_fourier_physics_features_20261204152948`. Các đường dẫn output dưới đây phải mới.

```powershell
$SharedArgs = @('evaluate','--checkpoint-dir',$PilotAssets,'--rankers',$FourierRankers,'--mu','0','--seed-base','200000','--train-seed','0')
$AllMethods = @('physics','physics_wmmse','pga_frozen','physics_warm1','pga_wmmse')
& $PilotPython code/Rl_code/evaluate_virtual_aod.py @SharedArgs --methods @AllMethods --device cuda:0 --batch 2 --episodes 2 --slots 3 --out results_fourier_zero/smoke
& $PilotPython code/Rl_code/evaluate_virtual_aod.py @SharedArgs --methods @AllMethods --device cuda:0 --batch 20 --episodes 200 --out results_fourier_zero/validation
& $PilotPython code/Rl_code/evaluate_virtual_aod.py @SharedArgs --methods physics physics_warm1 pga_wmmse --device cpu --timing --batch 1 --episodes 10 --out results_fourier_zero/timing
```

Đọc `summary.csv` cho covert sum-rate, vi phạm, mức di chuyển, `warm_accept_frac` và ms/slot. `paired.csv` lưu chênh lệch với đối chứng và CI 95% ghép cặp. Mốc sàng lọc ban đầu là tăng khoảng 0,3 bit/s/Hz trở lên so với Fourier + physics, vẫn giữ 0% vi phạm và giảm thời gian suy luận so với PGA–WMMSE. Cần xác nhận thêm seed nếu qua mốc sàng lọc.
