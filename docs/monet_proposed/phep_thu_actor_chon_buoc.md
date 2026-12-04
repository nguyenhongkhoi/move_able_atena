# So sánh hai actor chọn bước di chuyển anten

## Bản Fourier để đối chiếu

- Nhánh `archive/monet-fourier-physics-five-seed` tại `d1f4e7b` giữ nguyên mã đánh giá và bảng năm seed. Các run bổ sung dùng commit `a37f7a2`.
- Từ nhánh `results`, lấy thư mục `monet/fourier_cache_exact_2026-12-04` chứa beamformer, ranker nền, đầu Fourier seed 0 và manifest SHA-256. Bảng đối chiếu ở `monet/monet_aod_five_seeds_20261204204519/report`.
- Để chạy lại Fourier + physics seed 0, cần thêm `full/rankers.pt` của run `monet_fourier_physics_features_20261204152948`. Các seed 1–4 dùng `mask/fourier.pt` và `selector/rankers.pt` của từng run trong batch `monet_aod_five_seeds_20261204204519`. Các tệp riêng này không có trong hai nhánh Git trên.

## Thiết kế

Hai actor nhận cùng quan sát CSI ước lượng và đặc trưng hình học từng anten. Một gradient tại vị trí hiện tại tạo hướng, bước tiếp tuyến và mặt nạ di chuyển. Actor chọn một trong 72 lệnh, gồm giữ nguyên, 63 mặt nạ anten và 8 bước theo hướng. Môi trường chiếu và sửa khoảng cách đúng một lần cho lệnh đã chọn, rồi dùng beamformer cố định và hệ số covert `chi`.

PPO cập nhật actor từ reward covert sum-rate đã tính thời gian di chuyển, bằng 0 tại slot vi phạm. Critic MLP học trong train qua GAE. Đầu VQC mô phỏng 6 qubit, 2 lớp, đọc 11 kỳ vọng Pauli. Đầu MLP dùng cùng kích thước đầu ra 11 và gần bằng số tham số. Khi suy luận, actor xuất lệnh trực tiếp và hệ thống tính một gradient tại vị trí hiện tại.

Pilot dùng (N=6), (K=3), 30 dBm, warden jam pilot và mọi slot dữ liệu ở 20 dBm. Train luân phiên năm mốc virtual AoD. Validation dùng cùng kênh lấy mẫu trên CPU, 200 episode mỗi mốc từ seed base 200000. Chọn checkpoint ưu tiên 0 vi phạm rồi tối đa hóa covert sum-rate trung bình đều qua năm mốc. Chạy pilot một seed để sàng lọc. So sánh rate theo từng mốc và thời gian batch 1. Chênh lệch cỡ dưới 0,3 bit/s/Hz ở một seed cần thêm seed để xác nhận.

## Lệnh trên máy chạy

Checkout `exp/monet-direct-motion-actor`. Đặt `$PilotPython` là đường dẫn đầy đủ đến Python trong venv trên máy chạy, `$PilotAssets` là thư mục checkpoint chung trên và `$FourierRankers` là đường dẫn tới ranker physics seed 0. Chạy từ gốc repo. Dùng thư mục output mới cho mỗi lệnh.

Smoke cho cả hai đầu actor với một lượt cập nhật PPO.

```powershell
foreach ($PilotMethod in @('direct_vqc','direct_mlp')) {
    & $PilotPython code/Rl_code/train_direct_motion.py --method $PilotMethod --checkpoint-dir $PilotAssets --out "results_direct_smoke/$PilotMethod" --device cuda:0 --train-seed 0 --updates 1 --batch 2 --train-slots 3 --val-slots 3 --val-episodes 2 --epochs 1 --minibatch 6 --train-mu 0.05 --validation-mu 0.05
    if ($LASTEXITCODE -ne 0) { throw "Smoke failed for $PilotMethod" }
}
```

Sau smoke, đặt hai lệnh train vào hai tiến trình riêng trên tài nguyên đã được kiểm tra. Mỗi output có `meta.json`, `train_log.csv`, `eval_log.csv`, `best.pt` và `last.pt`.

```powershell
& $PilotPython code/Rl_code/train_direct_motion.py --method direct_vqc --checkpoint-dir $PilotAssets --out results_direct_pilot/direct_vqc --device cuda:0 --train-seed 0 --train-seed-base 300000 --validation-seed-base 200000 --train-mu 0 0.05 0.10 0.15 0.20 --validation-mu 0 0.05 0.10 0.15 0.20 --updates 60 --batch 20 --val-episodes 200 --validate-every 20 --epochs 4 --minibatch 512 --lr 0.0003
& $PilotPython code/Rl_code/train_direct_motion.py --method direct_mlp --checkpoint-dir $PilotAssets --out results_direct_pilot/direct_mlp --device cuda:0 --train-seed 0 --train-seed-base 300000 --validation-seed-base 200000 --train-mu 0 0.05 0.10 0.15 0.20 --validation-mu 0 0.05 0.10 0.15 0.20 --updates 60 --batch 20 --val-episodes 200 --validate-every 20 --epochs 4 --minibatch 512 --lr 0.0003
```

Đối chiếu ba bản trên cùng bộ kênh validation. Lệnh thứ hai đo thời gian CPU một luồng, batch 1, trên cùng máy sau khi các job dùng CPU dừng. Hai lượt tạo `summary.csv`, `episodes.csv`, `paired.csv` và báo cáo theo slot. Giữ test chính thức riêng để dùng sau khi chốt kiến trúc.

```powershell
& $PilotPython code/Rl_code/evaluate_virtual_aod.py evaluate --methods direct_vqc direct_mlp physics --checkpoint-dir $PilotAssets --rankers $FourierRankers --direct-vqc-checkpoint results_direct_pilot/direct_vqc/best.pt --direct-mlp-checkpoint results_direct_pilot/direct_mlp/best.pt --mu 0 0.05 0.10 0.15 0.20 --device cuda:0 --batch 20 --episodes 200 --seed-base 200000 --train-seed 0 --out results_direct_pilot/validation
& $PilotPython code/Rl_code/evaluate_virtual_aod.py evaluate --methods direct_vqc direct_mlp physics --checkpoint-dir $PilotAssets --rankers $FourierRankers --direct-vqc-checkpoint results_direct_pilot/direct_vqc/best.pt --direct-mlp-checkpoint results_direct_pilot/direct_mlp/best.pt --mu 0 0.05 0.10 0.15 0.20 --device cpu --timing --batch 1 --episodes 10 --seed-base 200000 --train-seed 0 --out results_direct_pilot/timing
```
