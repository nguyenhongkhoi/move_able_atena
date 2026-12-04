# MONET — quyết định vị trí theo pilot block

Nhánh này dùng bản Fourier với cache đã lưu trong `main` làm điểm xuất phát. Mỗi pilot block chọn một trong ba cách đi. `fourier` giữ cách chọn cũ. `short_step` thử giữ 60% độ dài bước trên đúng các anten đang dịch. `alternate` thử ứng viên khác trong tập Fourier đã chấm. Hai cách sau chỉ có thể đổi bước ở ba slot đầu và chỉ dùng thông tin tại AP để chấp nhận bước.

## Phân tích và kiểm chứng

- `audit` rẽ nhánh từ cùng trạng thái để chấm cả ba cách qua trọn block trên cùng kênh và beamformer. CSV tách rate ba slot đầu, rate phần còn lại, tỷ lệ vi phạm, `eta`, `chi`, dịch chuyển và tỷ lệ thực sự đổi bước. Dòng `oracle_per_block` chỉ đo dư địa chọn cách đi từ các trạng thái đã lấy mẫu trên quỹ đạo Fourier.
- `train` học chênh rate tích lũy qua block. Vòng đầu lấy trạng thái từ Fourier, vòng sau lấy từ quỹ đạo do bộ chọn tạo. Kênh thật chỉ được dùng để tính nhãn mô phỏng.
- `validate` chạy trọn episode ghép cặp với Fourier ở điều kiện chuẩn, AoD lớn và tương quan fading jam 0,80. Chế độ `--timing` đo cùng hai phương án ở batch 1, CPU một luồng. Đánh giá riêng đầu block và phần về sau để kiểm tra một bước có lợi trước mắt có làm hụt rate về sau không.

## Lệnh chạy

`$assets` trỏ tới thư mục ba checkpoint đã ghi trong tài liệu Fourier cache. Chạy bằng Python của venv trên máy thí nghiệm.

```powershell
python code/Rl_code/study_fourier_block_decisions.py --task audit --checkpoint-dir $assets --out results/fourier_block_audit --device cuda:0 --episodes 200 --batch 50 --seed-base 200000
python code/Rl_code/study_fourier_block_decisions.py --task train --checkpoint-dir $assets --out results/fourier_block_train --device cuda:0 --episodes 96 --batch 24 --seed-base 237000
python code/Rl_code/study_fourier_block_decisions.py --task validate --checkpoint-dir $assets --model results/fourier_block_train/block_round2.pt --out results/fourier_block_validation --device cuda:0 --episodes 200 --batch 50 --seed-base 200000
python code/Rl_code/study_fourier_block_decisions.py --task validate --checkpoint-dir $assets --model results/fourier_block_train/block_round2.pt --out results/fourier_block_timing --timing --episodes 10 --batch 1 --seed-base 200000
```

Audit và train dùng dữ liệu riêng nên có thể chạy song song. Validation cần checkpoint đã train. Đo thời gian trên CPU khi tải nền ổn định để so độ trễ trung vị và đuôi phân bố trên cùng máy.

## Quy ước báo rate

Mỗi slot cộng rate của tất cả user, nhân hiệu suất thời gian sau dịch anten, rồi tính bằng 0 ở slot vi phạm covert. File `covert_sum_rate_by_slot.csv` ghi covert sum rate ở từng chỉ số slot, lấy trung bình qua các episode cùng điều kiện. `mean_covert_sum_rate` trong bảng tổng hợp là trung bình qua các slot và episode, đơn vị bit/s/Hz. Các cột `R_bar` và `rate` giữ nghĩa cũ để đọc lại kết quả trước đây.

Mao et al. dùng tổng rate qua user trong bài toán quasi-static, Eq. (7a). MONET giữ phép cộng qua user ở từng slot và báo thêm trung bình theo thời gian như một thống kê của quỹ đạo.
