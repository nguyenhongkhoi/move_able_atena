# MONET · Warden đứng yên · Seed 0

Bản lưu các run đã có cả `summary.csv` và `eval_sweep.csv` ngày 02/12/2026 (giờ Việt Nam). Xem `manifest.csv` để tra run, máy, thư mục nguồn và số điểm sweep.

- `busan`: 33 run, gồm kết quả chính, sweep số anten, lưới jamming dày và điểm perfect-CSI đã sửa tại (N=6).
- `rtx3060`: 2 run, gồm BSUM-PDA gốc FPA và oracle trước sửa.
- `rtx4060ti`: 11 run, gồm baseline cấu hình chính và hai biến thể scratch.

Các thư mục giữ nguyên CSV, cấu hình và metadata của nguồn. Những run có học đã hoàn tất có thêm log train và validation khi tồn tại.

Điểm perfect-CSI dùng code sửa `034c7bd` nằm trong `busan/move_able_atena_oracle_fix/repo/results_oracle_fix`. Các run `pga_oracle_best` cũ trong `results_static` và `results_Nsweep` được giữ để đối chiếu vì PGA khi đó không tạo được dịch chuyển. Điểm AoD bằng 0 của các phương pháp dùng đích PGA vẫn là kết quả trước bản sửa `703493f`.

QPPO Boost, LagPPO Boost và BSUM-PDA gốc MA chưa có bộ CSV cuối tại thời điểm lấy dữ liệu.
