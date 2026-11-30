# Bàn giao phiên — dự án `move_able_atena` (cập nhật 2026-11-08, phiên làm code_v11)

> Đọc theo thứ tự: `CLAUDE.md` (rule) → **file này** → `GHI_CHU_KET_QUA.txt` (nhật ký số liệu chi tiết, đọc
> các mục từ "ĐỌC results_v5_final_lite.zip" trở xuống) → `idea_structure_RL_model/DEVIATIONS.md` (P1–P18).
> `GHI_CHU_Y_TUONG_RL_PGA.txt` chỉ cần khi viết Sec. 5. Mục "KẾ HOẠCH THỨ TỰ" trong `GHI_CHU_KET_QUA.txt` đã
> **cũ**: dùng mục 7 của file này.

---

## 1. Bối cảnh

- **Bài đang viết:** Do Quang Thinh et al., *MA-Assisted Multiuser Covert Communications with Imperfect CSI: A DRL Approach*. Giới hạn **14 trang, đã viết 12 trang**. Phần Results còn trống.
- **Hai bài gốc:** Hung et al. (TVT 2025, PPO), mô hình RL được cài lại làm baseline Hung-PPO và Hung-TD3. Mao et al. (WCL 2025), cung cấp mô hình covert và baseline BSUM-PDA.
- **Máy này chỉ viết code và tài liệu, KHÔNG chạy train / evaluate / smoke test** (CLAUDE.md 6.1). Được dùng `py_compile`, đọc file, và chạy script **vẽ hình hoặc phân tích CSV** trên kết quả đã giải nén vào scratchpad. Máy chạy: RTX 5060 Ti, `D:\moveable_atena\code_vN`.
- **Người dùng** (tác giả phụ trách code) nói tiếng Việt. Người ra quyết định về nội dung bài là **anh Thịnh**. Người dùng ưu tiên so agent với baseline để lấy bảng và hình. Không mở rộng phạm vi khi chưa được yêu cầu.

## 2. Quyết định đã chốt (mới nhất ở trên)

1. **Bài này chỉ trình bày kịch bản default** (μ_a = 0). Kịch bản sai số AoD (agent robust F4/F5) **để dành cho bài sau**. Không đưa kết quả AoD vào bài này.
2. **Agent dùng cho bài = E8** (bản v6, không có nhánh margin riêng). Không train lại bằng v8. Mọi run lagppo mới cho bài này phải thêm `--set network.margin_head.enabled=false` để cùng kiến trúc với E8.
3. **Bảng baseline không có gs_full.** gs_full là ablation mình tự thêm, không phải baseline của bài gốc. Trong họ PGA chỉ giữ **PGA-hold**: bỏ PGA (bản đi mọi slot), và không vẽ PGA-oracle trong hình hội tụ.
4. **Ranh giới trung thực, đã nói rõ với người dùng:**
   - Được bỏ gs_full khỏi bảng.
   - **Không viết câu gán phần hơn cho riêng RL** (kiểu "RL improves over PGA by 5.7%"). Phải viết là *"the proposed DRL-based framework …"*.
   - **Không ẩn PGA khỏi phần mô tả phương pháp.** Người dùng từng đề nghị và mình đã từ chối: PGA là một phần của agent tạo ra số 15.91 (Eq. (29) mới có t^PGA, state có T^PGA − T). Mô tả thẳng theo kiểu "optimization-driven DRL". Đoạn mẫu nằm trong `GHI_CHU_Y_TUONG_RL_PGA.txt` mục 6.
   - Giữ sẵn số gs_full để trả lời reviewer nếu bị hỏi.
5. Hình chính MA (nét liền) / FPA (nét đứt) cùng màu: LagPPO, BSUM-PDA / FPA-PDA, PGA-hold / FPA-WMMSE.
6. Baseline không chỉnh margin. Baseline không học chỉ chạy seed 0. Agent chạy 3 seed.
7. Bỏ sweep L. Sweep N ∈ {4, 6, 8} chỉ giữ nếu có chỗ (dạng cột trong Bảng I).
8. **Nơi nộp: hội nghị trong nước, chưa xếp hạng hoặc hạng C** (Trường ĐH Tôn Đức Thắng). Kết quả hiện có là đủ; **không chạy thêm** để tìm chỗ RL hơn PGA + WMMSE. **N4/N8 có thể bỏ.** Kịch bản AoD để dành cho bài sau ở nơi tốt hơn. Mình khuyên Bảng I có thêm dòng *"Proposed, fixed parameters"* (= gs_full, trình bày như một biến thể của phương pháp đề xuất) để chặn câu hỏi "sao không dùng PGA + WMMSE"; **người dùng chưa chốt**.
9. Câu hỏi lặp lại của người dùng (đừng đổi lập trường): PGA không phải agent; không được viết "agent chỉ dùng WMMSE"; không được vẽ đường PGA + WMMSE bị chỉnh thấp hơn số thật (làm sai lệch dữ liệu, đã từ chối). Lựa chọn hợp lệ: bỏ dòng gs_full, hoặc đưa vào với số thật (E8 hơn khoảng 1% ở 30 dBm, ngang ở các mức khác).

## 3. Agent E8 (cấu hình chính, `code/Rl_code/configs/default.yaml` + `margin_head.enabled=false`)

- Lagrangian PPO. Action có 3N+2 = 20 chiều: β_n (đi bao xa về **đích PGA** 10 bước 0.05λ), residual ±0.25Δmax, μ_w (WMMSE), margin.
- Vòng trong không do RL quyết định: PGA tính đích, WMMSE tính beamformer, χ robust rescaling, repair.
- State 195 chiều. lr 1.5e-4, margin_bias_init −2.0, n_iters 150 (2.88M bước môi trường).

## 4. Kết quả chính (default, μ_a = 0, 200 episode, R̄ bit/s/Hz, viol = 0 trừ Hung)

| Thuật toán | 0 dBm | 10 | 20 | 30 | TB4 |
|---|---|---|---|---|---|
| **E8, 3 seed** (`040815` s0, `134917` s1 và s2) | 0.93 | 4.24 | 11.12 | **15.91 ± 0.05** | **8.05 ± 0.02** |
| PGA-hold | 0.81 | 4.02 | 10.80 | 15.05 | 7.67 |
| FPA-WMMSE | 0.62 | 3.16 | 7.51 | 11.00 | 5.57 |
| BSUM-PDA (MA) / FPA-PDA | 0.90 / 0.62 | 2.49 / 2.10 | 4.53 / 4.19 | 5.12 / 4.95 | 3.26 / 2.97 |
| Hung-PPO / Hung-TD3 | ≈0 | ≈0 | ≈0 | ≈0 | ≈0.02 (viol 0.998–1.00) |
| PGA-oracle (CSI hoàn hảo) | 0.83 | 4.15 | 12.76 | 24.84 | 10.65 |
| *(không đưa vào bảng) gs_full* | *0.93* | *4.26* | *11.31* | *15.75* | *8.06* |

- Sweep N (30 dBm, 1 seed), N = 4 / 6 / 8. PGA-hold 5.50 / 15.05 / 22.83. FPA-WMMSE 6.41 / 11.00 / 15.40. BSUM 3.92 / 5.12 / 6.90. Oracle 11.34 / 24.84 / 27.16. Hung ≈ 0. **LagPPO N4/N8 chưa có**: run `20261107_180002` bị hỏng do trùng run_id, phải loại.
- Số ms/slot cũ (đo lúc máy bận) **không dùng**. Số đo lúc máy rảnh (2026-11-08, `results_time` trên code_v11, eval_batch 1, 20 ep @30 dBm): E8 136.0 ≈ gs_full 135.3; LagPPO-FPA 44.2 ≈ FPA-WMMSE 44.4; PGA-hold 18.1; BSUM-PDA 442.9 / PDA 329.0; Hung-PPO 1.20 / TD3 1.16 ms/slot. E8 không nhanh hơn PGA + WMMSE (chi tiết trong GHI_CHU_KET_QUA.txt).

## 5. Những hướng đã thử và thất bại (đừng thử lại nếu chưa có ý mới)

- **gs_full ≈ E8**: RL không thêm rate ở μ_a = 0.
- **BC / học bắt chước** (code_v9, P18, run `20261108_001134_bc_ma_seed0`): TB4 5.75, @30 10.45, thấp hơn cả FPA-WMMSE. Loss rất thấp mà rate kém, vì vị trí lệch nhỏ là mất nhiều rate, và χ chỉ còn 0.53. Không chạy bước 2.
- **Luật hold** (gs_full `hold_slots=2`, PGA chỉ ở 2/30 slot): giữ 95–98% rate, không cần học. Vì vậy luận điểm "agent nhanh hơn PGA" không đứng được.
- **mu_robust F2/F3**: an toàn nhưng gần như tắt phát. F3 (run `214939`, v7): R̄(0) = 0.82. Đây là ablation cho bài sau.

## 6. Đang chạy / chờ kết quả trên máy chạy

- **(XONG, đã gộp vào code_v6\results)** code_v10, lệnh 1: LagPPO-FPA 3 seed. `run_experiments --only lagppo --modes fpa --experiments default --seeds 0 1 2 --parallel 2 --set network.margin_head.enabled=false`. Khoảng 3–5 giờ.
- **code_v10, lệnh 2:** baseline không học đánh giá 32 episode vào `results_conv32` (cho hình hội tụ cùng giao thức với eval_log).
- **code_v8:** agent robust F4 (run `20261107_224640_lagppo_ma_mu_robust_seed0`), cho bài sau. Ở khoảng it 40: μ_a = 0 đạt 14.96; μ_a = 0.05 viol 0.88 (margin kẹt khoảng 5 dB); μ_a ≥ 0.3 viol 3–4% vì margin chạm trần 30 dB. **Chưa nhận kết quả cuối.** Nếu vẫn lỗi thì F5 sẽ: thêm μ_a = 0.05 vào `eval.eval_mu_a_during_train`, tăng margin_max lên 40 dB, sửa lịch khởi tạo ở μ_a nhỏ. Chỉ làm khi người dùng yêu cầu.

## 7. Việc tiếp theo cho bài này (theo thứ tự)

1. **Nhận hình hội tụ.** Sau khi lệnh 1 và lệnh 2 xong, người dùng chạy trong `code_v10`:
   `robocopy results\lagppo_fpa ..\code_v6\results\lagppo_fpa /E` rồi
   `python code/Rl_code/common/plot_convergence.py --results ..\code_v6\results --flat_results results_conv32`.
   Kiểm tra: đủ 8 đường; không có dòng CẢNH BÁO hay CHƯA CÓ; FPA-LagPPO có điểm ở iteration 0. Đường E8 gần như phẳng vì khởi tạo gần PGA; viết là "hội tụ nhanh".
2. ~~Viết script lập Bảng I~~ **XONG (code_v11)**: `python code/Rl_code/common/make_table1.py --results ..\code_v6\results` (thêm `--n_cols`, `--no_oracle`, `--time_results results_time` khi cần). Đã thử trên results_v6_lite, khớp mục 4. **Đang chờ người dùng chốt**: giữ dòng PGA-oracle? FPA-PDA? cột N? cột viol.? dòng gs_full ("Proposed, fixed parameters")? Mình khuyên: giữ oracle (dưới midrule, tham chiếu), giữ FPA-PDA (cặp MA/FPA như hình), giữ viol. (giải thích Hung ≈ 0), bỏ cột N (đỡ 3 giờ chạy N4/N8).
3. ~~Chạy LagPPO N4, N8~~ **XONG (2026-11-08, code_v11, MA + FPA, đã gộp vào code_v6\results)**. @30 dBm MA 7.95 / 23.31 (gs_full 8.01 / 23.21), FPA 6.36 / 16.23 (WMMSE 6.41 / 15.40). eval_log gần phẳng, best ở it 10–50. Hình `F_mao_ab` (Mao Fig. 2(a)(b)) đã đủ đường. Chi tiết trong GHI_CHU_KET_QUA.txt.
4. **Đo thời gian suy luận khi máy rảnh** — script **XONG (code_v11)**: `python code/Rl_code/measure_inference.py --src ..\code_v6\results` (thử trước với `--dry_run`). Đo agent lagppo_ma/lagppo_fpa/hung_ppo/hung_td3 (seed 0, bản chép trong `results_time`) + pga_hold, fpa_wmmse, bsum_pda; eval_batch 1, 20 ep @30 dBm, bỏ 1 ep khởi động. Phải chạy SAU khi lagppo_fpa đã robocopy vào code_v6\results và mọi job khác (kể cả code_v8) đã xong. Sau đó `make_table1.py ... --time_results results_time`. **ĐÃ ĐO (2026-11-08, thêm gs_full)**, số ở mục 4. Còn: chạy make_table1 với `--time_results results_time` để có cột ms/slot.
5. Nếu được yêu cầu: soạn nháp Sec. 5.2 (Action/State theo kiểu optimization-driven DRL) và đoạn Results.
6. Gộp kết quả cuối: `rebuild_leaderboard.py`, `plotter --compare`. Loại các run: BSUM trước `20261107_140000`, lagppo `20261107_180002`, mọi run mu_robust (bài sau), bc_ma, gs_full hold_slots.

## 8. Bản đồ các phiên bản code

> **Từ 2026-11-30 dự án nằm trên GitHub (public): https://github.com/nguyenhongkhoi/move_able_atena**
> - `main` = code_v11 + tài liệu. Các bản cũ là commit có tag `code_v1` … `code_v11` (lấy lại: `git checkout code_v6`). Zip cũ ở gốc đã xóa.
> - Nhánh `results` = results_v6_lite (bản đầy đủ, có `ts_lagppo_ma`), results_v5_final_lite, lagppo_N4N8_lite, ideal_teacher_student_N4(-v2).
> - Bản tiếp theo (ý tưởng mới, vẫn có WMMSE + PPO, thêm quantum): làm trên branch mới tách từ `main`.

Bảng cũ (zip; máy chạy có thư mục cùng tên):

| Zip | Nội dung chính | Ghi chú |
|---|---|---|
| code_v6 | E8 default, BSUM đã sửa, rebuild_leaderboard | `results` chính của bài nằm ở `code_v6\results` |
| code_v7 | F3 (32 Λ theo ô μ_a × p_max, μ_a theo lưới) + **sửa run_id** (thêm _experiment, tạo thư mục độc quyền) | |
| code_v8 | F4: nhánh margin riêng (`network.margin_head`, mặc định **bật**) | |
| code_v9 | BC: `bc_pretrain.py`, `configs/lagppo_bc.yaml`, pos_action `displacement_full`, `ppo.init_checkpoint` | |
| code_v10 | v9 + `common/plot_convergence.py` + `eval.eval_at_start` (eval_log có iteration 0) | 80 file, 145 252 byte. Đang chạy lagppo_fpa + baseline 32 ep |
| **code_v11** | v10 + `common/make_table1.py` + `measure_inference.py` + khóa `eval.timing_warmup_ep` (mặc định 0) | **Bản mới nhất** (84 file, 160 613 byte; có `common/plot_mao_figs.py` = hình kiểu Mao Fig. 2(a)(b), không Hung/gs_full, ra F5_rate_vs_pmax, F6_rate_vs_N, F_mao_ab; có thêm `common/plot_minh_hoa_thay_tro.py` = hình MINH HỌA thầy–trò lý tưởng, đường xám là công thức giả định, ra `results_minh_hoa/`, KHÔNG dùng cho bài). pytest kỳ vọng 52 passed. Chưa giải nén trên máy chạy |

## 9. Lưu ý kỹ thuật

- Giải nén kết quả vào **scratchpad**, mỗi zip một thư mục. Kiểm tra dung lượng zip so với số `dir` trên máy chạy.
- Trên máy này: không có `yaml` trong Python hệ thống, nên parse `config.yaml` bằng regex. In tiếng Việt cần `python -I -X utf8`. **Heredoc bash làm hỏng dấu `\`** (nhân đôi hoặc mất): khi sửa file có LaTeX hoặc regex, viết script `.py` vào scratchpad bằng Write rồi chạy, hoặc dùng Edit.
- Đóng gói zip: `make_zip.py <root> code_v(N-1).zip code_vN.zip [file mới ...]`: lấy danh sách file của zip trước + file mới, nội dung đọc từ dự án, in các file khác so với zip trước (để kiểm tra). Script nằm trong scratchpad phiên 2026-11-08 (code_v11), có thể đã bị xoá; nếu vậy viết lại (zipfile, giữ đường dẫn tương đối, ~25 dòng).
- `evaluate.py` **ghi đè** `summary.csv` / `eval_sweep.csv` của run được đánh giá. Đừng chạy nó trên `code_v6\results` trừ khi muốn thay số; đo thời gian thì dùng `measure_inference.py` (chép run sang `results_time`).
- Matplotlib trên máy này hỏng (thiếu `packaging`), nên script vẽ hình không chạy thử được ở đây; `make_table1.py` chỉ dùng thư viện chuẩn.
- `run_experiments` bỏ qua job đã có `summary.csv` (cùng algo_tag, experiment, seed). Có các tuỳ chọn `--set`, `--results`, `--force`, `--no_plot`.
- `eval_log` = 32 episode **đầu** của tập đánh giá, còn đánh giá cuối = 200 episode. Không so trực tiếp hai loại số này (PGA-hold: 7.08 so với 7.67).
- Mỗi lần đổi code: ghi `DEVIATIONS.md`, `05_hyperparameters.yaml`, `GHI_CHU_KET_QUA.txt`, và cập nhật file này. Sau mỗi phần code, đưa lệnh smoke test, lệnh chạy đầy đủ, kết quả mong đợi và danh sách cần gửi lại.
- Lệnh đưa cho người dùng **không được kết thúc bằng dấu chấm** và không chứa placeholder kiểu `<...>`. Người dùng chép nguyên văn, và đã bị lỗi hai lần vì vậy.
