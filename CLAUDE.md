# CLAUDE.md — Rule tổng quát cho dự án RL `move_able_atena`

> Đặt file này ở thư mục gốc dự án. Mọi tác vụ trong dự án PHẢI tuân theo các rule dưới đây.
> Nếu rule mâu thuẫn với yêu cầu trong chat, hỏi lại người dùng trước khi làm.

---

## 0. Bối cảnh

- Dự án: áp dụng **mô hình RL trong bài báo gốc** để giải **bài toán trong bài báo đang viết** của tôi.
- Mục tiêu: (1) hiểu và ánh xạ đúng ý tưởng, (2) cài đặt model RL đề xuất, (3) cài đặt **các baseline đúng như bài báo gốc** để so sánh công bằng, (4) xuất kết quả (CSV + hình) đủ để đưa vào bài báo.

### Cấu trúc thư mục

```
move_able_atena/
├── CLAUDE.md                    # file rule này
├── source_main_idea/            # INPUT – chỉ đọc, KHÔNG sửa
│   ├── (bài báo gốc)            # chứa model RL tham chiếu
│   └── (bài báo đang viết)      # bài toán của tôi
├── idea_structure_RL_model/     # Tài liệu ý tưởng, cấu trúc, model chi tiết
├── code/
│   ├── Rl_code/                 # Code model RL đề xuất của bài này + envs/ và common/ DÙNG CHUNG
│   └── base_line_code/          # Mỗi baseline là 1 thư mục con riêng
└── results/                     # [TẠO MỚI] Kết quả chung: config, CSV, hình, log
```

---

## 1. GIAI ĐOẠN 1 — Đọc source (`source_main_idea/`)

1. Liệt kê toàn bộ file trong `source_main_idea/`, xác định file nào là **bài báo gốc**, file nào là **bài báo đang viết**. Nếu không chắc → hỏi tôi.
2. Đọc **toàn bộ** cả hai bài (kể cả phụ lục, bảng tham số, pseudo-code, hình kiến trúc).
3. Trích xuất từ **bài báo gốc**:
   - Bài toán và giả định hệ thống
   - MDP: state, action, reward, transition, episode/terminal condition, discount γ
   - Thuật toán RL (loại: DQN/PPO/SAC/DDPG/MADDPG/…), pseudo-code từng bước
   - Kiến trúc mạng: số lớp, số neuron, activation, normalization, input/output shape
   - Toàn bộ hyperparameter: lr, batch size, buffer size, γ, τ, ε-schedule, clip, số episode/step, optimizer…
   - **Danh sách baseline** và cách cấu hình từng baseline
   - Metric đánh giá, kịch bản thí nghiệm, số seed, cách vẽ hình kết quả
4. Trích xuất từ **bài báo đang viết**: bài toán, mô hình hệ thống, ràng buộc, hàm mục tiêu, tham số mô phỏng.
5. Quy tắc trung thực:
   - Mọi thông tin phải ghi rõ nguồn: `[Gốc, Sec. X / Eq. Y / Table Z]` hoặc `[Của tôi, Sec. X]`.
   - Thông tin bài báo không nêu → đánh dấu `[CHƯA RÕ]`, đề xuất giá trị hợp lý kèm lý do, và **hỏi tôi xác nhận**. Không tự bịa.

---

## 2. GIAI ĐOẠN 2 — Viết tài liệu vào `idea_structure_RL_model/`

Tạo các file sau (Markdown, tiếng Việt, công thức dùng LaTeX):

| File                       | Nội dung                                                                                      |
| -------------------------- | --------------------------------------------------------------------------------------------- |
| `00_summary.md`            | Tóm tắt 1 trang: bài toán, model RL chọn dùng, baseline, metric                               |
| `01_problem_mapping.md`    | Bảng ánh xạ **bài báo gốc ↔ bài toán của tôi** (cái gì giữ nguyên, cái gì thay đổi, vì sao)   |
| `02_mdp_design.md`         | State / Action / Reward / Transition chi tiết cho bài toán của tôi, kèm shape và miền giá trị |
| `03_model_architecture.md` | Kiến trúc mạng chi tiết + sơ đồ (Mermaid)                                                     |
| `04_algorithm.md`          | Pseudo-code huấn luyện và đánh giá                                                            |
| `05_hyperparameters.yaml`  | Toàn bộ hyperparameter, mỗi dòng có comment nguồn                                             |
| `06_baselines.md`          | Mô tả từng baseline đúng như bài báo gốc + cấu hình                                           |
| `07_experiment_plan.md`    | Kịch bản thí nghiệm, số seed, metric, danh sách hình cần vẽ                                   |
| `DEVIATIONS.md`            | Mọi điểm **khác bài báo gốc** và lý do                                                        |

➡️ **Dừng lại sau giai đoạn này, trình bày tóm tắt và chờ tôi duyệt trước khi viết code.**

---

## 3. GIAI ĐOẠN 3 — Code model đề xuất (`code/Rl_code/`)

```
code/Rl_code/
├── configs/default.yaml         # sinh từ 05_hyperparameters.yaml
├── envs/                        # môi trường bài toán của tôi (Gym-style: reset/step)
├── agents/                      # thuật toán RL
├── networks/                    # kiến trúc mạng
├── common/                      # DÙNG CHUNG với baselines (xem mục 5)
│   ├── config_manager.py
│   ├── logger.py                # CSV logger
│   ├── timer.py
│   ├── best_tracker.py
│   ├── plotter.py
│   └── seed.py
├── train.py
├── evaluate.py
└── run_experiments.py           # chạy nhiều seed / nhiều cấu hình
```

- Môi trường (`envs/`) phải là **một bản duy nhất**, dùng chung cho model đề xuất và mọi baseline → so sánh công bằng.
- Code chạy được bằng một lệnh: `python code/Rl_code/train.py --config code/Rl_code/configs/default.yaml --seed 0`.

---

## 4. GIAI ĐOẠN 4 — Baseline (`code/base_line_code/`)

```
code/base_line_code/
├── README.md                    # danh sách baseline, nguồn trong bài báo gốc, cách chạy
├── configs/<tên_baseline>.yaml
├── <tên_baseline_1>/            # mỗi baseline 1 thư mục mới
├── <tên_baseline_2>/
└── run_all_baselines.py
```

- Cài **đúng các baseline mà bài báo gốc dùng**, đúng hyperparameter bài báo gốc nêu (ghi nguồn trong config).
- Baseline không học (random, greedy, heuristic, tối ưu cổ điển…) cũng phải có và xuất log cùng định dạng.
- Import môi trường và `common/` từ `code/Rl_code/` — không copy lại.
- Baseline dùng model của bài gốc mà bài gốc không nêu hyperparameter → dùng một bộ khả thi để train lại, ghi chú rõ trong config và README là người dùng có thể train lại với bộ khác.
- Cùng seed, cùng số episode/step, cùng kịch bản đánh giá như model đề xuất.

---

## 5. YÊU CẦU BẮT BUỘC cho MỌI script chạy (model đề xuất + baseline)

### 5.1 Lưu cấu hình

- Mỗi lần chạy có `run_id = <YYYYmmdd_HHMMSS>_<algo>_seed<k>`.
- Lưu vào `results/<algo>/<run_id>/`:
  - `config.yaml` — cấu hình **đầy đủ sau khi merge** (default + tham số dòng lệnh)
  - `meta.json` — seed, thời điểm bắt đầu/kết thúc, phiên bản Python/PyTorch/NumPy, thiết bị (CPU/GPU), git commit (nếu có)
- Có thể chạy lại y hệt chỉ từ `config.yaml` đã lưu: `--config results/.../config.yaml`.

### 5.2 Đánh dấu cấu hình tốt nhất

- Metric chọn "tốt nhất" khai báo trong config (`best_metric`, `best_mode: max|min`), mặc định là metric chính của bài báo gốc.
- Trong lúc train: lưu checkpoint tốt nhất `best_model.pt` khi metric đánh giá cải thiện.
- Sau mỗi run, cập nhật `results/leaderboard.csv` (một dòng/run, gồm tham số chính + metric + thời gian) với cột `is_best` = `True` cho run tốt nhất **của từng thuật toán**.
- Sao chép cấu hình tốt nhất ra `results/<algo>/BEST_config.yaml` và in ra console:
  `★ BEST CONFIG [<algo>]: <run_id> | <metric> = <giá trị>`

### 5.3 Hiển thị thời gian chạy

- Thanh tiến trình `tqdm` theo episode: hiển thị reward hiện tại, reward trung bình gần nhất, thời gian/episode, ETA.
- In thời gian tổng của run khi kết thúc (định dạng `hh:mm:ss`).
- Ghi thời gian vào CSV: `episode_time_s`, `elapsed_s` mỗi episode; `train_time_s`, `eval_time_s`, `inference_time_ms` (thời gian ra quyết định trung bình/bước) trong summary.

### 5.4 Lưu CSV

Mã hóa `utf-8-sig` (mở được bằng Excel trên Windows), ghi **nối tiếp từng dòng** để không mất dữ liệu nếu dừng giữa chừng.

- `train_log.csv`: episode, step, reward, các thành phần reward, loss, epsilon/entropy, lr, episode_time_s, elapsed_s
- `eval_log.csv`: episode, các metric đánh giá (mean, std)
- `summary.csv`: kết quả cuối của run
- `results/comparison.csv`: gộp mọi thuật toán × seed, kèm mean ± std — dùng trực tiếp làm bảng trong bài báo

### 5.5 Vẽ hình sau khi hoàn thành

- Tự động gọi `plotter.py` khi run kết thúc; có thêm `python code/Rl_code/common/plotter.py --compare` để vẽ so sánh toàn bộ.
- Hình tối thiểu:
  1. Learning curve từng run (reward theo episode, có đường làm mượt)
  2. Learning curve so sánh model đề xuất vs baseline: **mean ± std qua các seed** (vùng tô)
  3. Bar chart metric cuối cùng của các thuật toán (có error bar)
  4. Biểu đồ so sánh thời gian huấn luyện và thời gian suy luận
  5. Các hình kết quả theo kịch bản giống bài báo gốc (ví dụ thay đổi số user/tham số hệ thống) — liệt kê trong `07_experiment_plan.md`
- Lưu cả `.png` (300 dpi) và `.pdf` vào `results/figures/`; font, cỡ chữ, màu/marker thống nhất cho từng thuật toán; nhãn trục có đơn vị.

---

## 6. Quy tắc code chung

- Python 3.10+, PyTorch; dùng `pathlib` (chạy được trên cả Windows và Linux), không hard-code đường dẫn tuyệt đối.
- Cố định seed cho `random`, `numpy`, `torch` (và CUDA nếu có).
- Hỗ trợ `--resume` từ checkpoint.
- Mỗi module có docstring; comment tiếng Việt cho phần logic chính, ghi nguồn công thức `# Eq. (5) bài báo gốc`.
- Có chế độ `--smoke_test` (vài episode) để kiểm tra nhanh toàn bộ pipeline: train → lưu config → CSV → best → hình.
- Mỗi khi viết xong một phần: đưa tôi lệnh smoke test để chạy trên máy chạy (xem mục 6.1), chờ tôi gửi kết quả rồi mới làm phần tiếp.
- File `requirements.txt` ở thư mục gốc.
- KHÔNG sửa file trong `source_main_idea/`.

### 6.1 Máy làm việc: CHỈ viết code và idea, KHÔNG chạy code

- Máy hiện tại chỉ dùng để **viết tài liệu ý tưởng và viết code**. Code được chạy trên **một máy khác** (gọi là "máy chạy").
- Trên máy này KHÔNG được: chạy train / evaluate / smoke test / `run_experiments` / baseline, cài package, kiểm tra GPU / PyTorch / CUDA.
- Được phép: đọc và ghi file, đọc và trích text PDF, các lệnh nhẹ chỉ đọc (liệt kê file, tìm kiếm), kiểm tra cú pháp tĩnh (`python -m py_compile`), vì lệnh này không thực thi code.
- Sau mỗi phần code, thay cho việc tự chạy, phải đưa ra:
  1. Lệnh chạy chính xác (smoke test và bản đầy đủ), chạy từ thư mục gốc dự án.
  2. Kết quả mong đợi: file nào được sinh ra, console in gì, giá trị nào là hợp lý.
  3. Những gì tôi cần gửi lại (log console, `train_log.csv`, `summary.csv`, hình…).
- Code không được giả định cấu hình của máy chạy: tự chọn device (`cuda` nếu có, ngược lại `cpu`), có tham số `--device` để ghi đè, đường dẫn tương đối theo `pathlib`.
- `requirements.txt` ghi rõ phiên bản; `README.md` ở thư mục gốc có hướng dẫn cài đặt và chạy trên máy chạy.
- Thư mục `results/` được sinh trên máy chạy rồi chép về máy này để phân tích và viết bài.

---

## 7. Thứ tự làm việc

1. Đọc source → 2. Viết `idea_structure_RL_model/` → **chờ duyệt** → 3. Code `code/Rl_code/common/` + `code/Rl_code/envs/` → 4. Code model đề xuất → smoke test (tôi chạy trên máy chạy) → 5. Code baseline → smoke test (tôi chạy trên máy chạy) → 6. Tôi chạy so sánh trên máy chạy và gửi `results/` về → vẽ hình, phân tích → 7. Báo cáo tóm tắt kết quả và cấu hình tốt nhất.

---

## Prompt khởi động (dán vào tin nhắn đầu tiên)

```
Đọc CLAUDE.md và làm theo. Bắt đầu GIAI ĐOẠN 1 và 2: đọc toàn bộ source trong
source_main_idea/, xác định bài báo gốc và bài báo của tôi, rồi viết tài liệu vào
idea_structure_RL_model/. Liệt kê mọi điểm [CHƯA RÕ] và dừng lại chờ tôi duyệt
trước khi viết code.
```
