# move_able_atena — MA-assisted multiuser covert communication (DRL)

Code cho bài *Movable-Antenna-Assisted Multiuser Covert Communications with Imperfect CSI: A DRL Approach*.
Tài liệu ý tưởng: `idea_structure_RL_model/`. Quy tắc dự án: `CLAUDE.md`.

> Máy viết code ≠ máy chạy. Mọi lệnh dưới đây chạy trên **máy chạy**, từ **thư mục gốc dự án**.

## 1. Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r code/requirements-gpu.txt                  # GPU NVIDIA, torch cu128 (driver >= 570; bắt buộc cho RTX 50xx)
#   hoặc: pip install -r requirements.txt                  # CPU / tự cài torch trước
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Phần cứng: GPU NVIDIA tầm trung 4–8 GB VRAM là đủ; RAM ≥ 16 GB (replay buffer TD3).

## 2. Kiểm tra (làm theo thứ tự, gửi output về)

```bash
python -m pytest code/Rl_code/tests -q                              # ~40 unit test
python code/Rl_code/check_env.py --device auto                      # thống kê môi trường + ms/bước
python code/Rl_code/run_experiments.py --smoke_test --parallel 2    # chạy THỬ mọi job (rất ngắn) -> results_smoke/
python code/Rl_code/run_experiments.py --dry_run                    # xem danh sách toàn bộ job thật
```

## 3. Chạy thật

```bash
# Toàn bộ kế hoạch (tự bỏ qua job đã xong -> ngắt rồi chạy lại lệnh này là tiếp tục)
python code/Rl_code/run_experiments.py --parallel 3

# Nên chạy kịch bản default trước để kiểm tra hội tụ + chọn PGA/PGA-hold:
python code/Rl_code/run_experiments.py --stage default --parallel 3
python code/Rl_code/run_experiments.py --stage rest --parallel 3

# Lọc: --only lagppo,hung_ppo  --experiments default,N8  --modes ma  --seeds 0 1 2
```

Chạy lẻ từng thuật toán:

```bash
python code/Rl_code/train.py --seed 0 --experiment default --antenna_mode ma          # LagPPO (đề xuất)
python code/base_line_code/hung_ppo/run.py --seed 0 --antenna_mode fpa                # Hung-PPO
python code/base_line_code/hung_td3/train.py --seed 0 --experiment N8                 # Hung-TD3
python code/base_line_code/bsum_pda/run.py --experiment mao_repro                     # tái tạo Mao
python code/Rl_code/train.py --resume results/lagppo_ma/<run_id>                      # chạy tiếp
python code/Rl_code/evaluate.py --run results/lagppo_ma/<run_id> --sweeps p_max       # đánh giá lại
python code/Rl_code/common/plotter.py --compare                                       # vẽ so sánh
```

Kịch bản (`--experiment`): `default` (sweep p_max), `N4`, `N8` (sweep N), `L3`…`L15` (sweep L),
`mu_robust` (sweep sai số virtual AoD), `mao_repro` (chỉ BSUM-PDA). Ghi đè bất kỳ: `--set khóa.con=giá_trị`.

## 4. Kết quả

```
results/
├── <algo>_<ma|fpa>/<run_id>/   config.yaml, meta.json, train_log.csv, eval_log.csv, best_model.pt,
│                               last.pt, eval_sweep.csv, summary.csv
├── <algo>_<ma|fpa>/BEST_config*.yaml
├── leaderboard.csv             1 dòng/run, is_best theo (thuật toán, kịch bản)
├── comparison.csv              mean ± std qua seed — bảng cho bài báo
├── comparison_sweeps.csv
├── baseline_selection.csv      PGA vs PGA-hold
├── figures/                    F2–F12 (.png 300 dpi + .pdf), runs/
└── logs/                       log từng job của run_experiments
```

## 5. Cấu trúc code

```
code/Rl_code/                  # thuật toán đề xuất + phần DÙNG CHUNG
├── configs/                   default.yaml, abl_*.yaml
├── envs/                      MÔI TRƯỜNG DUY NHẤT (kênh, covert, WMMSE, vị trí, interface)
├── common/                    config, logger, timer, best tracker, plotter, experiments, run dir
├── agents/  networks/         Lagrangian PPO, GAE, chuẩn hóa obs, MLP
├── train.py  evaluate.py  evaluation.py  run_experiments.py  check_env.py
└── tests/
code/base_line_code/           # mỗi baseline 1 thư mục (import envs/common từ Rl_code)
├── configs/  fpa_wmmse/  pga/  pga_oracle/  bsum_pda/  hung_ppo/  hung_td3/
└── run_all_baselines.py
```
