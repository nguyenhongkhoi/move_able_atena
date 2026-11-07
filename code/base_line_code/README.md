# Baseline

Mọi baseline dùng **chung môi trường và common** trong `code/Rl_code/` (import, không copy), cùng seed,
cùng số bước, cùng kịch bản đánh giá với model đề xuất. Chi tiết: `idea_structure_RL_model/06_baselines.md`.

| # | Thư mục | Có học? | MA / FPA | Nguồn |
|---|---|---|---|---|
| B1 | `fpa_wmmse/` | Không | FPA | [Của tôi, Sec. 6.2 (i)] |
| B2 | `pga/` (`configs/pga.yaml`, `configs/pga_hold.yaml`) | Không | MA | [Của tôi, Sec. 6.2 (iii)–(iv)] — giữ bản thắng ở `default` |
| B3 | `pga_oracle/` | Không | MA | [Của tôi, Sec. 6.2 (v)] — CSI hoàn hảo |
| B4 | `bsum_pda/` | Không | MA + FPA (= FPA-PDA) | [Gốc-Mao, Alg. 1–2] |
| B5 | `hung_ppo/` | PPO | MA + FPA | [Gốc-Hung, Sec. III] — train lại |
| B6 | `hung_td3/` | TD3 | MA + FPA | [Gốc-Hung, Sec. IV] — train lại |
| B7 | `gs_full/` | Không | MA | [Của tôi, ablation "không RL"] — vòng trong agent (PGA + WMMSE + chi), beta = 1, margin 0 |

Công cụ chẩn đoán: `bsum_pda/diag_bsum.py` — kiểm tra chất lượng PDA và độ dịch SCA của BSUM-PDA (không ghi leaderboard).

> ⚠️ Hung không nêu hyper-param PPO/TD3 → dùng **bộ khả thi** (`configs/hung_ppo.yaml`, `configs/hung_td3.yaml`).
> Có thể train lại với bộ khác bằng `--set ppo.lr=...` / `--set td3.lr_actor=...`.

## Chạy

```bash
# một baseline
python code/base_line_code/bsum_pda/run.py --seed 0 --experiment default --antenna_mode ma
python code/base_line_code/hung_td3/train.py --seed 0 --experiment N8 --antenna_mode fpa
# tất cả baseline (bỏ qua job đã xong)
python code/base_line_code/run_all_baselines.py --parallel 3
python code/base_line_code/run_all_baselines.py --smoke_test        # thử nhanh mọi baseline
```

Cấu hình: `configs/<tên>.yaml` kế thừa `code/Rl_code/configs/default.yaml` qua khóa `_base_`.
