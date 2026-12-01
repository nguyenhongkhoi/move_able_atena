# Tham số tùy chỉnh — bài MONET (cập nhật 2026-12-01)

Mọi khóa dưới đây đặt được bằng `--set khoa=gia_tri` (train.py, run.py của baseline, evaluate.py) hoặc trong
`common_set` / `grid` của file kế hoạch (`code/Rl_code/plans/*.json`, sinh job bằng `monet_plan.py`).
Giá trị mặc định nằm ở `code/Rl_code/configs/default.yaml`; `--experiment monet` ghi đè thêm (common/experiments.py).
**Không dùng dấu cách trong giá trị** (list viết `[a,b]`).

## 1. Hệ thống (system.*, power.*, time.*)
| Khóa | MONET mặc định | Ý nghĩa |
|---|---|---|
| `system.N` | 6 | số anten di động (đổi N → agent phải train lại) |
| `system.K` | 3 (monet) | số user |
| `system.L_users` / `system.L_warden` | 4 / 1 (monet) | số path user / warden. Null bậc 1 cần N ≥ K + 3·L_warden |
| `system.region_A` | 4 (λ) | cạnh vùng di chuyển |
| `system.fpa_spacing` | 0.5 (λ) | bước lưới FPA |
| `power.p_max_train_dBm` | [-5, 30] | khoảng p_max rút khi train |
| `power.p_max_eval_dBm` | [-5,0,...,30] (monet) | các điểm sweep p_max |
| `time.N_s` / `time.T_b` | 150 / 30 | số slot / slot mỗi block |

## 2. Active warden + CSI (monet.*) — warden ĐỨNG YÊN, chỉ jam pha training
| Khóa | Mặc định | Ý nghĩa / nguồn |
|---|---|---|
| `monet.P_J_train_dBm` | [-10, 30] | khi TRAIN: mỗi instance rút P_J ~ U[lo, hi] dBm; `null` = dùng P_J_dBm |
| `monet.P_J_dBm` | 20 [chưa chốt] | P_J khi ĐÁNH GIÁ (summary, sweep p_max/eps_a); `null` = không jam |
| `monet.eps_a_max` | 0.02 rad | sai số AoD warden khi không jam (kế hoạch mục 5) |
| `monet.c_a` | 0.02 [tự đặt] | ε_a = min(ε_a_max, c_a/√γ_J); ≈ cận 3σ CRB với M = 64 mẫu, N = 6 |
| `monet.delta0_max` | 0.1 | sai số gain warden khi không jam (δ0 bản hội nghị) |
| `monet.c_g` | 0.1 [tự đặt] | δ0 = min(δ0_max, c_g/√γ_J) + ξ_g τ; ≈ cận 2σ |
| `monet.xi_g` | 0 | trôi gain theo tuổi ước lượng (warden đứng yên → 0) |
| `monet.L_rho` | √2 | hằng Lipschitz góc → hướng ảo |
| `monet.mu_mult` | 100 | trọng số rò rỉ tương đối trong WMMSE |
| `monet.mu_norm_iter` | true | chuẩn hóa μ mỗi vòng WMMSE (Remark 2.7) |
| `monet.chi_mode` / `monet.gamma0_mode` | aod / aod | `gain_only` = thiết kế CŨ (baseline "không biết AoD") |
| `monet.obs_extra` | true | state +4: ε_ρ, ε_g/‖ĝ0‖, τ/T_b, log10(1+γ_J) |
| `csi.nu` | 0.1 | ν0 — sai số gain user khi không jam (ν² = ν0²(1+γ_J)) |
| `csi.warden_err_mode` | ball | sai số gain warden đều trong quả cầu (`worst` chưa hỗ trợ MONET) |
| (đã BỎ) `monet.v_w`, `slot_s`, `heading_std` | — | mô hình warden di chuyển; đặt ≠ 0 → báo lỗi |

γ_J [dB] ≈ P_J [dBm] − 16.4 với d0 ≈ 375 m, σ² = −90 dBm. P_J < ~16 dBm: jam gần như không tác dụng.

## 3. Sweep khi đánh giá (eval.*, sweeps.*)
| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `eval.final_sweeps` | [p_max, eps_a, P_J] (monet) | sweep ghi vào eval_sweep.csv (bỏ bớt để chạy nhanh) |
| `sweeps.eps_a_values` | [0, 0.005, 0.01, 0.02, 0.05, 0.1] | lưới ε_a_max |
| `sweeps.P_J_dBm_values` | [-10, 0, 10, 20, 30] | lưới P_J |
| `sweeps.eval_p_max_dBm` | 30 | p_max cho sweep eps_a / P_J / N |
| `eval.n_eval_ep_final` | 200 | số episode đánh giá cuối |
| `runtime.results_root` | results | thư mục kết quả (MONET mới: results_static) |

## 4. Agent (env.*, network.*, ppo.*)
| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `env.interface_overrides.pos_action` | pga_guided | `displacement` = RL tự đi (không PGA, xem qppo_scratch.yaml) |
| `env.pos_residual_scale` | 0.25 | độ lệch tối đa khỏi đích PGA (× Δmax); boost = 1.0 |
| `env.obs_grad` / `env.obs_target` | true / true | state có gradient / đích PGA |
| `env.pga_target_iters` / `env.pga_target_step` | 10 / 0.05 | số bước / bước (λ) PGA tính đích |
| `network.type` | mlp | `vqc` / `hybrid` / `mlp_matched` |
| `network.vqc.n_qubits` / `n_layers` / `reupload` | 8 / 4 / true | ablation lượng tử (bảng B2) |
| `network.pos_beta_bias_init` | 1.1 (β≈0.9) | boost: 2.5 (β≈0.99 = gs_full) |
| `network.log_std_init` | -1.0 | độ nhiễu khám phá ban đầu |
| `ppo.lr` / `ppo.n_iters` / `ppo.n_epochs` | 1.5e-4 / 150 / 10 | |
| `ppo.entropy_coef` | 0 | |
| `env.n_envs` | 128 | số môi trường song song |
| `beamforming.wmmse_iters` | 8 | số vòng WMMSE |

## 5. Cách dùng nhanh
- Một lệnh lẻ (máy chạy, từ gốc repo):
  `D:\workspaceq\venv\Scripts\python.exe code/Rl_code/train.py --config code/Rl_code/configs/qppo.yaml --experiment monet --seed 0 --set system.N=8 --set monet.P_J_dBm=10 --set runtime.results_root=results_test`
- Nhiều thí nghiệm: viết `code/Rl_code/plans/<ten>.json` (mẫu: `monet_N_sweep.json`, `monet_PJ_dense.json`,
  `monet_CRB_sens.json`) → trên máy code: `python code/Rl_code/monet_plan.py code/Rl_code/plans/<ten>.json`
  → file `tools_runner/jobs/<ten>_<may>.txt` → scp sang `D:\workspaceq\_setup\` → chạy
  `tools_runner/monet_runner.ps1 -Repo <dir> -Jobs <file> -Stream A -Tag <t> [-Setup] [-Affinity mask]` mỗi luồng (WMI).
- Đánh giá lại agent đã train với lưới khác, KHÔNG ghi đè run gốc:
  `python code/Rl_code/evaluate.py --run results_static/qppo_ma/<run_id> --out results_static/qppo_ma/<run_id>_pjdense --sweeps P_J --set sweeps.P_J_dBm_values=[-10,-5,0,5,10,15,20,25,30]`
