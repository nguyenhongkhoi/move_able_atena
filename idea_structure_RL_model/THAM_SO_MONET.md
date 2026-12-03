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

### Jam cả pilot và dữ liệu

`--experiment monet_fd` dùng Willie đứng yên, một anten song công, khử tự nhiễu lý tưởng và
cùng một công suất jam ở cả hai pha. `--experiment monet_fd_pilot_control` dùng cùng giao thức
đánh giá và seed nhưng chỉ jam pilot. Hai kịch bản ghi vào hai thư mục kết quả riêng.
Quan sát cho hai kịch bản đều lấy AoD warden ước lượng ở đầu block để khớp với PGA và WMMSE.

- Gốc và khoảng cách AP–node giữ như MONET. Phương vị hình học độc lập chỉ dùng để tính
  khoảng cách Willie–user, với sàn tham chiếu 1 m cho suy hao. Link Willie–user là Rayleigh
  và giữ cố định trong từng block.
- `monet.jam_measurement_samples=64` là mặc định để thử, chỉnh được qua `--set`. Mỗi user
  báo công suất nhiễu tổng đo từ số mẫu hữu hạn trước khe đầu block. QPPO nhận thêm ba giá
  trị đã log hóa. PGA/WMMSE và BSUM-PDA dùng kênh user đã chuẩn hóa theo báo cáo. Kênh
  warden, ngưỡng DEP và phép co robust giữ cùng mô hình pilot-only.
- `data_inr_true_mean` và `data_inr_est_mean` trong CSV là tỷ số jam dữ liệu trên nhiễu nền,
  lấy trung bình trên người dùng, episode và khe dữ liệu, ở thang tuyến tính.
- Validation chọn checkpoint dùng seed base 200000. Test dùng seed base 100000, còn
  FPA-WMMSE chọn trọng số trên seed riêng. Cả hai plan có 19 phương pháp tại từng $N=4,6,8$,
  seed huấn luyện 0, 200 episode/điểm và bảng chính ở $P_{\max}=30$, $P_J=20$ dBm.
  Tạm gác QPPO hybrid và LagPPO MLP256 theo phạm vi thí nghiệm đã chốt.

Sinh danh sách lệnh từ máy code bằng Python tiêu chuẩn.

```powershell
py -3 code/Rl_code/monet_plan.py code/Rl_code/plans/monet_fd.json --list
py -3 code/Rl_code/monet_plan.py code/Rl_code/plans/monet_fd_pilot_control.json --list
```

Bỏ `--list` để sinh file jobs. Khi nhánh full-duplex đã có trên GitHub, truyền
`-Branch feature/monet-full-duplex` cho launcher ở luồng `-Setup` và dùng thư mục checkout riêng.

Đo độ trễ tuần tự trên một máy rảnh. `--plan` lấy đúng phương pháp và cấu hình MONET,
chọn checkpoint đã hoàn tất theo kịch bản, số anten và seed. Dùng `--N 6` cho bảng chính
hoặc bỏ `--N` để đo tất cả các mức trong plan. Có thể thêm `--dry_run` để xem lệnh.
Mỗi cấu hình đo dùng một thư mục `--dst` để bảng lấy kết quả từ cùng phần cứng và tham số đo.

```powershell
$python = 'D:\workspaceq\venv\Scripts\python.exe'
& $python code/Rl_code/measure_inference.py --plan code/Rl_code/plans/monet_fd.json `
  --src results_monet_fd --dst results_monet_fd_time --N 6 --seed 0 --device cuda --p_max 30
py -3 code/Rl_code/common/make_table1.py --results results_monet_fd --experiment monet_fd `
  --N 6 --n_cols --time_results results_monet_fd_time
```

`--N` khi xuất bảng chọn checkpoint cho các cột công suất và thời gian. `--n_cols` thêm
rate ở 30 dBm của từng mức anten. Với biểu đồ, `plotter.py --compare --results results_monet_fd`
vẽ riêng từng $N$ cho sweep công suất, AoD và jam, đồng thời vẽ một hình chung cho sweep $N$.

Khi đánh giá checkpoint chỉ jam pilot dưới nhiễu data mà giữ nguyên cả chính sách và bộ
tạo búp sóng, dùng chính config của run, ghi vào đường dẫn mới và gắn nhãn riêng.

```powershell
$python = 'D:\workspaceq\venv\Scripts\python.exe'
& $python code/Rl_code/evaluate.py --run '<thu-muc-run-pilot>' --out '<thu-muc-moi>' `
  --sweeps p_max,P_J --set experiment=monet_fd_frozen --set monet.data_jamming=true `
  --set monet.data_jam_feedback=false --set monet.P_J_dBm=20 --set runtime.results_root=results_monet_fd_frozen
```

### Jam pha pilot
- Một lệnh lẻ (máy chạy, từ gốc repo):
  `D:\workspaceq\venv\Scripts\python.exe code/Rl_code/train.py --config code/Rl_code/configs/qppo.yaml --experiment monet --seed 0 --set system.N=8 --set monet.P_J_dBm=10 --set runtime.results_root=results_test`
- Nhiều thí nghiệm: viết `code/Rl_code/plans/<ten>.json` (mẫu: `monet_N_sweep.json`, `monet_PJ_dense.json`,
  `monet_CRB_sens.json`) → trên máy code: `python code/Rl_code/monet_plan.py code/Rl_code/plans/<ten>.json`
  → file `tools_runner/jobs/<ten>_<may>.txt` → scp sang `D:\workspaceq\_setup\` → chạy
  `tools_runner/monet_runner.ps1 -Repo <dir> -Jobs <file> -Stream A -Tag <t> [-Setup] [-Affinity mask]` mỗi luồng (WMI).
- Đánh giá lại agent đã train với lưới khác, KHÔNG ghi đè run gốc:
  `python code/Rl_code/evaluate.py --run results_static/qppo_ma/<run_id> --out results_static/qppo_ma/<run_id>_pjdense --sweeps P_J --set sweeps.P_J_dBm_values=[-10,-5,0,5,10,15,20,25,30]`

## 6. Giao thức QIMARL cho Proposed Hybrid biên độ

Nhánh `exp/monet-qimarl-protocol` tách từ `f4fc775`. Các plan sau sinh danh sách lệnh, thực hiện trên máy chạy sau khi được duyệt.

| Cấu hình / plan | Nội dung |
|---|---|
| `qppo_amplitude_mlp.yaml` | Proposed 4 qubit, ZZ vòng, có khối cục bộ |
| `ppo_mlp_matched_amp.yaml` | MLP tự chọn độ rộng gần số tham số actor Hybrid, critic giữ `[50,50]` |
| `qppo_amplitude_6q_all.yaml` | 6 qubit với 6 Z đơn và 15 ZZ mọi cặp, tổng 21 đặc trưng cho 19 action tại $N=6$ |
| `plans/monet_qimarl_table.json` | Ba actor, $N=6$, seed 0–4, chọn checkpoint trên validation. MLP 256 dùng hai critic `[50,50]` như Hybrid và MLP ghép tham số. Cả ba tắt margin head |
| `plans/monet_qimarl_ablation.json` | 4 qubit với `z_zz_all`, 6 qubit với `zz_ring` và `z_zz_all`, cùng `local_block=false`. Plan có seed 0–2, lấy `--seed 0` cho vòng đầu |
| `plans/monet_qimarl_robust.json` | CPU, GS-Full $w_\rho\in\{0.3,1,3\}$, validation. Chạy khi máy rảnh |

`monet.aod_penalty_weight` chỉ điều chỉnh số hạng AoD trong ma trận phạt của bước WMMSE.
PGA và beamformer khởi tạo lúc reset giữ trọng số 1. Phép co $\chi$ tiếp tục dùng cận robust gốc.

`eval.channel_sampling=cpu` sinh hình học, gain, sai số ước lượng và nhiễu Willie–user trên CPU, sau đó đưa
tensor sang thiết bị đánh giá. Các phương pháp cùng seed base, cấu hình kênh và batch 50 dùng cùng mẫu.
Cả validation trong lúc train và lượt đánh giá cuối đều dùng cách sinh này. Lúc chọn checkpoint,
mỗi mức công suất dùng 32 episode trên seed base 200000. Các cấu hình cũ mặc định lấy mẫu theo thiết bị.
`network.amplitude.readout=z_zz_all` cho 10 đầu đo ở 4 qubit và 21 ở 6 qubit.
`network.amplitude.local_block=false` bỏ khối cục bộ và giữ các lớp strongly entangling.

Sinh lệnh để kiểm tra trước khi chạy:

```powershell
python code/Rl_code/monet_plan.py code/Rl_code/plans/monet_qimarl_table.json --list
python code/Rl_code/monet_plan.py code/Rl_code/plans/monet_qimarl_ablation.json --seed 0 --list
python code/Rl_code/monet_plan.py code/Rl_code/plans/monet_qimarl_table.json --antennas 4 8 --algo qppo_amplitude_mlp --list
```

Giữ validation `200000` để chọn checkpoint. Sau khi chốt, dùng seed base test độc lập **760000**, 200 episode
mỗi điểm. $N=6$ có điều kiện chuẩn, $P_J=35$ dBm ngoài miền train $[-10,30]$, sai số AoD lớn với
`eps_a_max=0.05` và `c_a=0.10`, cùng stress `data_fading_corr=0.8`. Trong `unseen_aod`,
AP biết cận AoD đã tăng và dùng cận đó trong quan sát, WMMSE và phép co robust. AoD thật vẫn là đại lượng
cần ước lượng. Ba stress chạy riêng.
$N=8$ có dòng chuẩn từ checkpoint train cho 8 anten.

```powershell
$python = 'D:\workspaceq\venv\Scripts\python.exe'
& $python code/Rl_code/evaluate.py --run '<run-validation>' --qimarl-test --device cuda:0 --out '<test-root>/<run-id>'
```

Baseline không học dùng entry point riêng với `--experiment monet_fd --seed 0 --set system.N=6 --set eval.qimarl_split=test --set runtime.results_root=<test-root>`.
Dùng quy tắc cấu hình baseline tương ứng trong plan gốc `monet_fd.json`. Với baseline học,
dùng `--qimarl-test` trên checkpoint đã chọn qua validation.

Bảng đọc `eval_sweep.csv` và `meta.json`, thống kê trên các seed train. Cột latency lấy từ benchmark
batch 1 riêng bằng `measure_inference.py` và ghép theo ID checkpoint. Chọn một profile benchmark chung.

```powershell
python code/Rl_code/common/make_param_table.py --results '<test-root>' --out-dir '<tables>' --timing-results '<benchmark-root>'
```

Để đo phần giảm rate do $\chi$ của Hybrid, chạy đánh giá CPU trong thư mục riêng, với
`--set eval.robust_diagnostics=true --set eval.channel_sampling=cpu --set eval.eval_seed_base=200000`.
Dùng `--sweeps p_max --set power.p_max_eval_dBm=[30] --n_ep 200 --out <thu-muc-moi>`.
`chi_rate_loss` là chênh rate trước/sau phép co trên cùng quỹ đạo, kênh và beamformer ứng viên, trung bình
trên mọi slot. CSV có p10/min toàn bộ và trong nhóm slot bị co. Rate trước co dùng riêng cho chẩn đoán.
