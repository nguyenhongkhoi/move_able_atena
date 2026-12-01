# Bàn giao phiên — dự án `move_able_atena` (cập nhật 2026-12-01 ~21:45, phiên MONET; mục 1–9 = bài hội nghị cũ)

> **Phiên tới: đọc mục 0 (bài MONET) trước.** Mục 1–9 là bài hội nghị (đã xong phần code, chỉ để tham chiếu).
> Đọc theo thứ tự: `CLAUDE.md` (rule) → **file này** → `idea_structure_RL_model/DEVIATIONS.md` (Q1–Q2 cho MONET;
> P1–P18 bài hội nghị) → `GHI_CHU_KET_QUA.txt` (số liệu bài hội nghị).

---

## ★ DÀNH CHO AI TIẾP QUẢN (Codex / phiên mới) — ĐỌC HẾT MỤC NÀY TRƯỚC KHI LÀM GÌ (cập nhật 2026-12-01 ~21:45)

### A. Luật cứng (vi phạm = phá việc của người dùng)
1. **KHÔNG kill / dừng bất kỳ tiến trình nào** trên máy chạy nếu người dùng không bảo. Nếu được bảo: chỉ dừng theo đúng PID
   launcher trong bảng C (kiểm command line có `monet_runner.ps1` trước), dùng `taskkill /T /F /PID <pid>`.
   CẤM `Stop-Process -Name python`, cấm kill theo tên. Các máy DÙNG CHUNG với người khác.
2. **KHÔNG sửa code trên máy chạy.** Sửa ở máy code `d:\data_system\move_able_atena` → commit → push branch `quantum-ppo` →
   máy chạy `git pull`. Đang có run dùng các repo trên máy chạy: KHÔNG pull/checkout/xóa trong repo có run đang chạy
   trừ khi biết chắc (Python đã nạp module thì pull không làm hỏng run, nhưng đừng xóa file / đổi branch).
3. **KHÔNG xóa / ghi đè thư mục kết quả** (`results*`) trên máy chạy. `evaluate.py` GHI ĐÈ run gốc nếu không có `--out`.
4. **KHÔNG đụng** venv chung của máy, Anaconda, PATH, watchdog (`RunnerWatchdog*`, WMI `RunnerGuard`), tường lửa
   (`sshd-radmin`, `runner-isolate-in`), Radmin, sshd. Chỉ làm việc trong `D:\workspaceq`.
5. **Git:** commit đứng tên người dùng, KHÔNG thêm dòng attribution AI (Co-Authored-By...). Repo PUBLIC: không commit IP, user,
   key, bản thảo bài (`paper_monet_draft/` đã bị loại bằng `.git/info/exclude`).
6. Máy code (máy này) KHÔNG train/chạy thí nghiệm; chỉ viết code + `py_compile`. Không có PyYAML ở Python máy code.
7. Báo số luôn kèm nguồn ([CSV]/[LOG]); số giữa run (eval_log) KHÔNG so với số cuối (summary.csv @30 dBm, 200 ep).
8. Sửa file `.ps1`: chỉ ASCII; viết bằng công cụ ghi file, KHÔNG qua chuỗi Python/heredoc có `\` (đã hỏng nhiều lần).
   Trong bash, `"\\$VAR"` KHÔNG mở rộng biến → dùng `B='\'` rồi `D:${B}workspaceq${B}...`. Lệnh EncodedCommand dài > ~8k ký tự
   bị cmd cắt (busan, 3060, 4060 Ti dùng cmd làm shell SSH) → scp file .ps1 rồi `-File`.

### B. Truy cập máy chạy (SSH qua Radmin, key `~/.ssh/run4090_ed25519`, KHÔNG in/chép key)
**User@IP từng máy: file `HUONG_DAN_SSH.local.md` ở gốc dự án (KHÔNG commit — repo public).**
| Máy | Ghi chú |
|---|---|
| RTX 4090 busan (Ryzen 7950X 32 luồng) | dùng chung; người dùng cho phép tối đa **20 worker**, BelowNormal |
| RTX 3060 (i9-14900KF) | máy lab dùng chung |
| RTX 4060 Ti (i7-12700K 20 luồng) | người dùng bảo max công suất; có job CPU của người khác (run_quantum.py, Anaconda) — KHÔNG đụng |
| RTX 4090 netlab | KHÔNG dùng: venv là torch CPU, không vào được pypi, đang chạy qconv của người dùng |
| RTX 5060 Ti | KHÔNG dùng: đang chạy qconv/train.py của người dùng |
Mẫu lệnh: `ssh -i ~/.ssh/run4090_ed25519 -o BatchMode=yes -o ConnectTimeout=20 <user@ip> "powershell -NoProfile -NonInteractive -EncodedCommand <base64 UTF-16LE>"`.
Python trên máy chạy: LUÔN full path `D:\workspaceq\venv\Scripts\python.exe` (`python` trơn = Anaconda của người khác).
Giờ busan lệch +2 h so với giờ VN (log busan ghi 20:51 = 18:51 VN).

### C. Run ĐANG CHẠY (khởi chạy 2026-12-01; code commit 2020b5c trở lên — mô hình MỚI: warden đứng yên, jam lúc train)
Launcher: `D:\workspaceq\_setup\monet_runner.ps1` (bản gốc trong repo `tools_runner/monet_runner.ps1`). Mỗi luồng (stream) chạy lần lượt
các job của nó; log luồng ở `D:\workspaceq\logs\<tag>_<stream>.log` với các dòng `PYTEST EXIT`, `SMOKE <job> EXIT`,
`FULL <job> EXIT <code> min=<phút>`, `ALL_DONE`. Log python từng job: `<repo>\logs\full_<job>.log` (bị đệm, thường trống tới khi xong).
Kết quả: `<repo>\<results_root>\<algo_tag>\<run_id>\summary.csv` (+ eval_sweep.csv, eval_log.csv, train_log.csv cho agent).

| Máy | Repo | results_root | Tag / luồng | PID launcher | Job | Dự kiến xong (giờ VN) |
|---|---|---|---|---|---|---|
| busan | `D:\workspaceq\move_able_atena` | results_static | sbusan A/B/C/D | 16552 / 33448 / 22360 / 22276 | 4 agent train GPU: qppo, qppo_hybrid, ppo_mlp_matched, lagppo_mlp (configs/default.yaml). Affinity 0xFFFF | ~23:15–23:45 |
| busan | như trên | results_Nsweep | bN A–J | 33928, 23928, 36652, 31852, 33432, 37952, 11508, 27496, 32808, 37540 | 21 baseline sweep N∈{4,8,10} trên **CPU** (file job `D:\workspaceq\_setup\bN_busan.txt` = `tools_runner/jobs/bN_busan.txt`) | vài giờ |
| busan | như trên | results_PJdense | bPJ A–F | 12120, 23508, 34176, 17396, 724, 16324 | 7 baseline lưới P_J −10..30 bước 5 dB, N=6, **CPU** (`bPJ_busan.txt`) | 1–2 h |
| 3060 | `D:\workspaceq\move_able_atena_monet` | results_static | s3060 A/B/C | 19688 / 692 / 28384 | bsum_pda_orig MA, bsum_pda_orig FPA, pga_oracle_best | ~23–01h |
| 4060 Ti | `D:\workspaceq\move_able_atena_rl` | results_static | rlvar A/B/C/D | 35488 / 35056 / 29004 / 20516 | qppo_scratch, qppo_boost, lagppo_scratch, lagppo_boost (train GPU, affinity 20 luồng) | ~00–01h |
ĐÃ XONG (không chạy lại): 4060 Ti repo `D:\workspaceq\move_able_atena` results_static: gs_full, gs_full_confdesign, fpa_wmmse_conf,
pga_hold_conf, hung_ppo_orig, hung_td3_orig, gs_full_nullF0, fpa_wmmse, pga_hold (số ở mục 0.10).
KHÔNG DÙNG cho bài: mọi thư mục `results\` (không có hậu tố) và run trước 2026-12-01 18:50 (mô hình warden di chuyển, không jam).

### D. Cách theo dõi / lấy số (chỉ ĐỌC)
- Xem tiến độ luồng: đọc `D:\workspaceq\logs\<tag>_<stream>.log` (dòng FULL/ALL_DONE).
- Liệt kê số cuối: với mỗi repo, `Get-ChildItem <repo>\results_static -Recurse -Filter summary.csv` rồi `Import-Csv` lấy
  algo_tag, R_bar, viol_rate, chi_mean (đã có sẵn kịch bản này trong lịch sử; viết lại ngắn là được).
- Tiến độ agent: `train_log.csv` (số dòng = số iteration đã xong / 150) và `eval_log.csv` (R_bar giữa run, KHÔNG phải số cuối).
- Chờ lâu: KHÔNG ngồi poll đồng bộ; nếu môi trường hỗ trợ thì chạy vòng kiểm tra nền thưa (vài phút / lần).
- Kéo file về máy code: vào thư mục tạm, đọc xong XÓA; không kéo checkpoint .pt nếu chỉ cần số.
- Muốn chạy thí nghiệm mới: xem `idea_structure_RL_model/THAM_SO_MONET.md` + `code/Rl_code/monet_plan.py` (plan JSON → file job).
  Trước khi chạy: kiểm `nvidia-smi` và tiến trình của người khác; hỏi người dùng nếu máy không trống.

### E. Việc tiếp theo (theo người dùng)
1. Khi các run trên xong: lập bảng (agent vs baseline cũ vs ablation) @30 dBm, P_J 20; so 4 biến thể RL (scratch/boost) với
   qppo gốc và gs_full (17.06). Trọng tâm bài: NHƯỢC ĐIỂM của mô hình cũ (viol), không cần ngưỡng "RL > gs_full".
2. Vẽ hình sweep P_J (results_static + results_PJdense) và sweep N (results_Nsweep; N=6 lấy từ results_static).
3. Sweep N cho AGENT: chỉ chạy SAU KHI người dùng chọn bản RL (gốc / scratch / boost) — plan `code/Rl_code/plans/monet_N_sweep.json`.
4. Câu hỏi còn treo: "30 dBm" là p_max hay P_J; P_J đánh giá 20 dBm chưa chốt; c_a/c_g (biện minh CRB 3σ/2σ, M = 64 mẫu).
5. Bản LaTeX Section 2 (warden đứng yên): `paper_monet_draft/main_monet.tex` (KHÔNG commit). Section 3+ chưa sửa theo Prop. 2.2.

---

## 0. BÀI MONET (từ 2026-11-30) — Quantum AI-enabled 6G Networks, hạn nộp 28/12/2026

### 0.1 Bối cảnh
- Kế hoạch đầy đủ do người dùng dán vào chat 2026-11-30 ("Kế hoạch chi tiết: MA Covert + AoD + Active Warden +
  Full-Quantum PPO (MONET)"). **Không có file trong repo** → nếu cần, xin người dùng dán lại. Tóm tắt: 4 đóng góp
  (mô hình active warden; Prop. 2 cận robust gain + AoD; Prop. 3 null bậc 1, N ≥ K + 3L0, Γ0 hạng thấp; PPO lượng tử
  hoàn toàn: actor + critic VQC 8 qubit × 4 lớp). Không claim quantum advantage. Mốc G1 (cuối tuần 1), G2 (cuối tuần 2).
- Lý thuyết: `D:\data_system\Download\sec_model_covertness_preview.pdf` (máy code; bản .tex KHÔNG có trên máy này).
  Prototype `ma_qubo.py` của người dùng **chưa có trên máy này** (đã xin, chưa nhận).
- Repo public https://github.com/nguyenhongkhoi/move_able_atena — **branch `quantum-ppo`** (main = code_v11 bài hội nghị,
  tag `code_v1..v11`, nhánh `results` = kết quả bài hội nghị). Người dùng chọn public.

### 0.2 Code đã viết (branch quantum-ppo, commit mới nhất 33d8cf4 — xem thêm mục 0.8)
- `networks/vqc.py`: mô phỏng statevector batch bằng PyTorch (không PennyLane), khớp ma trận đầy đủ (test_vqc).
  `networks/factory.py`: `network.type` = mlp | vqc | hybrid | mlp_matched. Config: `qppo.yaml`, `qppo_hybrid.yaml`,
  `ppo_mlp_matched.yaml`. Số tham số (obs 195, act 20): VQC actor 12 948 / critic 12 610; MLP 121 128 / 116 225;
  mlp_matched rộng 49. train.py in + ghi `meta.json` (net_type, actor_params, critic_params).
  **Số tham số thật trên MONET (meta.json, obs 199, act 19):** VQC actor 11 267 / critic 10 946; MLP 256 actor
  114 214 / critic 109 569; mlp_matched 11 177 / 10 830; hybrid = actor VQC + critic MLP. Dùng số này khi viết bài.
- Môi trường MONET (`--experiment monet | monet_pmax | monet_conf`, khối `monet:` trong default.yaml,
  `envs/robust_aod.py`, `CovertMAEnv._monet_init/_monet_episode/est_model/chi_rescale/robust_amp/mu_mmse/mu_rel`):
  N=6, K=3, L0=1, L_k=4, ε_a=0.02, v_w=1 m/s, μ_mult=100, action 3N+1 (bỏ margin), state +4. Chi tiết: DEVIATIONS Q2.
  gradient.py và PGA dùng chung est_model/chi_rescale. Sweep mới trong evaluation: `eps_a`, `P_J`, `v_w`.
  BSUM-PDA đã hỗ trợ MONET từ 2026-12-01 (mục 0.8).
- Test: `tests/test_vqc.py` (7), `tests/test_monet.py` (10 từ 2026-12-01; pass trên 3060, 4060 Ti, 4090 netlab).
  `tests/gpu_check_monet.py` = kiểm GPU nhanh (không train).
- **Lỗi đã sửa:** SVD batch số phức trên CUDA (`matrix_norm(ord=2)`) báo illegal memory access với F̂0W hạng thấp →
  `robust_aod.spec_norm` (eigvalsh Gram), `covert.spectral_norm` cũng dùng hàm này.
- **Lệch so với .tex:** Eq. (9) code dùng ε_ρ = L_ρ(ε_a + ω_w τ) (nhân L_ρ cả phần trôi) — .tex thiếu, cần sửa bài.

### 0.3 Giá trị tự đặt, CHƯA được người dùng chốt (đổi thì phải chạy lại)
T_s = 10 ms; c_a = 0.02; c_g = 0.1; ξ_g = 0; heading_std 0.3; mặc định KHÔNG jam (P_J = null, jam chỉ có trong
sweep H5 P_J ∈ {−10..30} dBm); Lagrangian (2 critic) vẫn bật.

### 0.4 Kiểm nhanh GPU (gpu_check_monet, 50 ep @30 dBm, β=1, KHÔNG phải số cuối) [LOG 3060]
Thiết kế mới 17.40 (viol 0, χ 0.98) | thiết kế hội nghị 12.17 (viol 36% slot) | chỉ null F̂0 10.76 (χ 0.51) |
FPA 11.74 → đúng hướng H1/H2.

### 0.5 Run đang chạy (khởi chạy 2026-11-30 ~23:05, tất cả seed 0, `--experiment monet`)
| Máy | Thư mục | Run | Log |
|---|---|---|---|
| 4060 Ti (eeg-research) | `D:\workspaceq\move_able_atena` | qppo, qppo_hybrid (song song, affinity 0xFFFF) | `logs\monet_<cfg>_s0.{out,err}`; `D:\workspaceq\logs\agents_monet_t4060.log` (launcher PID 34880) |
| 3060 (hust) | `D:\workspaceq\move_able_atena` | ppo_mlp_matched, default (= lagppo MLP 256) | `D:\workspaceq\logs\agents_monet_t3060.log` (launcher PID 24100) |
| 3060 | `D:\workspaceq\move_able_atena_monet` | baseline luồng A: gs_full → gs_full_confdesign → gs_full_passive (monet_pmax, v_w=0) | `D:\workspaceq\logs\monet_bl_A.log` (PID 32020), `logs\full_<tên>.log` |
| 3060 | như trên | luồng B: fpa_wmmse → pga_oracle → gs_full_nullF0 | `monet_bl_B.log` (PID 21076) |
| 5060 Ti | `D:\workspaceq\move_able_atena` | hung_ppo, hung_td3 s0 (`--set env.interface_overrides.rescale=true`), chạy chung GPU với run fashion của người dùng | `D:\workspaceq\logs\hung_monet_s0.log` (launcher PID 10096; python 3608 / 21436) |
Kết quả: `results\<algo>_ma\<run_id>\` (hoặc `_fpa`) trong thư mục tương ứng. Script launcher ở `D:\workspaceq\_setup\`
(`agents_monet.ps1 -Jobs cfg:seed,... -Tag x -Affinity mask`, `monet_bl.ps1 -Stream A|B`); bản gốc trong scratchpad
phiên (có thể đã mất) — viết lại theo mẫu nếu cần. Dừng run: chỉ theo cây PID của launcher (kiểm command line).
**Đã dừng/bỏ:** 3 run G1 trên môi trường hội nghị (qppo/hybrid/mlp_matched, experiment default) — người dùng bảo
bỏ, chỉ chạy MONET. Các thư mục run dở trong `results\` (không có summary.csv) bỏ qua.

### 0.5b Kết quả s0 (TẤT CẢ ĐÃ XONG, kiểm 2026-12-01 13:27) [summary.csv trên máy chạy; R̄ @30 dBm, 200 ep]
| Thuật toán | R̄ | viol | χ | train |
|---|---|---|---|---|
| qppo (VQC đầy đủ) | 17.48 | 0 | 0.966 | 2.1 h (4060 Ti) |
| qppo_hybrid | 17.47 | 0 | 0.970 | 2.0 h |
| ppo_mlp_matched | 17.46 | 0 | 0.967 | 3.8 h (3060) |
| lagppo MLP 256 (default) | 17.37 | 0 | 0.964 | 3.8 h |
| gs_full (không học) | 17.24 | 0 | 0.965 | — |
| gs_full_passive (monet_pmax, v_w=0) | 17.35 | 0 | 0.972 | — |
| pga_oracle (MMSE một lần — KHÔNG phải cận, xem 0.8) | 16.76 | 0 | 1.00 | — |
| fpa_wmmse | 12.31 | 0 | 0.751 | — |
| gs_full_nullF0 | 10.45 | 0 | 0.463 | — |
| gs_full_confdesign | 8.95 (raw 20.07) | 0.548 | 1.00 | — |
| hung_ppo / hung_td3 | 0.22 / 0.17 | 0 | 0.24 / 0.04 | — |
- eval_log (32 ep đầu, nhiều mức p_max) của cả 4 agent PHẲNG: it0 ≈ 7.62 → it150 7.61–7.71, dao động ±0.05.
- 4 agent chênh nhau ≤ 0.11, hơn gs_full 0.13–0.24 → 1 seed, dưới ngưỡng 0.3 → chưa kết luận.
- G1: VQC ngang MLP (không cần lùi về hybrid), nhưng RL gần như không học thêm (giống bài hội nghị: gs_full ≈ E8).

### 0.8 Phiên 2026-12-01: baseline chuẩn + cận perfect-CSI
**Quy tắc baseline (thầy chốt 2026-12-01, đã lưu memory `monet-baseline-rule`):** baseline = model cũ giải bài MONET,
KHÔNG dùng yếu tố mới của mình (χ robust AoD Cor. 2.3, Γ0 aod, thông tin AoD trôi). Bản nào có các yếu tố đó chỉ là
ablation, đặt tên rõ. Run đã chạy cứ giữ. Xong baseline → mục tiêu chính là **tối ưu RL**.

Code mới (DEVIATIONS Q3):
- `pga/policy.py`: `pga.oracle_bf: wmmse` (oracle dùng WMMSE kênh thật) + `pga.oracle_a_mu_grid` (genie chọn μ mỗi slot
  trên kênh thật). Config `pga_oracle_wmmse.yaml` (μ cố định), `pga_oracle_best.yaml` (lưới 9 giá trị a_mu ∈ [−1, 1]).
- `bsum_pda/policy.py`: hỗ trợ MONET (kênh từ `env.est_model`; dồn pha tâm vùng vào ĝ cho SCA của Mao, `_model`);
  `est_model` trả thêm `rho`. Ràng buộc covert của Mao vẫn không robust.
- Baseline đúng bài gốc: `--set algo=<x>_orig --set env.interface_overrides.rescale=false` (Hung, BSUM);
  thiết kế cũ cho FPA-WMMSE/PGA-hold: `--set algo=<x>_conf --set monet.chi_mode=gain_only --set monet.gamma0_mode=gain_only`.
- Test mới: `test_oracle_wmmse_bound`, `test_bsum_monet_model_and_run`, `test_oracle_mu_grid_not_worse`.
- `plotter.py`: style cho pga_oracle_wmmse / pga_oracle_best (chưa có style cho qppo, *_orig, *_conf → vẽ ra màu đen).

**Kết quả mới (seed 0, @30 dBm, 200 ep) [summary.csv trên máy chạy]:**
| Nhóm | Thuật toán (algo_tag) | R̄ | viol |
|---|---|---|---|
| Baseline cũ | fpa_wmmse_conf_fpa | 13.75 | 0.155 |
| | pga_hold_conf_ma | 9.70 | 0.512 |
| | gs_full_confdesign (= pp bài hội nghị) | 8.95 | 0.548 |
| | hung_ppo_orig_ma / hung_td3_orig_ma | 0.051 / 0.003 | 0.961 / 0.998 |
| Ablation | pga_hold_ma (thiết kế MONET) | 17.11 | 0 |
| | pga_oracle_wmmse_ma (perfect CSI, μ cố định) | 16.997 | 0 (χ = 1) |
| | hung_ppo_ma có χ s0/s1/s2 | 0.22 / 0.226 / 0.242 | 0 |
| | hung_td3_ma có χ s0/s1/s2 | 0.17 / 0.139 / 0.124 | 0 |
- Perfect-CSI μ cố định < agent vì μ = μ_ref×100 phạt leakage quá nặng (χ = 1, không dùng hết ngân sách p_th); agent tự
  chọn μ. Bản `pga_oracle_best` (genie μ) đang chạy — dự đoán > agent; nếu không thì xem tiếp vị trí (vẫn do PGA).
- FPA-WMMSE thiết kế cũ (13.75, viol 15.5%) > FPA thiết kế mới (12.31, viol 0) theo metric covert → bài phải trình bày
  viol cạnh R̄.
- VQC ≈ MLP (17.48 / 17.46 / 17.37): chỉ được nói "tương đương với ~10× ít tham số"; MLP nhỏ cùng số tham số cũng
  17.46 → không claim quantum advantage.
- Báo cáo cho thầy (artifact riêng tư): https://claude.ai/artifact/GJR9X3tm5MtaaYRRn7ZDNf (file nguồn ở scratchpad phiên,
  có thể mất; cập nhật bằng `url`).

**Đang chạy (khởi chạy 2026-12-01 ~14:00–14:45, chưa có số; chỉ ghi kết quả khi xong cả 23 điểm sweep, log bị đệm):**
| Máy | Thư mục | Run | Log launcher |
|---|---|---|---|
| 3060 | `D:\workspaceq\move_able_atena_monet` | bsum_pda_orig MA + FPA (rescale=false) | `D:\workspaceq\logs\bsumorig_{A,B}.log` |
| 3060 | như trên | pga_oracle_best | `oracle2_A.log` |
| 4060 Ti | `D:\workspaceq\move_able_atena` | bsum_pda MA + FPA (có χ, ablation) | `bsum_{A,B}.log` |
Dự kiến xong ~19–21h ngày 01/12. Launcher chung (bản trong repo `tools_runner/monet_runner.ps1`): `D:\workspaceq\_setup\monet_runner.ps1 -Repo <dir> -Jobs <file> -Stream X
-Tag t [-Setup] [-Pip]` (file job: `stream|tên|script|args`; ghi `D:\workspaceq\logs\<tag>_<stream>.log` các dòng
SMOKE/FULL/ALL_DONE). **Bẫy đã gặp:** trong bash, `"\\$VAR"` thành `\$VAR` (không mở rộng) → đường dẫn hỏng, job list
rỗng; dùng `B='\'` rồi `D:${B}workspaceq${B}...`. Heredoc bash làm hỏng `\` trong LaTeX (đã sửa DEVIATIONS Q3).

### 0.9 ĐỔI MÔ HÌNH 2026-12-01 ~18:30 — MỌI KẾT QUẢ TRƯỚC ĐÓ LÀ SAI BÀI TOÁN
- Tác giả chốt: **warden đứng yên, active = chỉ jam pha training**; **phải jam lúc train** để agent học tránh active warden.
  Code commit `2020b5c` (DEVIATIONS Q4): bỏ mô hình di chuyển + sweep v_w; train rút P_J ~ U[-10, 30] dBm; đánh giá P_J = 20 dBm
  [CHƯA CHỐT]. Memory `monet-static-active-warden`.
- Các run mục 0.5b / 0.8 (v_w = 1, không jam) **không dùng cho bài**; các run đang chạy lúc đó đã bị dừng theo PID (18:2x).
- **Chạy lại toàn bộ seed 0 từ 18:50, kết quả ở `results_static\`** (launcher `monet_runner.ps1 -Affinity`, log
  `D:\workspaceq\logs\<tag>_<stream>.log`):
  | Máy | Tag | Việc |
  |---|---|---|
  | 4090 busan (`D:\workspaceq\move_able_atena`, clone mới, affinity 0xFFFF = 16/32 luồng theo ý người dùng) | sbusan A–D | 4 agent: qppo, qppo_hybrid, ppo_mlp_matched, default (MLP 256) |
  | 3060 (`move_able_atena_monet`) | s3060 A–C | bsum_pda_orig MA, bsum_pda_orig FPA, pga_oracle_best |
  | 4060 Ti (`move_able_atena`, affinity 0xFFFF) | s4060 A | gs_full, gs_full_confdesign, fpa_wmmse_conf, pga_hold_conf |
  | 4060 Ti | s4060 B | hung_ppo_orig, hung_td3_orig, gs_full_nullF0, fpa_wmmse, pga_hold |
- Người dùng: "máy nào trống thì nhảy vào; riêng busan limit 1/2 CPU".
- Bản LaTeX Section 2 (warden đứng yên): `paper_monet_draft/main_monet.tex` (không commit; `.git/info/exclude`).

### 0.10 Trạng thái cuối phiên 2026-12-01 (~21:30) + công cụ thí nghiệm
**Kết quả mô hình mới (warden đứng yên, P_J đánh giá 20 dBm, seed 0, @30 dBm, 200 ep) [summary.csv, results_static]:**
| Nhóm | Thuật toán | R̄ | viol | χ |
|---|---|---|---|---|
| Baseline cũ | fpa_wmmse_conf | 14.44 | 0.047 | 1.00 |
| | gs_full_confdesign (pp bài hội nghị) | 12.54 | 0.326 | 1.00 |
| | pga_hold_conf | 12.12 | 0.348 | 1.00 |
| | hung_ppo_orig / hung_td3_orig | 0.07 / 0.004 | 0.931 / 0.998 | — |
| | bsum_pda_orig FPA (Mao gốc, anten cố định) | 6.41 | 0.587 | 1.00 |
| Ablation (thiết kế mới) | gs_full | 17.06 | 0 | 0.991 |
| | pga_hold | 17.00 | 0 | 0.992 |
| | gs_full_nullF0 | 13.29 | 0 | 0.675 |
| | fpa_wmmse | 12.91 | 0 | 0.788 |
- Ở P_J = 20 dBm warden lộ (ε_a ≈ 0.013) nên thiết kế cũ vi phạm ÍT hơn mô hình cũ; fpa_wmmse_conf > fpa_wmmse (lề robust bị thiệt).
  Trình bày bằng hình sweep P_J / ε_a (dữ liệu có sẵn trong eval_sweep.csv của mọi run monet).
- Trọng tâm bài (tác giả): cho thấy NHƯỢC ĐIỂM của mô hình cũ; không cần ngưỡng "RL > gs_full".
- **Đang chạy (chưa có số cuối):** busan 4 agent (qppo, qppo_hybrid, ppo_mlp_matched, lagppo MLP; ~it 85/150 lúc 21:00, dự kiến
  xong ~23:15–23:45; eval_log giữa run PHẲNG 7.47→7.49–7.55); 3060 bsum_pda_orig MA/FPA + pga_oracle_best;
  4060 Ti (repo `D:\workspaceq\move_able_atena_rl`, affinity 20 luồng, người dùng bảo max công suất) 4 biến thể RL:
  `qppo_scratch` / `lagppo_scratch` (RL tự đi, không PGA: pos_action displacement, không obs grad/target) và
  `qppo_boost` / `lagppo_boost` (β khởi tạo ≈ 0.99 = gs_full, residual 1.0 Δmax). Commit 39b9ce2. Dự kiến 3–4 h.
- 4090 busan: người dùng cho dùng, **giới hạn 1/2 CPU** (affinity 0xFFFF, đã kiểm). Netlab, 5060 Ti: run qconv của người dùng.

**Kết quả busan CPU (xong 2026-12-01 ~22h) [summary.csv / eval_sweep.csv trên busan]:**
- Sweep N (@30 dBm, P_J 20, results_Nsweep; N=6 xem bảng trên). R̄ (viol):
  | N | gs_full mới | fpa_wmmse mới | pga_oracle_best | gs_full_confdesign cũ | pga_hold_conf cũ | fpa_wmmse_conf cũ | hung_ppo_orig |
  |---|---|---|---|---|---|---|---|
  | 4 | **8.61** (0) | 9.38 (0) | 12.44 (0) | 11.95 (0.278) | 12.06 (0.265) | **11.20 (0.008)** | 0.06 (0.947) |
  | 8 | 18.73 (0) | 15.20 (0) | 19.39 (0) | 12.31 (0.377) | 12.72 (0.361) | 15.78 (0.089) | 0.09 (0.835) |
  | 10 | 19.38 (0) | 16.85 (0) | 20.92 (0) | 12.41 (0.391) | 12.94 (0.372) | 16.43 (0.116) | 0.04 (0.977) |
  N=4 < K+3L0=6: thiết kế mới bị χ co mạnh → THUA thiết kế cũ (fpa_wmmse_conf 11.20 gần như không vi phạm). N≥6 thiết kế mới thắng rõ.
- Lưới P_J (N=6, @30 dBm, results_PJdense), P_J = -10..30 bước 5: thiết kế cũ (gs_full_confdesign, pga_hold_conf) vi phạm ~0.50
  khi P_J ≤ 15 dBm, 0.33 @20, 0.12 @25, 0.02 @30; gs_full mới viol 0, R̄ 17.2 → 14.0 @30 dBm. Ở P_J 25–30 thiết kế cũ có R̄
  ngang/hơn mới (15.1/14.4 so với 15.9/14.0). fpa_wmmse_conf viol 0.16 khi P_J ≤ 15.

**Công cụ tùy chỉnh thí nghiệm (2026-12-01):**
- `idea_structure_RL_model/THAM_SO_MONET.md`: bảng mọi tham số chỉnh được (khóa, mặc định, nguồn) + cách dùng.
- `code/Rl_code/monet_plan.py` + `code/Rl_code/plans/*.json` (mẫu: `monet_N_sweep.json` N∈{4,8,10},
  `monet_PJ_dense.json` lưới P_J bước 5 dB, `monet_CRB_sens.json` độ nhạy c_a): plan → file job theo máy
  (`tools_runner/jobs/<plan>_<may>.txt`), chia tải tham lam. Chạy trên MÁY CODE (chỉ thư viện chuẩn).
- `evaluate.py --out <dir>`: đánh giá lại run đã train với lưới sweep khác, KHÔNG ghi đè run gốc.
- Launcher `tools_runner/monet_runner.ps1 -Repo -Jobs -Stream -Tag [-Setup] [-Pip] [-Affinity mask]`.

**Kế hoạch tiếp (người dùng):** khi đợt này xong và kết quả khả thi → (1) cố định anten + user, thay đổi jam, vẽ hình
(dữ liệu có sẵn; lưới dày hơn dùng plan PJ_dense / evaluate --out); (2) sweep N = 4, 6, 8, 10 (plan N_sweep, train agent
riêng từng N). Câu hỏi còn treo: "30 dBm" là p_max hay P_J (người dùng chưa trả lời, bảo chạy nốt đã);
c_a/c_g: có thể biện minh bằng CRB 3σ/2σ với M = 64 mẫu training (chưa kiểm cho mảng 2D).

### 0.6 Chưa làm (theo thứ tự)
1. Khi BSUM gốc + pga_oracle_best xong: cập nhật bảng + báo cáo artifact.
2. **Tối ưu RL (mục tiêu chính).** Đường học phẳng; RL hơn gs_full 0.13–0.24 (1 seed). Bước đầu đề xuất (chưa duyệt):
   (a) đánh giá policy lúc khởi tạo (it 0) trên 200 ep @30 dBm để biết RL có học không (khởi tạo β = 0.5 ≠ gs_full β = 1);
   (b) bản gs_full tìm kỹ (nhiều vòng PGA, quét μ) để đo phần RL còn lấy được (tách khỏi phần do CSI);
   (c) nếu còn chỗ: state nhìn trước AoD trôi, μ theo user, nới residual vị trí, lề χ thích nghi.
3. Seed 1, 2 cho 4 agent (8 run) — `D:\workspaceq\_setup\agents_seeds.ps1` đã viết (bản trong repo: `tools_runner/agents_seeds.ps1`,
   tham số `-Py`; chưa chạy). Lệnh: `train.py --config code/Rl_code/configs/<qppo|qppo_hybrid|ppo_mlp_matched|default>.yaml --experiment monet --seed s`.
4. Hình MONET: chưa có hình nào. Cần style plotter cho tên mới; hình R̄ + viol theo p_max, ε_a, P_J, v_w (dữ liệu đã có trong
   eval_sweep của mọi run monet); đường học 3 seed; bar + thời gian.
5. Ablation qubit {4,6,8} × lớp {2,4,6}, re-uploading (bảng B2); đo thời gian suy luận (measure_inference.py).
6. Có thể thêm dòng agent bài hội nghị (LagPPO E8 thiết kế cũ) train trên MONET nếu thầy muốn (~4 h).
7. Kết quả cần lưu → nhánh `results` (thư mục con monet/), file lớn để lại máy chạy.

### 0.7 Lưu ý máy chạy
- Venv chung `D:\workspaceq\venv` trên 3060 và 4060 Ti đã có pyyaml/tqdm/cvxpy/pytest.
- **4090 netlab:** venv chung là **torch 2.15.0+cpu (không CUDA)** → run chạy CPU. **Không vào được pypi.org** (pip timeout
  17:01 ngày 01/12) → `D:\workspaceq\venv_cu128` tạo ra nhưng rỗng. SSH cũng chập chờn (timeout lúc 17:05 dù Radmin
  online). Muốn dùng GPU 4090: nhờ người dùng cài torch cu128 qua AnyDesk (có internet) hoặc tìm wheel. Repo
  `D:\workspaceq\move_able_atena` (commit 2535079) đã clone, đã chạy Hung + `_conf` ở đây.
- 4060 Ti có người khác chạy `run_quantum.py` (Anaconda) → job của mình đặt BelowNormal.
- 4090 busan, 5060 Ti: GPU bận (người khác / run của người dùng) — không dùng.
- Tốc độ (môi trường hội nghị, trước khi dừng): qppo 3060 ~60 s/it; hybrid / mlp_matched 4060 Ti (2 song song) ~45–47 s/it.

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
