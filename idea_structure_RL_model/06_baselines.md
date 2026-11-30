# 06 — Baseline

## Nguyên tắc chung (CLAUDE.md mục 4)

- Mọi baseline dùng **cùng môi trường** `code/Rl_code/envs/`, cùng seed, cùng realization kênh khi đánh giá (`eval_seed_base`), cùng $N_s$, $T_b$, cùng kịch bản. Log có cùng định dạng CSV.
- "**All followed by the exact covert rescaling**" [Của tôi, Sec. 6.2]: mọi baseline không học đều có bước $\chi$ ở cuối. Hung-PPO và Hung-TD3 là ngoại lệ có chủ đích, để giữ đúng MDP của Hung.
- Baseline không học không có pha train. "Train time" được ghi là 0, chỉ đo `eval_time_s` và `inference_time_ms`.
- Mọi baseline có di chuyển anten đều bắt đầu từ lưới FPA và giữ vị trí qua các episode, giống agent (`keep_positions`).
- Mọi baseline được chạy lại ở mọi điểm quét $(N, L, \mu_a, p_{\max})$ trong `07_experiment_plan.md`. Baseline có học thì train lại khi cấu hình đổi.

### Chạy cả MA và FPA *(tác giả chốt 2026-11-06)*

Giống [Gốc-Hung, Fig. 2–4], mỗi thuật toán có hai bản: **MA** (nét liền) và **FPA** (nét đứt). Bản FPA dùng cờ môi trường `antenna_mode: fpa`: anten cố định ở lưới FPA, các chiều action vị trí bị bỏ.

| Thuật toán | Bản MA | Bản FPA |
|---|---|---|
| Đề xuất | MA-LagPPO ($2N+2$ chiều) | FPA-LagPPO (chỉ học $a_\mu,a_m$) |
| Hung-PPO | MA-HungPPO | FPA-HungPPO (chỉ học $\mathbf W$) |
| Hung-TD3 | MA-HungTD3 | FPA-HungTD3 |
| BSUM-PDA | BSUM-PDA | FPA-PDA [Gốc-Mao] |
| WMMSE cố định | — | FPA-WMMSE (B1) |
| PGA / PGA-oracle | có | — (PGA là thuật toán tối ưu vị trí, không có bản FPA) |

Ghi chú: với bảng này, mục "FPA-DRL bị bỏ" trong bảng nguyên tắc bên dưới **không còn áp dụng**, vì tác giả muốn có cặp MA/FPA cho mọi thuật toán.

### Nguyên tắc chọn baseline *(tác giả chốt 2026-11-06)*

**Mỗi họ thuật toán chỉ giữ bản mạnh nhất.** Bản trung gian đã bị một cải tiến cùng họ vượt trội thì bỏ, vì so với bản mạnh nhất là đủ công bằng. Bản tham chiếu có vai trò khác (cận trên, thuật toán gốc của bài gốc) vẫn giữ.

| Họ | Ứng viên | Giữ | Bỏ — lý do |
|---|---|---|---|
| DRL on-policy actor-critic [Gốc-Hung] | A2C, PPO | **Hung-PPO** | A2C: PPO là cải tiến của A2C (clip, nhiều epoch trên một batch) |
| DRL off-policy deterministic PG [Gốc-Hung] | DDPG, TD3 | **Hung-TD3** | DDPG: TD3 là cải tiến của DDPG (twin critic, delayed update, target smoothing) |
| FPA [Gốc-Hung FPA-*; Của tôi (i)] | FPA-PPO/A2C/DDPG/TD3, FPA-WMMSE | **FPA-WMMSE** (tối ưu $a_\mu$ trên seed validation) | Các bản FPA-DRL: với vị trí cố định thì agent chỉ còn học $a_\mu,a_m$, gần như trùng với FPA-WMMSE đã tối ưu $a_\mu$. Vì vậy một đường FPA là đủ để thể hiện lợi ích của MA |
| Heuristic di chuyển [Của tôi (ii)–(iv)] | Random walk, PGA, PGA-hold | **PGA hoặc PGA-hold** (bản nào tốt hơn) | Random walk: heuristic ngây thơ, bị PGA vượt trội. PGA và PGA-hold: chưa biết trước bản nào mạnh hơn (overhead và bám kênh đánh đổi nhau), nên **chạy cả hai ở cấu hình mặc định rồi giữ bản tốt hơn** cho mọi sweep và hình |
| Tối ưu một lần (one-shot) [Gốc-Mao] | BSUM-PDA, MA-ZF, FPA-PDA, FPA-ZF, ES-PDA | **BSUM-PDA** | MA-ZF, FPA-ZF bị bản PDA tương ứng vượt trội [Gốc-Mao, Fig. 2]. FPA-PDA và ES-PDA chỉ dùng trong sanity check S-Mao |
| Cận tham chiếu | PGA-oracle | **PGA-oracle** | Giữ, vì vai trò khác (CSI hoàn hảo, cận trên) |

**Vị trí code** *(tác giả chốt)*: code RL đề xuất đặt trong `code/Rl_code/`, bao gồm cả `envs/` và `common/` dùng chung. Mỗi baseline là **một thư mục riêng** trong `code/base_line_code/`:

```
code/base_line_code/
├── README.md  ├── configs/<tên>.yaml  ├── run_all_baselines.py
├── fpa_wmmse/      ├── pga/ (2 chế độ: every_slot | hold)   ├── pga_oracle/
├── bsum_pda/       ├── hung_ppo/                            └── hung_td3/
```

## Bảng tổng quan (sau khi rút gọn)

| # | Tên trong code | Có học? | Vị trí anten | Beamformer | Nguồn |
|---|---|---|---|---|---|
| B1 | `fpa_wmmse` | Không | Cố định (lưới FPA) | WMMSE + $\chi$ | [Của tôi, 6.2 (i)] |
| B2 | `pga` **hoặc** `pga_hold` | Không | PGA trên rate ước lượng (mỗi slot / chỉ đầu block) | MMSE (26) + $\chi$ | [Của tôi, 6.2 (iii)–(iv)] |
| B3 | `pga_oracle` | Không | PGA với **CSI hoàn hảo** | MMSE + $\chi$ | [Của tôi, 6.2 (v)] |
| B4 | `bsum_pda` | Không | SCA tuần tự từng anten, đi dần tới $\mathbf T^\star$ | PDA (WMMSE) + $\chi$ | [Gốc-Mao, Alg. 1–2] |
| B5 | `hung_ppo` | **PPO** | Action của agent | **Action của agent** (full $\mathbf W$) | [Gốc-Hung, Sec. III] |
| B6 | `hung_td3` | **TD3** | Action của agent | **Action của agent** (full $\mathbf W$) | [Gốc-Hung, Sec. IV] (thuật toán so sánh của Hung) |

## Chi tiết

### B1 — FPA-WMMSE

- Vị trí cố định, không di chuyển nên $\eta_{\rm mov}=1$.
- `[CHƯA RÕ]` Bố trí FPA không được nêu ở bài nào. Đề xuất: lưới chữ nhật, bước $\lambda/2$, $r=\lfloor\sqrt N\rfloor$ hàng × $\lceil N/r\rceil$ cột, lấy $N$ vị trí đầu, đặt ở tâm vùng $\mathcal M$. Với $N=4/6/8$ là lưới $2\times2$ / $2\times3$ / $2\times4$. Đây cũng là $\mathbf T^0$ của episode đầu cho mọi thuật toán.
- $a_\mu$, $a_m$ cố định. `[Đề xuất]` chọn $a_\mu$ tốt nhất trên lưới $\{-1,-0.5,0,0.5,1\}$ bằng seed validation (khác seed test), $m_{dB}=0$. Việc chọn này để so sánh công bằng với agent, vì agent được tự chỉnh $a_\mu$.

### B2 — PGA / PGA-hold (giữ bản tốt hơn)

Chế độ `every_slot` (PGA). Mỗi slot, xuất phát từ $\mathbf T^{t-1}$:

1. $f(\mathbf T)=\sum_k\log_2(1+\hat\gamma_k(\mathbf T,\mathbf W(\mathbf T)))$. Trong đó $\mathbf W$ là MMSE (26) **sau** rescale $\chi$ với $p_{th}$, và $\hat\gamma$ tính trên **kênh ước lượng** $\hat{\mathbf h}_k(\mathbf T)$.
   - `[CHƯA RÕ]` Có đưa $\chi$ vào hàm mục tiêu không? Đề xuất: **có** (khả vi qua autograd), để PGA "biết" về covert.
2. Lặp $G$ bước gradient ascent (`torch.autograd`), gradient chuẩn hóa theo từng anten, bước $\eta$:
   - `[CHƯA RÕ]` Đề xuất $G=10$, $\eta=0.05\lambda$.
   - Sau mỗi bước: chiếu từng anten về quả cầu $\|\mathbf t_n-\mathbf t_n^{t-1}\|\le\Delta_{\max}$ và vào $\mathcal M$.
3. Repair $d_{\min}$ như môi trường. Có overhead $\eta_{\rm mov}$.

Chế độ `hold` (PGA-hold): giống trên nhưng chỉ di chuyển trong $H$ slot đầu mỗi block, sau đó giữ vị trí ($\eta_{\rm mov}=1$). `[CHƯA RÕ]` Đề xuất $H=5$.

**Quy tắc chọn:** chạy cả hai chế độ ở cấu hình mặc định ($N=6$, $L=4$, $\mu_a=0$, $p_{\max}=30$ dBm, 200 episode). Chế độ có $\bar R$ cao hơn được giữ cho mọi sweep và mọi hình. Kết quả so sánh được ghi vào `results/baseline_selection.csv`.

### B3 — PGA-oracle

- Cùng chế độ đã chọn ở B2, nhưng $f$, MMSE và $\chi$ dùng **kênh thật** $\mathbf g_k$, $\mathbf g_0$ (và $\boldsymbol\rho$ thật), với $\varepsilon_g=0$. Đây là cận tham chiếu [Của tôi, 6.2 (v)].
- `[CHƯA RÕ]` B3 có bị ràng buộc $\Delta_{\max}$ không? Đề xuất: **có**, để chỉ cô lập ảnh hưởng của CSI.
- **Cách trình bày trong bài** *(tác giả chốt 2026-11-07)*: GIỮ B3, gọi là **"perfect-CSI benchmark"**, KHÔNG gọi là "upper bound".
  - B3 không khả thi dưới mô hình CSI không hoàn hảo (cần biết kênh thật, kể cả kênh warden), nên không phải đối thủ cạnh tranh. Nó chỉ dùng để định lượng thiệt hại do CSI sai.
  - Ở công suất cao, khoảng cách giữa agent và B3 (15.87 so với 24.87 bit/s/Hz @30 dBm, E8) chủ yếu đến từ rescaling robust $\chi<1$ (0.75) và beamformer tính trên kênh ước lượng, không đến từ thuật toán chọn vị trí.
  - Ở công suất thấp, agent **thắng** B3 (0.94 so với 0.82 @0 dBm; 4.23 so với 4.15 @10 dBm), vì B3 là PGA tham lam từng slot, bỏ qua overhead di chuyển $\eta_{\text{mov}}$. Đây là bằng chứng cho vai trò RL ("khi nào và đi bao xa"), và cũng là lý do không gọi B3 là cận trên.
  - Đoạn văn gợi ý cho bài nằm ở `GHI_CHU_Y_TUONG_RL_PGA.txt`, mục 9.
  - Để so cùng chế độ với B2, chạy B3 bằng `--set pga.mode=<chế độ thắng>`. Run 040136 chạy `every_slot` (mặc định).

### B4 — BSUM-PDA [Gốc-Mao]

Cài lại đúng Algorithm 1–2 của Mao:

- **Ngoài (Alg. 2):** lặp đến khi rate tăng $\le10^{-3}$ hoặc $M_{\max}$ vòng:
  - $\varphi_k$ theo [Gốc-Mao, Eq. (10)], $\beta_k$ theo [Gốc-Mao, Eq. (11)].
  - Cập nhật $\mathbf W$ bằng Alg. 1.
  - Với $n=1..N$: cập nhật $\mathbf t_n$ bằng bài toán lồi (29), dùng các cận SCA (20)–(28).
- **PDA (Alg. 1):**
  - $\widetilde{\mathbf W}_1=\Pi_{\mathcal C_1}$ (scale về $p_{\max}$) theo [Eq. (15)].
  - $\widetilde{\mathbf W}_2=\Pi_{\mathcal C_3}$, dùng $(\mathbf I+\varsigma\mathbf h_0\mathbf h_0^H)^{-1}\mathbf w_k$ với $\varsigma$ tìm bằng bisection [Eq. (16)].
  - $\mathbf w_k=(\mathbf A_k+2\varrho\mathbf I)^{-1}(\mathbf b_k+\varrho[\widetilde{\mathbf W}_1]_{:,k}+\varrho[\widetilde{\mathbf W}_2]_{:,k})$ [Eq. (18)].
  - $\varrho\leftarrow\kappa\varrho$; dừng khi giảm $\le10^{-3}$ hoặc $S_{\max}$ vòng.
  - **Sửa 2026-11-07 (tác giả duyệt).** `diag_bsum.py` cho thấy bản cũ ($S_{\max}=50$, dừng chỉ theo objective) trả $\mathbf W$ **không khả thi**: leakage ước lượng tới 814 $p_{th}$ @30 dBm, rate thua WMMSE 4–9 lần. Bản sửa chỉ dừng khi objective hội tụ **và** $\max(\|\mathbf W-\mathbf W_1\|,\|\mathbf W-\mathbf W_2\|)\le10^{-4}\|\mathbf W\|$ ($S_{\max}=500$), sau đó chiếu $\mathbf W=\Pi_{C3}(\Pi_{C1}(\mathbf W))$. $M_{\max}$ 10 → 30. $\varrho_0$, $\kappa$ giữ nguyên như Mao. Các run BSUM trước 2026-11-07 14:00 **bị loại**.
  - SCA vị trí: mỗi bước chỉ khoảng $2\times10^{-4}\lambda$ vì cận độ cong MM của Mao lỏng. Đây là đặc tính của thuật toán, không phải lỗi. Hệ quả là anten gần như đứng yên trong khung nhiều slot.
- **Tham số:** $\varrho_0=0.05$, $\kappa=1.1$ [Gốc-Mao, Sec. IV]. Khởi tạo: ZF giảm công suất đến khi thỏa covert [Gốc-Mao, Sec. III-B]. Vị trí khởi tạo là vị trí hiện tại (khi `track`). Giải (29) bằng `cvxpy` thay cho CVX (vì $\mathbf t_n$ chỉ có 2 biến nên rẻ).
- **Dùng trong bài của tôi** [Của tôi, Sec. 6.2]: chạy trên **kênh ước lượng** ($\hat{\mathbf h}_k$, $\hat{\mathbf h}_0$, $\hat{\boldsymbol\rho}$, ràng buộc covert **không robust** (6) của Mao), đánh giá trên kênh thật, sau đó áp $\chi$ robust.
  - **Đi dần (`track`)** *(tác giả chốt, vì có giới hạn tốc độ)*:
    - Đầu mỗi block: giải BSUM-PDA trên kênh ước lượng để lấy $\mathbf T^\star$.
    - Mỗi slot: mỗi anten đi về $\mathbf t_n^\star$ tối đa $\Delta_{\max}$, sau đó chiếu và repair, có tính overhead $\eta_{\rm mov}$.
    - `[Đề xuất]` Mỗi slot tính lại $\mathbf W$ bằng PDA (Alg. 1) tại vị trí hiện tại, sau đó áp $\chi$.
    - Đường chéo vùng ($4\sqrt2\lambda$) mất khoảng 23 slot, nằm trong một block $T_b=30$.
  - `[CHƯA RÕ]` $S_{\max}$, $M_{\max}$. Đề xuất 50 và 30.
- **Tái tạo Mao (sanity check S-Mao):**
  - Cấu hình $K=2,N=4,L_k=4,A=3\lambda$, CSI hoàn hảo, khởi tạo vị trí ngẫu nhiên như Mao.
  - So BSUM-PDA với **FPA-PDA** (và **ES-PDA** lưới $0.015\lambda$ nếu đủ thời gian) theo xu hướng [Gốc-Mao, Fig. 2a].
  - `[CHƯA RÕ]` Tham số kênh Mao lấy từ Zhu et al. không có trong bài, nên chỉ so sánh **xu hướng**.

### B5 — Hung-PPO (cài lại mô hình Hung, chạy lại trên môi trường covert)

Mục đích: so sánh thiết kế MDP của Hung (full action + reward bằng 0 khi vi phạm) với thiết kế của tôi (WMMSE + $\chi$ + Lagrangian). Phần Intro của bài tôi đã nêu rằng thiết kế của Hung cho tín hiệu học thưa [Của tôi, Sec. 1].

**MDP của Hung (dùng chung cho B5 và B6):**

| Thành phần | Gốc-Hung | Cài lại trên môi trường của tôi |
|---|---|---|
| State | $\{\mathbf g_s,\mathbf h_m,\hat{\mathbf h}_{\rm eva}\}$ [Eq. (16)] | $\{\hat{\mathbf h}_k(\mathbf T^{t-1})\}_{k=1..K}$, $\hat{\mathbf h}_0(\mathbf T^{t-1})$ (Re/Im) + $\mathbf T^{t-1}$ + $p_{\max}$ (+ $\mu_a$ ở bản robust). Bỏ $\mathbf g_s$ vì không có radar |
| Action | $\{\mathbf W,\mathbf x\}$ [Eq. (17)] | $\tilde{\mathbf W}\in[-1,1]^{2NK}$ → $\mathbf W$ phức, chiếu vào (C1) (bộ khả thi). Thêm vị trí $2N$ |
| Vị trí | $\mathbf x$ tuyệt đối [Eq. (17)] | **Vị trí tuyệt đối** như bài gốc. Môi trường chung cắt bước về $\Delta_{\max}$ rồi repair |
| Reward | $\Delta R_m$ nếu thỏa (15b)–(15f), ngược lại 0 [Eq. (18)] | $R^t_{\rm sum}$ (kênh thật) nếu thỏa (C1)–(C3), ngược lại **0** |
| Kiểm tra (C3) | — | (C3) **robust** tính bằng ước lượng, tức điều AP kiểm được (bộ khả thi) |
| Rescaling $\chi$ | Không có | **Không** áp dụng, đúng như bài gốc |

Quy mô action: $2N+2NK$ = 40 / 60 / 80 chiều với $N$ = 4 / 6 / 8.

**Thuật toán B5:** PPO **không** Lagrangian, 1 critic, đúng như [Gốc-Hung, Eq. (19)–(23)]. Hung không nêu hyper-param, nên dùng **bộ khả thi** = bộ của agent đề xuất (`ppo` + `network`). ⚠️ *Anh/chị có thể train lại với bộ khác qua `ppo_override`.*

### B6 — Hung-TD3 (đại diện họ DDPG/TD3 của Hung, cài lại)

- Cùng MDP với B5 (bảng trên). Thuật toán TD3 (twin critic, delayed policy update, target policy smoothing).
- Hung **không nêu** hyper-param TD3, nên dùng **bộ khả thi** theo mặc định của bài TD3 gốc (Fujimoto et al., 2018) `[Đề xuất]`. Chi tiết ở khối `hung_td3` trong `05_hyperparameters.yaml`. ⚠️ *Anh/chị có thể train lại với bộ khác qua `td3_override`.*
- Cùng **tổng số bước môi trường** với agent đề xuất (5.76M bước, 128 môi trường song song), theo CLAUDE.md mục 4 "cùng số episode/step".

## Ablation [Của tôi, Sec. 5.2, 6.2]

| Tên | Thay đổi so với agent đề xuất |
|---|---|
| `abl_no_rescale` | Bỏ $\chi$ |
| `abl_no_margin` | $a_m\equiv-1$ |
| `abl_mmse` | MMSE (26) thay WMMSE |
| `abl_full_action` | Actor xuất $\tilde{\mathbf W}$ ($2N+2NK$ chiều), vẫn có $\chi$ và Lagrangian |
| **`gs_full` (B7, không RL)** *(thêm 2026-11-07)* | Bỏ hẳn RL: dùng đúng vòng trong của agent v4 với luật cố định $\beta_n=1$ (đi trọn tới đích PGA mỗi slot), residual 0, $\mu_w=\mu_{\rm ref}$, margin 0 dB; WMMSE + $\chi$. Không học, chỉ seed 0. Phần **agent − gs_full** là đóng góp của RL; phần **gs_full − PGA** là đóng góp của WMMSE so với MMSE. Code: `base_line_code/gs_full/`. Tên trong hình: "PGA-WMMSE (w/o RL)". Diag (32 ep): 7.69 TB 0/10/20/30 dBm, so với agent E8 đạt 7.89 |

Ablation "bật sai số góc warden" của bản thảo được **gộp vào sweep $\mu_a$** (agent robust, hình F8–F9), nên không chạy riêng.

**Bản robust cho sweep $\mu_a$:** B5 và B6 cũng có một bản train với $\mu_a\sim\mathcal U[0,0.35]$ (có $\mu_a$ trong state), giống agent đề xuất. Baseline không học dùng $\hat{\boldsymbol\rho}$ có sai số giống như AP.
