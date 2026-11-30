# 04 — Thuật toán: huấn luyện và đánh giá

## A. WMMSE kỳ vọng-MSE có phạt leakage [Của tôi, Sec. 5.1]

```text
Hàm WMMSE(Ĥ, {Σ_e,k}, Γ0, μ_w, p_max, n_iter=8):
  # Ĥ = [ĥ_1..ĥ_K] ∈ C^{N×K};  σ² = 1 sau chuẩn hóa
  A_k ← ĥ_k ĥ_kᴴ + Σ_e,k                       # = E[h_k h_kᴴ | ĝ_k]         Sec. 5.1
  Σ_e ← Σ_k Σ_e,k ;  ξ_r ← K σ² / p_max
  M   ← Ĥ Ĥᴴ + Σ_e + μ_w Γ0 + ξ_r I_N            # Eq. (26)
  W   ← M⁻¹ Ĥ ;  W ← W · sqrt(p_max) / ‖W‖_F    # khởi tạo MMSE, scale lên p_max
  lặp n_iter lần:
     u_k ← ĥ_kᴴ w_k / ( Σ_i w_iᴴ A_k w_i + σ² )   # Eq. (24)
     e_k ← 1 − u_k* ĥ_kᴴ w_k ;  q_k ← 1 / e_k     # Eq. (24)
     B   ← Σ_j q_j |u_j|² A_j + μ_w Γ0           # ma trận Hermitian N×N
     (U, D) ← eigh(B)                             # B = U diag(D) Uᴴ
     c_k ← q_k u_k ĥ_k
     P(λ) = Σ_k ‖ diag(1/(D+λ)) Uᴴ c_k ‖²          # công suất theo λ
     nếu P(0) ≤ p_max: λ ← 0                       # Eq. (25)
     ngược lại: tìm λ>0 bằng bisection để P(λ) = p_max
     w_k ← U diag(1/(D+λ)) Uᴴ c_k
  trả về W0 = W
```

- `[CHƯA RÕ]` Bisection λ: số bước và cận trên. Đề xuất: 40 bước trên $[0,\lambda_{\rm hi}]$, với $\lambda_{\rm hi}=\sqrt{\sum_k\|\mathbf c_k\|^2/p_{\max}}$ (đảm bảo $P(\lambda_{\rm hi})\le p_{\max}$).
- Ổn định số `[Đề xuất]`: $e_k\leftarrow\max(e_k,10^{-8})$, dùng `float64` cho `eigh` (rẻ vì $N\le9$).

## B. Rescaling covert [Của tôi, Corollary 1]

```text
Hàm RESCALE(W0, ĥ0, F̂0, ε_g, p):          # p = p_th^eff ≤ p_th
  s ← ‖W0ᴴ ĥ0‖ + ε_g ‖F̂0 W0‖₂
  χ ← min(1, sqrt(p) / s)                  # Eq. (17)
  trả về χ W0, χ
```

## C. Một bước môi trường

Xem `02_mdp_design.md` mục 4 (bước 1–9).

## D. Huấn luyện Lagrangian PPO [Của tôi, Sec. 5.3; Gốc-Hung, Sec. III-B]

```text
Vào: config, seed
Khởi tạo: actor π_θ, log σ, critic V_r(φ_r), V_c(φ_c), Adam(lr0), Λ ← 0
         B = 128 môi trường vector hóa, obs-normalizer
cho iter = 1 .. N_iter:
   lr ← lr0 · (1 − 0.9 · (iter−1)/(N_iter−1))     # anneal tuyến tính về 10%   Table 1
   # ---- Thu rollout: mỗi môi trường chạy trọn 1 episode (N_s = 150 bước) ----
   reset B môi trường (rút góc, d_k, d_0 độc lập, p_max ~ U[−5,30] dBm;
                       agent robust: μ_a ~ U[0,0.35] + sai số virtual AoD)
       # T⁰: iter đầu = lưới FPA; các iter sau = vị trí cuối của episode trước (keep_positions)
   cho t = 1 .. N_s:
       u_t ~ N(μ_θ(s_t), σ²) ;  logp_t ← log π(u_t|s_t)   # TRƯỚC tanh
       a_t ← tanh(u_t)
       (s_{t+1}, r_t, c_t, info) ← env.step(a_t)
       lưu (s_t, u_t, logp_t, r_t, c_t, V_r(s_t), V_c(s_t), done_t)
   # ---- GAE cho 2 luồng ----                                Eq. (32)
   Â^r, Ĝ^r ← GAE(r, V_r, γ_disc, ω)
   Â^c, Ĝ^c ← GAE(c, V_c, γ_disc, ω)
   Â ← (Â^r − Λ Â^c) / (1 + Λ) ;  chuẩn hóa Â theo batch
   # ---- Cập nhật PPO ----
   lặp n_epochs:
     cho mỗi minibatch:
       ϱ ← exp(log π_θ(u|s) − logp_old)
       L_clip ← −mean( min(ϱ Â, clip(ϱ, 1−ε_p, 1+ε_p) Â) )   # Eq. (33)
       L_V ← mean((V_r(s) − Ĝ^r)²) + mean((V_c(s) − Ĝ^c)²)
       L ← L_clip + c_v L_V  (− c_ent · entropy, mặc định c_ent = 0)
       clip_grad_norm(0.5) ; Adam step
   # ---- Cập nhật dual ----                                  Eq. (31)
   Ĵ_c ← mean(c)   ;  Λ ← max(0, Λ + α_Λ (Ĵ_c − d_c))
   # ---- Log, đánh giá, lưu ----
   ghi train_log.csv (mỗi episode, nối tiếp)
   nếu iter % eval_every == 0:
       chạy EVAL (mục E, n_eval_ep nhỏ) → eval_log.csv
       nếu best_metric cải thiện và viol_rate ≤ d_c: lưu best_model.pt
   lưu checkpoint (cho --resume)
Kết thúc: EVAL đầy đủ với best_model.pt → summary.csv; cập nhật leaderboard; vẽ hình
```

**Sanity check bắt buộc** [Của tôi, Sec. 6.3]: trước update đầu tiên, $\varrho\equiv1$ (obs, u, logp, value được lưu khớp nhau).

## E. Đánh giá (dùng chung cho agent, baseline, ablation)

```text
Vào: policy (hoặc baseline), danh sách kịch bản, n_eval_ep, eval_seed_base
cho mỗi kịch bản (ví dụ p_max ∈ {0,5,...,30} dBm):
   cho ep = 1 .. n_eval_ep:
      seed_ep ← eval_seed_base + ep           # CÙNG realization kênh cho mọi thuật toán
      reset(seed_ep, p_max cố định)
      cho t = 1..N_s:  a ← policy deterministic ; step ; ghi R_sum^t, P_w^true, χ, ...
      tính R̄_ep = mean_t R_sum^t ; R_end-of-block ; DEP ...
   tổng hợp mean ± std qua episode
Ghi: eval_log.csv / summary.csv, inference_time_ms (thời gian ra quyết định / bước)
```

Metric tính theo [Của tôi, Sec. 6.2]:

- $\bar R=\frac1{N_s}\sum_tR^t_{\rm sum}$; sum rate cuối block = $R_{\rm sum}$ tại $t\in\{T_b,2T_b,\dots\}$.
- DEP thật $\xi^*(P_w^{\rm true})$ theo (12), **loại** các slot có $P_w^{\rm true}>\hat\sigma_w^2(\tau^2-1)/\tau$ khi tính thống kê DEP; báo cáo trung bình và min.
- Tỉ lệ vi phạm $\Pr(P_w^{\rm true}>p_{th})$, $\bar\chi$, $\Lambda$ cuối.

## F. Unit test (sanity check) [Của tôi, Sec. 6.3]

1. $\xi^*(p_{th})=1-\epsilon_c$ (sai số $<10^{-9}$).
2. Sau rescaling: (C3) và (C1) đúng cho cả MMSE và WMMSE, với nhiều $(\mathbf T,p_{\max})$ ngẫu nhiên.
3. Prop. 1: với $\Delta\mathbf g_0$ tìm bằng gradient ascent trên mặt cầu $\|\Delta\mathbf g_0\|=\varepsilon_g$, luôn có $P_w\le\bar P_w\le p_{th}$.
4. PPO: $\varrho=1$ trước update đầu.
5. BSUM-PDA tái tạo xu hướng CSI hoàn hảo của [Gốc-Mao, Fig. 2] trong cấu hình của Mao.
6. `[Đề xuất]` thêm:
   - $\mathbb E\|\mathbf h_k\|^2\approx N\beta_k(1+\nu^2)$.
   - $p_{th}/\sigma^2\approx0.0276$.
   - Kích thước observation khớp công thức (164 ở cấu hình mặc định, xem `07` mục 2).
   - Khi $\mu_a=0$ thì $\hat{\boldsymbol\rho}=\boldsymbol\rho$, nên tỉ lệ vi phạm bằng 0.
   - Repair không bao giờ trả về vị trí vi phạm $d_{\min}$.
