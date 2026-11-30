# 01 — Ánh xạ bài gốc ↔ bài toán của tôi

Hai bài gốc đóng vai trò khác nhau:

- **Mao** cung cấp **mô hình hệ thống covert** (kênh field-response 2D, warden energy detector, bất định nhiễu log-uniform, ràng buộc $p_{th}$) và thuật toán tối ưu một lần **BSUM-PDA** → baseline B6.
- **Hung** cung cấp **khung DRL** (PPO, MDP với action = $\{\mathbf W,\mathbf x\}$, reward = 0 khi vi phạm) → baseline B5 (Hung-PPO) và B6 (Hung-TD3) được cài lại trên môi trường của tôi.

## 1. Mô hình hệ thống: Mao ↔ của tôi

| Thành phần | Gốc-Mao | Của tôi | Giữ / đổi — lý do |
|---|---|---|---|
| Mảng anten | $N$ MA 2D trong vùng $A\times A$ [Gốc-Mao, Sec. II-A] | Giống, $\mathcal M=[0,A]^2$ [Của tôi, Sec. 2.1] | Giữ |
| Kênh | Field-response $\mathbf h_k(\mathbf T)=\mathbf F_k^H(\mathbf T)\mathbf g_k$ [Gốc-Mao, Eq. (1)] | Giống [Của tôi, Eq. (1)–(2)] | Giữ |
| Phân bố path gain | Tham chiếu Zhu et al. [Gốc-Mao, Sec. IV] | User: Rician $\kappa_k$, LoS + NLoS, $\beta_k=\beta_0 d_k^{-\alpha_{pl}}$; warden: Rayleigh [Của tôi, Eq. (3)–(5)] | Đổi — bài gốc không nêu cụ thể |
| Vị trí warden | Không nêu | $d_0$ rút **độc lập** với user, $d_0\ge300$ m (đủ xa) — *tác giả chốt, sửa bản thảo* | Bỏ $d_0=\varsigma_d\bar d_u$ |
| Thời gian | Quasi-static, một lần (one-shot) | Nhiều slot, block fading $T_b$, góc/khoảng cách cố định mỗi episode [Của tôi, Sec. 2.1, 5.2] | Đổi — cần cho DRL |
| CSI warden | **Hoàn hảo** [Gốc-Mao, Sec. II-A] | Ước lượng, $\|\Delta\mathbf g_0\|\le\delta_0\|\hat{\mathbf g}_0\|$ [Của tôi, Eq. (8)] | Đổi — đóng góp chính |
| CSI user | Hoàn hảo (chỉ có sai số AoD ảo $\mu$ trong Fig. 2c) | Thống kê $\Delta g_{k,\ell}\sim\mathcal{CN}(0,\nu^2\Omega_{k,\ell})$ + sai số góc tùy chọn $\mu_a$ [Của tôi, Eq. (6)–(7)] | Đổi |
| Detector warden | Energy detector, $\sigma_w^2$ log-uniform trên $[\hat\sigma_w^2/\tau,\tau\hat\sigma_w^2]$ [Gốc-Mao, Eq. (3)–(4)] | Giống [Của tôi, Eq. (11)] | Giữ |
| DEP tối thiểu | $\xi^*$ [Gốc-Mao, Eq. (5)] | Giống, có thêm điều kiện hợp lệ $P_w\le\hat\sigma_w^2(\tau^2-1)/\tau$ [Của tôi, Lemma 1, Eq. (12)] | Giữ + bổ sung |
| Ràng buộc covert | $\sum_k|\mathbf h_0^H\mathbf w_k|^2\le p_{th}$ [Gốc-Mao, Eq. (6)] | **Robust**: $\|\mathbf W^H\hat{\mathbf h}_0\|+\varepsilon_g\|\mathbf F_0\mathbf W\|_2\le\sqrt{p_{th}}$ [Của tôi, Eq. (16)] | Đổi — đảm bảo với mọi sai số trong quả cầu (Prop. 1) |
| $p_{th}$ | $\hat\sigma_w^2(\tau^{2\varepsilon}-1)/\tau$ [Gốc-Mao] | Giống [Của tôi, Eq. (13)] | Giữ |
| Ràng buộc vị trí | $\mathbf t_n\in\mathcal M$, $\|\mathbf t_n-\mathbf t_{n'}\|\ge d_{\min}$ [Gốc-Mao, Eq. (7c)] | Giống + $\|\mathbf d_n^t\|\le\Delta_{\max}$ [Của tôi, Eq. (21)] | Thêm giới hạn di chuyển |
| Overhead di chuyển | Không có | $\eta_{\rm mov}^t=1-\varsigma_m\max_n\|\mathbf d_n^t\|/\Delta_{\max}$ [Của tôi, Eq. (10)] | Thêm |
| Mục tiêu | $\max\sum_k\log_2(1+\gamma_k)$ [Gốc-Mao, Eq. (7a)] | $\max\mathbb E_\pi[\frac1{N_s}\sum_t R^t_{\rm sum}]$ [Của tôi, Eq. (23)] | Đổi — dài hạn |
| Lời giải | BSUM: WMMSE + PDA (W) + SCA (T) [Gốc-Mao, Alg. 1–2] | WMMSE kỳ vọng-MSE + phạt $\mu_w\Gamma_0$ + rescaling $\chi$; PPO học $\mathbf T,a_\mu,a_m$ [Của tôi, Sec. 5] | Đổi — PDA được thay bằng phạt + rescaling |
| Tham số mặc định | $K=2,N=4,L_k=4,A=3\lambda,\lambda=0.1$ m, $d_{\min}=\lambda/2$, $\sigma^2=\hat\sigma_w^2=-90$ dBm, $\tau=1.5,\varepsilon=0.05$ [Gốc-Mao, Sec. IV] | $K=4,N=6,L_k=L_0=4,A=4\lambda$, còn lại giống [Của tôi, Table 1] | Đổi kích thước bài toán |

## 2. Khung DRL: Hung ↔ của tôi

| Thành phần | Gốc-Hung | Của tôi | Giữ / đổi — lý do |
|---|---|---|---|
| Hệ thống | ISAC: BS $N$ Tx-MA **1D** (đoạn $A_{Tx}$), $M$ CU, 1 target radar, 1 eavesdropper [Gốc-Hung, Sec. II-A] | Covert, MA **2D**, $K$ user, 1 warden, không có radar | Đổi bài toán |
| Thước đo bảo mật | Worst-case secrecy rate [Gốc-Hung, Eq. (10)] | Sum covert rate + DEP | Đổi |
| CSI không hoàn hảo | $\|\Delta\mathbf h_{\rm eva}\|\le\mu\|\mathbf h_{\rm eva}\|$ (theo kênh thật) [Gốc-Hung, Eq. (7)] | $\|\Delta\mathbf g_0\|\le\delta_0\|\hat{\mathbf g}_0\|$ (theo ước lượng, AP tính được) [Của tôi, Eq. (8)] | Đổi — bound tính được tại AP |
| Thuật toán | PPO + GAE + clip [Gốc-Hung, Eq. (19)–(23)] | **Lagrangian** PPO, 2 critic [Của tôi, Eq. (31)–(33)] | Mở rộng sang CMDP |
| State | $\{\mathbf g_s^t,\mathbf h_m^t,\hat{\mathbf h}_{\rm eva}^t\}$ [Gốc-Hung, Eq. (16)] | Tham số kênh + vị trí + CQI + tuổi block + $p_{\max}$ + $\mu_a$, 164 chiều (bản thảo: 203, xem DEVIATIONS P6) [Của tôi, Eq. (28)] | Đổi — $\mathbf h_k(\mathbf T)$ phụ thuộc action |
| Action | $\{\mathbf W_t,\mathbf x_t\}$, toàn bộ beamformer [Gốc-Hung, Eq. (17)] | $\{\mathbf a_{\rm pos},a_\mu,a_m\}$, $2N+2$ chiều [Của tôi, Eq. (29)] | Đổi — WMMSE lo $\mathbf W$; full-action thành ablation |
| Reward | $\Delta R_m$ nếu thỏa (15b)–(15f), ngược lại 0 [Gốc-Hung, Eq. (18)] | $r_t=R^t_{\rm sum}-\rho_{\rm rep}\bar\rho^t_{\rm rep}$; cost riêng $c_t$ [Của tôi, Eq. (30)] | Đổi — tránh tín hiệu thưa |
| Ràng buộc | Nhúng vào reward | Cost + dual $\Lambda$; (C3) đảm bảo cứng bằng $\chi$ | Đổi |
| Hyper-param PPO | **Không nêu** (chỉ có $\gamma$, $\omega$, $\epsilon$ dạng ký hiệu) | $\gamma=0.99,\omega=0.95,\epsilon_p=0.15$, lr $10^{-4}$→10% [Của tôi, Table 1] | Dùng của tôi |
| Baseline của bài | A2C, TD3, DDPG, và bản FPA [Gốc-Hung, Sec. IV] | Giữ PPO và TD3, bỏ A2C và DDPG (mỗi họ giữ bản mạnh nhất); FPA chỉ giữ FPA-WMMSE | Tác giả chốt |
| Hình | Hội tụ; secrecy vs $P_0$, $\gamma_{\min}$, $N$, $L_p$ [Gốc-Hung, Fig. 2–4] | Hội tụ; rate vs $p_{\max}$, $N$, $L$ (giống Hung Fig. 3a, 4a, 4b) + rate vs $\mu_a$ (giống Mao Fig. 2c) — tác giả chốt | Theo ý tưởng hình của bài gốc |

## 3. Bài của tôi tự thêm (không có ở bài gốc nào)

1. Ràng buộc leakage robust (C3) và Proposition 1 [Của tôi, Eq. (14)–(16)].
2. Rescaling chính xác bằng một vô hướng $\chi$ (Corollary 1) [Của tôi, Eq. (17)].
3. Điều kiện số anten $N\ge K+L_0$ để triệt tiêu warden một cách robust [Của tôi, Eq. (18)] và cận SNR (19).
4. WMMSE kỳ vọng-MSE với $\mathbf A_k=\hat{\mathbf h}_k\hat{\mathbf h}_k^H+\boldsymbol\Sigma_{e,k}$ và phạt $\mu_w\boldsymbol\Gamma_0$ [Của tôi, Eq. (24)–(27)].
5. Mô hình di chuyển anten: overhead $\eta_{\rm mov}$, $\Delta_{\max}\ll A$, sửa vị trí (repair) [Của tôi, Eq. (10), (29)].
6. Safety margin $a_m$ → $p^{\rm eff}_{th}=p_{th}10^{-m_{dB}/10}$ [Của tôi, Eq. (29)].
