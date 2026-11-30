# 00 — Tóm tắt dự án

## Quy ước ghi nguồn

| Ký hiệu | Nguồn |
|---|---|
| `[Của tôi, …]` | Do Quang Thinh et al., *MA-Assisted Multiuser Covert Communications with Imperfect CSI: A DRL Approach* (bài đang viết) |
| `[Gốc-Mao, …]` | H. Mao et al., *Sum Rate Maximization for MA Enhanced Multiuser Covert Communications*, IEEE WCL 14(3), 2025 — nguồn mô hình hệ thống covert + thuật toán BSUM-PDA |
| `[Gốc-Hung, …]` | H. L. Hung et al., *Beamforming Design for Physical Security in MA-Aided ISAC Systems: A RL Approach*, IEEE TVT 74(11), 2025 — nguồn mô hình PPO, **được cài lại làm baseline** |
| `[CHƯA RÕ]` | Không bài nào nêu — có giá trị đề xuất, **cần xác nhận** |
| `[Đề xuất]` | Lựa chọn cài đặt của tôi (Claude), không có trong bài |

## Bài toán (một đoạn)

AP đặt tại gốc tọa độ có $N$ anten di động (MA) trong vùng vuông $\mathcal M=[0,A]^2$, phục vụ $K$ user đơn anten, trong khi một warden thụ động (đơn anten, ở xa hơn user) dùng bộ dò năng lượng dưới bất định công suất nhiễu để phát hiện việc truyền [Của tôi, Sec. 2–3]. CSI của user không hoàn hảo (sai số thống kê theo miền path), CSI của warden bị chặn theo chuẩn $\|\Delta\mathbf g_0\|\le\varepsilon_g$ [Của tôi, Eq. (6)–(8)]. Mục tiêu: tối đa **sum covert rate hiệu dụng** trung bình theo thời gian (có trừ overhead di chuyển anten) với ràng buộc công suất (C1), vị trí/di chuyển (C2) và **covert robust** (C3) đảm bảo DEP $\ge 1-\epsilon_c$ ở mọi slot [Của tôi, Eq. (20)–(23)].

## Model RL dùng

**Lagrangian PPO** trên CMDP [Của tôi, Sec. 5]:

- Agent chỉ học $2N+2$ biến: dịch chuyển anten $\mathbf a_{\rm pos}\in[-1,1]^{2N}$, trọng số leakage $a_\mu$, safety margin $a_m$.
- Beamformer do **WMMSE kỳ vọng-MSE có phạt leakage** (8 vòng lặp) sinh ra, sau đó **rescale chính xác** $\mathbf W=\chi\mathbf W_0$ để (C3) luôn đúng [Của tôi, Eq. (17), (25)–(27)].
- Actor Gaussian + tanh, 2 critic $V_r$, $V_c$; advantage kết hợp $(\hat A^r-\Lambda\hat A^c)/(1+\Lambda)$; cập nhật dual $\Lambda$ [Của tôi, Eq. (31)–(33)].
- 128 môi trường song song trên GPU [Của tôi, Sec. 5.3].

## Baseline (chi tiết ở `06_baselines.md`)

Nguyên tắc *(tác giả chốt)*: **mỗi họ thuật toán chỉ giữ bản mạnh nhất**. Vì vậy bỏ A2C (đã có PPO), DDPG (đã có TD3), random walk, các bản FPA-DRL, MA-ZF và FPA-ZF.

| # | Tên | Nguồn |
|---|---|---|
| B1 | FPA-WMMSE (đại diện duy nhất của FPA) | [Của tôi, Sec. 6.2 (i)] |
| B2 | PGA **hoặc** PGA-hold: chạy cả hai ở cấu hình mặc định, giữ bản tốt hơn | [Của tôi, Sec. 6.2 (iii)–(iv)] |
| B3 | PGA-oracle (CSI hoàn hảo, cận tham chiếu) | [Của tôi, Sec. 6.2 (v)] |
| B4 | BSUM-PDA (đi dần với $\Delta_{\max}$) | [Gốc-Mao, Alg. 2], dùng như [Của tôi, Sec. 6.2] |
| B5 | **Hung-PPO** (full action $\{\mathbf W,\mathbf T\}$, reward = 0 khi vi phạm) — cài lại, train lại | [Gốc-Hung, Sec. III] |
| B6 | **Hung-TD3** (cùng MDP với B5) — đại diện họ DDPG/TD3 | [Gốc-Hung, Sec. IV] |

Ablation (4 cái): bỏ rescaling, bỏ safety margin, MMSE thay WMMSE, full-action [Của tôi, Sec. 5.2, 6.2]. Ablation "sai số góc warden" của bản thảo được gộp vào sweep $\mu_a$.

## Metric

- Chính: **sum rate hiệu dụng trung bình** $\bar R=\frac1{N_s}\sum_t R^t_{\rm sum}$ (bit/s/Hz) → `best_metric`.
- Phụ: sum rate cuối block, DEP thật $\xi^*(P_w^{\rm true})$ (trung bình + min), tỉ lệ vi phạm $\Pr(P_w^{\rm true}>p_{th})$, $\bar\chi$, $\Lambda$, đường hội tụ (mean ± std ≥ 3 seed), thời gian train / suy luận [Của tôi, Sec. 6.2].

## Kịch bản

*Tác giả chốt 2026-11-06:* **$K=4$ cố định**. Quét theo ý tưởng hình của bài gốc:

- $p_{\max}$ 0–30 dBm (Hung Fig. 3a / Mao Fig. 2a).
- Số anten $N\in\{4,6,8\}$ (Hung Fig. 4a).
- ~~Số path $L_k=L_0\in\{3,5,\dots,15\}$~~: BỎ (2026-11-07), giữ $L=4$.
- Sai số virtual AoD $\mu_a$ 0–0.35 (Mao Fig. 2c), dùng một agent robust.

Mọi baseline được chạy lại ở mọi điểm. Tổng cộng 111 run train. Chi tiết ở `07_experiment_plan.md`.

## Danh sách file

`01_problem_mapping.md` · `02_mdp_design.md` · `03_model_architecture.md` · `04_algorithm.md` · `05_hyperparameters.yaml` · `06_baselines.md` · `07_experiment_plan.md` · `DEVIATIONS.md`
