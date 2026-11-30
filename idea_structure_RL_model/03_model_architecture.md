# 03 — Kiến trúc model

> Cả hai bài gốc và bài của tôi đều **không nêu** số lớp, số neuron, activation. Toàn bộ kiến trúc mạng dưới đây là `[CHƯA RÕ]` + `[Đề xuất]`, cần xác nhận. Phần cấu trúc (Gaussian + tanh, 2 critic, log-prob trước tanh) lấy từ [Của tôi, Sec. 5.3].

## 1. Luồng tổng thể (một slot, batch $B$ môi trường)

```mermaid
flowchart LR
    S["Observation s_t<br/>(B × 164)"] --> NORM["Running<br/>mean/std"]
    NORM --> ACT["Actor MLP<br/>164→256→256→14"]
    NORM --> VR["Critic V_r<br/>164→256→256→1"]
    NORM --> VC["Critic V_c<br/>164→256→256→1"]
    ACT --> MU["mean μ(s)"]
    LS["log σ<br/>(tham số, không phụ thuộc state)"] --> G
    MU --> G["Gaussian u ~ N(μ, σ²)"]
    G -->|"log π(u|s)<br/>tính TRƯỚC tanh"| BUF[(Rollout buffer)]
    G --> TANH["a = tanh(u)"]

    subgraph ENV["Môi trường — bất biến, không lan truyền gradient"]
      direction TB
      TANH --> MAP["Ánh xạ (29)<br/>d_n, μ_w, p_th^eff"]
      MAP --> REP["Chiếu ∏_M + Repair<br/>(I_rep vòng)"]
      REP --> CH["Kênh ước lượng<br/>ĥ_k, Σ_e,k, Γ_0"]
      CH --> WM["WMMSE 8 vòng<br/>(24)–(26)"]
      WM --> CHI["Rescale χ (17)<br/>W = χ W_0"]
      CHI --> TRUE["Đánh giá trên kênh thật<br/>R_sum, P_w^true"]
    end
    TRUE --> RC["r_t, c_t (30)"]
    RC --> BUF
```

## 2. Mạng

| Khối | Cấu trúc `[Đề xuất]` | Ghi chú |
|---|---|---|
| Actor | MLP `dim_s → 256 → 256 → 2N+2`, activation `tanh`, lớp cuối tuyến tính | Mặc định `164 → 256 → 256 → 14` |
| $\log\sigma$ | Vector tham số độc lập với state, $2N+2$ chiều, khởi tạo $-0.5$ | Kiểu "state-independent log-std" của PPO chuẩn |
| Critic $V_r$ | MLP `dim_s → 256 → 256 → 1`, `tanh` | Mạng riêng, không chia sẻ trọng số với actor |
| Critic $V_c$ | MLP `dim_s → 256 → 256 → 1`, `tanh` | Critic cho cost [Của tôi, Sec. 5.3] |
| Khởi tạo | Orthogonal: gain $\sqrt2$ cho lớp ẩn, $0.01$ cho lớp ra của actor, $1.0$ cho lớp ra của critic | Theo thực hành PPO phổ biến |
| Chuẩn hóa | Running mean/std cho observation (clip ±10); **không** dùng LayerNorm/BatchNorm | — |

Kích thước vào thay đổi theo $N$ và $L$ (sweep $N\in\{4,6,8\}$, $L\in\{3,\dots,15\}$), nên mỗi cấu hình cần **một agent riêng**. Công thức ($K=4$): $\dim\mathbf s=2N+4(K+1)L+2(K+1)N+2K+4$. Mặc định là 164 (xem `02_mdp_design.md` mục 5). Bảng đầy đủ ở `07_experiment_plan.md` mục 2.

Ở cấu hình $L=15$, $\dim\mathbf s=384$, nên MLP 256 vẫn đủ. `[Đề xuất]` giữ cùng kiến trúc cho mọi cấu hình, để so sánh công bằng.

## 3. Phân phối hành động và log-prob

- $\mathbf u\sim\mathcal N(\mu_\theta(\mathbf s),\mathrm{diag}(\sigma^2))$, $\mathbf a=\tanh(\mathbf u)$.
- **Log-prob tính trên $\mathbf u$ thô** (không có hiệu chỉnh Jacobian của tanh) [Của tôi, Sec. 5.3]. Vì vậy buffer phải lưu $\mathbf u$, không phải $\mathbf a$.
- Lúc đánh giá (deterministic): $\mathbf a=\tanh(\mu_\theta(\mathbf s))$.

## 4. Khối WMMSE + rescaling (không học, nằm trong môi trường)

- **Vào:** $\hat{\mathbf H}\in\mathbb C^{B\times N\times K}$, $\{\boldsymbol\Sigma_{e,k}\}$, $\boldsymbol\Gamma_0$, $\mu_w$, $p_{\max}$, $p^{\rm eff}_{th}$, $\hat{\mathbf h}_0$, $\hat{\mathbf F}_0$, $\varepsilon_g$.
- **Ra:** $\mathbf W\in\mathbb C^{B\times N\times K}$, $\chi\in\mathbb R^B$.
- Batch trên GPU: `torch.linalg.eigh` cho ma trận $N\times N$ Hermitian. Bisection $\lambda$ dùng eigendecomposition có sẵn, nên mỗi bước bisection chỉ tốn $O(N^2K)$.
- Chuẩn spectral $\|\hat{\mathbf F}_0\mathbf W\|_2$: `torch.linalg.matrix_norm(·, ord=2)` (là $\sigma_{\max}$ của ma trận $L_0\times K$).

## 5. Biến thể kiến trúc cho ablation và baseline

| Biến thể | Thay đổi |
|---|---|
| Full-action (ablation) [Của tôi, Sec. 5.2] | Actor ra $2N+2NK$ chiều. Bỏ WMMSE: $\tilde{\mathbf W}\in\mathbb R^{2NK}$ được ghép thành $\mathbf W$ phức, chiếu vào (C1), rồi vẫn rescale $\chi$ |
| Hung-PPO (B5) | Như full-action nhưng **không rescale $\chi$**, reward $=0$ khi vi phạm, không có critic cost, xem `06_baselines.md` |
| Hung-TD3 (B6) | Cùng MDP với B5. Actor deterministic `dim_s → 256 → 256 → 2N+2NK` (ReLU, tanh ở đầu ra), twin critic `dim_s+dim_a → 256 → 256 → 1` |
| MMSE thay WMMSE | Khối WMMSE thay bằng (26) với số vòng lặp $=0$ |
| Bỏ rescaling | Bỏ bước $\chi$, (C3) chỉ còn được xử lý qua phạt $\mu_w\boldsymbol\Gamma_0$ và cost |
| Bỏ safety margin | Cố định $a_m=-1$ ($m_{dB}=0$), actor ra $2N+1$ chiều |


## Cập nhật F4 (v8, 2026-11-07): nhánh margin riêng (DEVIATIONS P17)

Chiều action cuối (margin $a_m$) không còn lấy từ MLP chung. Actor gồm:

- MLP chung [256, 256], tanh: state 195 chiều → $3N+1$ chiều ($\beta_n$, residual, $a_\mu$).
- Nhánh margin: $u_m=b_m+w_m\,\mu_n+f_m(p_n,\mu_n)$, với $f_m$ là MLP [32], tanh, đầu ra khởi tạo gain 0.01. Đầu vào $(p_n,\mu_n)$ lấy **thô** từ state (không qua chuẩn hóa running mean/std).
- $a_m=\tanh(u_m)$, $m_{\rm dB}=\tfrac12 m_{\max}(1+a_m)$ (Eq. (29)).

```mermaid
flowchart LR
  S["state s (195)"] --> M["MLP 256-256 tanh"] --> A1["beta, residual, a_mu (3N+1)"]
  S -- "(p_n, mu_n) thô" --> H["b_m + w_m mu_n + MLP 32"] --> A2["u_m -> a_m (margin)"]
```
