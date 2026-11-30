# 07 — Kế hoạch thí nghiệm

Toàn bộ code chạy trên **máy chạy**, máy này chỉ viết code (CLAUDE.md mục 6.1).

## 1. Cấu hình mặc định

Xem `05_hyperparameters.yaml`: **$K=4$ cố định**, $N=6$, $L_k=L_0=4$, $A=4\lambda$, $\delta_0=0.1$, $\nu=0.1$, $d_0\sim\mathcal U[300,450]$ m, $\mu_a=0$. Ở cấu hình này $N=6<K+L_0=8$, nên hệ thống nằm trong chế độ **covert-limited** [Của tôi, Sec. 6.1].

## 2. Kịch bản quét — *tác giả chốt 2026-11-06*

Các sweep đi theo ý tưởng hình của bài gốc: [Gốc-Hung, Fig. 4a–b] (số anten, số path), [Gốc-Mao, Fig. 2c] (sai số góc), và [Gốc-Hung, Fig. 3a] / [Gốc-Mao, Fig. 2a] (công suất). Số user được **cố định $K=4$**. **Mọi baseline được chạy lại** ở mọi điểm quét, Hung-PPO thì train lại khi cấu hình đổi.

| ID | Biến quét | Điểm quét | Agent dùng | Train lại? | Đánh giá tại | Giống hình |
|---|---|---|---|---|---|---|
| S-P | $p_{\max}$ | 0, 5, …, 30 dBm | mặc định | Không ($p_{\max}$ nằm trong state) | $N{=}6$, $L{=}4$ | Hung Fig. 3a, Mao Fig. 2a |
| S-N | Số anten $N$ | **4, 6, 8** | mỗi $N$ một agent | **Có** ($\dim\mathbf s$ và $\dim\mathbf a$ đổi) | $p_{\max}{=}30$ dBm | Hung Fig. 4a |
| ~~S-L~~ **BỎ (tác giả chốt 2026-11-07: quá lâu, bản thảo không có sweep L; giữ $L=4$)** | Số path $L_k=L_0=L$ (cả user và warden) | ~~3, 5, 7, 9, 11, 13, 15~~ | mỗi $L$ một agent | **Có** ($\dim\mathbf s$ đổi) | $N{=}6$, $p_{\max}{=}30$ dBm | Hung Fig. 4b |
| S-μ | Sai số virtual AoD $\mu_a$ (user + warden) | **0, 0.05, …, 0.35** | **1 agent "robust"** train với $\mu_a\sim\mathcal U[0,0.35]$, có $\mu_a$ trong state | 1 lần | $N{=}6$, $L{=}4$, $p_{\max}{=}30$ dBm | Mao Fig. 2c |

Ý nghĩa vật lý cần thể hiện trong hình:

- **S-N:**
  - $N=4$: không gian null của $\mathbf F_0$ rỗng ($N-L_0=0$), công suất bị chặn mọi lúc.
  - $N=6$: còn 2 chiều null, chưa đủ cho $K=4$ user.
  - $N=8$: đạt đúng điều kiện $N=K+L_0$, warden bị triệt tiêu robust [Của tôi, Eq. (18)]. Kỳ vọng rate nhảy lên rõ ở $N=8$.
- **S-L:** nhiều path hơn cho user nhiều diversity hơn (Hung). Nhưng warden cũng có $L_0=L$ path: khi $L\ge N$ thì $\mathbf F_0$ có hạng đầy, không thể null warden. Đây là khác biệt so với bối cảnh secrecy của Hung, đáng bàn trong bài.
- **S-μ:** sai số AoD làm Prop. 1 mất hiệu lực, nên phải nhìn đồng thời rate, tỉ lệ vi phạm và safety margin $m_{dB}$ mà agent học được.

Kích thước ($K=4$; $\dim\mathbf s=2N+4(K+1)L+2(K+1)N+2K+4$):

| Cấu hình | $N{=}4$ | $N{=}6$ | $N{=}8$ | | $L{=}3$ | 5 | 7 | 9 | 11 | 13 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $\dim\mathbf s$ | 140 | 164 | 188 | | 144 | 184 | 224 | 264 | 304 | 344 | 384 |
| $\dim\mathbf a$ đề xuất ($2N+2$) | 10 | 14 | 18 | | 14 | 14 | 14 | 14 | 14 | 14 | 14 |
| $\dim\mathbf a$ Hung-PPO ($2N+2NK$) | 40 | 60 | 80 | | 60 | 60 | 60 | 60 | 60 | 60 | 60 |

Kịch bản kiểm tra (không phải sweep):

| ID | Nội dung | Mục đích |
|---|---|---|
| S-Mao | Cấu hình Mao, CSI hoàn hảo ($K=2,N=4,A=3\lambda$), chỉ B6 và các biến thể Mao | Sanity check 6.3 |
| S-stress | `warden_err_mode` ∈ {ball, sphere, worst}, $\mu_a=0$ | Kiểm Prop. 1: tỉ lệ vi phạm phải bằng 0 |

## 3. Seed và số lần chạy

- Train: 3 seed $\{0,1,2\}$ ("ít nhất ba seed" [Của tôi, Sec. 6.2]).
- Đánh giá: 200 episode cho mỗi điểm `[CHƯA RÕ]`, dùng cùng `eval_seed_base`, nên mọi thuật toán gặp **cùng** realization kênh (và cùng sai số AoD).
- Mỗi điểm đánh giá là **một chuỗi episode nối tiếp**: episode đầu bắt đầu từ lưới FPA, các episode sau giữ vị trí cuối của episode trước (`keep_positions`).

Cấu hình cần **train** (mỗi thuật toán học):

| Cấu hình | Số |
|---|---|
| Mặc định ($N{=}6$, $L{=}4$, $\mu_a{=}0$): dùng cho S-P và là điểm $N{=}6$ của S-N | 1 |
| $N\in\{4,8\}$ | 2 |
| ~~$L\in\{3,5,7,9,11,13,15\}$~~ (BỎ 2026-11-07) | ~~7~~ 0 |
| Agent robust $\mu_a\sim\mathcal U[0,0.35]$ | 1 |
| **Cộng** | **11 cấu hình** |

| Thuật toán | Số run train |
|---|---|
| Đề xuất (Lagrangian PPO), MA + FPA | 11 × 3 × 2 = 66 |
| B5 Hung-PPO (train lại), MA + FPA | 11 × 3 × 2 = 66 |
| B6 Hung-TD3 (train lại), MA + FPA | 11 × 3 × 2 = 66 |
| Ablation (4 cái, chỉ MA, chỉ cấu hình mặc định) | 4 × 3 = 12 |
| **Tổng** | **210 run** (giảm $L$ còn {3, 7, 11, 15} → 156 run) |

*Tác giả chốt: chạy cả MA và FPA cho mọi thuật toán (giống Hung).*

Baseline không học (B1 FPA-WMMSE, B2 PGA/PGA-hold, B3 PGA-oracle, B4 BSUM-PDA) chỉ chạy đánh giá. Riêng B2 chạy cả hai chế độ **một lần** ở cấu hình mặc định để chọn bản tốt hơn (`06_baselines.md`).

Sweep $L$ chiếm 63/111 run. Nếu máy chạy không đủ thời gian, có thể giảm xuống $L\in\{3,7,11,15\}$ (còn 84 run). Quyết định sau khi có `train_time_s` từ smoke test và run đầu tiên.

## 4. Metric ghi lại [Của tôi, Sec. 6.2]

| Metric | Cột CSV | Ở đâu |
|---|---|---|
| Sum rate hiệu dụng trung bình $\bar R$ | `R_bar` | eval, summary, comparison |
| Sum rate cuối block | `R_end_block` | eval, summary |
| Reward train (mean, std qua seed) | `reward` | train_log |
| DEP thật trung bình / min | `dep_mean`, `dep_min` | eval, summary |
| Tỉ lệ vi phạm $\Pr(P_w^{\rm true}>p_{th})$ | `viol_rate` | eval, summary |
| $\bar\chi$ | `chi_mean` | train, eval |
| $\Lambda$ | `lambda_dual` | train |
| $\bar\eta_{\rm mov}$, $\bar\rho_{\rm rep}$ | `eta_mov_mean`, `rep_frac` | train, eval |
| $\mu_w$, $m_{dB}$ trung bình | `mu_w_log10`, `margin_dB` | train, eval |
| Thời gian | `episode_time_s`, `elapsed_s`, `train_time_s`, `eval_time_s`, `inference_time_ms` | CLAUDE.md 5.3 |

Mỗi dòng `summary.csv` / `comparison.csv` có các cột `N`, `L`, `mu_a`, `p_max_dBm` để lọc theo điểm quét.

## 5. Danh sách hình (`results/figures/`, PNG 300 dpi + PDF)

Bắt buộc theo CLAUDE.md 5.5:

| # | Hình | Nguồn kiểu hình |
|---|---|---|
| F1 | Learning curve từng run (reward theo iteration, có đường làm mượt) | CLAUDE.md |
| F2 | Hội tụ: Đề xuất vs Hung-PPO vs Hung-TD3 (+ ablation), mean ± std qua 3 seed (vùng tô), cấu hình mặc định. Trục x là **số bước môi trường**, vì PPO và TD3 có nhịp cập nhật khác nhau | [Gốc-Hung, Fig. 2] |
| F3 | Bar chart $\bar R$ ở cấu hình mặc định, $p_{\max}=30$ dBm, mọi thuật toán, error bar | CLAUDE.md |
| F4 | Thời gian train và `inference_time_ms` của mọi thuật toán (B6 BSUM-PDA: thời gian giải mỗi block) | CLAUDE.md; luận điểm "amortize" [Của tôi, Sec. 1] |

Theo kịch bản quét. Mỗi hình có **7 đường**: Đề xuất + B1–B6 (FPA-WMMSE, PGA hoặc PGA-hold, PGA-oracle, BSUM-PDA, Hung-PPO, Hung-TD3). Kiểu vẽ theo Hung: nét liền cho MA, nét đứt cho FPA, nét chấm cho oracle:

| # | Hình | Trục x | Giống |
|---|---|---|---|
| F5 | $\bar R$ vs $p_{\max}$ | 0–30 dBm | Hung Fig. 3a, Mao Fig. 2a |
| F6 | $\bar R$ vs số anten $N$ (đánh dấu $N=K+L_0=8$) | 4, 6, 8 | **Hung Fig. 4a** |
| F7 | $\bar R$ vs số path $L$ | 3–15 | **Hung Fig. 4b** |
| F8 | $\bar R$ vs sai số virtual AoD $\mu_a$ | 0–0.35 | **Mao Fig. 2c** |
| F9 | Tỉ lệ vi phạm và $m_{dB}$ học được vs $\mu_a$ (agent robust, Hung-PPO, Hung-TD3, ablation `no_margin`) | 0–0.35 | bổ sung cho F8 |
| F10 | DEP thật (mean, min) vs $p_{\max}$; đường $1-\epsilon_c$ | 0–30 dBm | Đề xuất, Hung-PPO, Hung-TD3, `no_rescale` |
| F11 | Bar chart ablation: $\bar R$ và `viol_rate` | — | 4 ablation + đề xuất |
| F12 | Tái tạo Mao: sum rate vs $p_{\max}$ (cấu hình Mao, CSI hoàn hảo) | −5–30 dBm | BSUM-PDA, FPA-PDA (+ ES-PDA nếu đủ thời gian) |

Quy ước vẽ: mỗi thuật toán có **một màu và một marker cố định** (khai báo trong `plotter.py`); nhãn trục có đơn vị (bit/s/Hz, dBm, rad).

## 6. Quy trình

1. Anh/chị chạy unit test (`04_algorithm.md` F) trên máy chạy và gửi log về.
2. Smoke test agent, sau đó smoke test baseline (lệnh do tôi cung cấp).
3. Train cấu hình mặc định (3 seed) cho Đề xuất, Hung-PPO, Hung-TD3; chạy PGA vs PGA-hold để chọn B2; gửi `results/` về để kiểm tra hội tụ và đo thời gian.
4. Chốt số điểm $L$ theo thời gian đo được. Train S-N, S-L, agent robust; chạy B1–B6 ở mọi điểm; chạy ablation.
5. Chạy `plotter.py --compare` và `results/comparison.csv`, sau đó tôi viết phần Results.
