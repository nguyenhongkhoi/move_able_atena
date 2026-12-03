# DEVIATIONS — Các điểm khác bài gốc và lý do

Có ba loại khác biệt:

- **(T)** Khác do **bài toán của tôi** thiết kế như vậy (đã nêu trong bài đang viết).
- **(C)** Khác do **cài đặt** (bài không nêu, hoặc cần chỉnh để chạy được bằng Python/PyTorch).
- **(H)** Khác khi **chuyển mô hình Hung** sang môi trường covert để làm baseline B5 (Hung-PPO) và B6 (Hung-TD3).

## So với Gốc-Mao

| # | Loại | Gốc-Mao | Dự án này | Lý do |
|---|---|---|---|---|
| M1 | T | CSI warden hoàn hảo | Bị chặn theo chuẩn, $\varepsilon_g=\delta_0\|\hat{\mathbf g}_0\|$ | Warden thụ động [Của tôi, Sec. 1, 2.2] |
| M2 | T | Ràng buộc covert (6) không robust | (C3) robust (16) + rescaling $\chi$ | Prop. 1, Cor. 1 |
| M3 | T | Một lần (one-shot), không có thời gian | $N_s$ slot, block fading, $\Delta_{\max}$, $\eta_{\rm mov}$ | Bài toán động |
| M4 | T | PDA xử lý (C3) trong bài toán con W | Phạt $\mu_w\boldsymbol\Gamma_0$ + $\chi$; WMMSE dùng $\mathbf A_k$ kỳ vọng | [Của tôi, Sec. 5.1] |
| M5 | T | $K=2,N=4,A=3\lambda$ | $K=4,N=6,A=4\lambda$ (giữ cấu hình Mao cho sanity check S-Mao) | [Của tôi, Table 1] |
| M6 | C | Mô hình path gain lấy từ Zhu et al. (không nêu chi tiết) | Rician/Rayleigh theo [Của tôi, Eq. (3)–(5)] | Chỉ tái tạo được **xu hướng** của Mao Fig. 2 |
| M7 | C | Bài toán (29) giải bằng CVX (MATLAB) | `cvxpy` (Python) | Môi trường Python |
| M8 | C | $S_{\max}$, $M_{\max}$ không nêu | 50 / 30 `[CHƯA RÕ]` | — |
| M9 | T/C | BSUM-PDA trên kênh thật | Chạy trên kênh **ước lượng**, đánh giá trên kênh thật, cuối cùng áp $\chi$ | [Của tôi, Sec. 6.2] |
| M10 | C | Không có mô hình di chuyển | B6 giải $\mathbf T^\star$ mỗi block, anten **đi dần** với $\Delta_{\max}$/slot, có $\eta_{\rm mov}$; $\mathbf W$ tính lại bằng PDA mỗi slot | Tác giả chốt: có giới hạn tốc độ |

## So với Gốc-Hung (mô hình RL)

| # | Loại | Gốc-Hung | Dự án này | Lý do |
|---|---|---|---|---|
| H1 | T | ISAC: radar + secrecy, MA 1D | Covert, MA 2D, không có radar | Bài toán khác |
| H2 | T | Action $\{\mathbf W,\mathbf x\}$ | Agent đề xuất: $\{\mathbf a_{\rm pos},a_\mu,a_m\}$; full-action thành ablation | WMMSE xác định công suất từng user [Của tôi, Sec. 1] |
| H3 | T | Reward = 0 khi vi phạm | $r_t=R_{\rm sum}-\rho_{\rm rep}\bar\rho_{\rm rep}$ + cost riêng + Lagrangian | Tránh tín hiệu thưa [Của tôi, Sec. 1] |
| H4 | T | PPO thường, 1 critic | Lagrangian PPO, 2 critic | CMDP |
| H5 | T | Bound sai số theo kênh thật $\mu\|\mathbf h_{\rm eva}\|$ | Theo ước lượng $\delta_0\|\hat{\mathbf g}_0\|$ | AP tính được [Của tôi, Sec. 2.2] |
| H6 | C | Hyper-param PPO và kiến trúc mạng không nêu | Bảng trong `05_hyperparameters.yaml` (`[CHƯA RÕ]`) | Bắt buộc phải chọn |
| H7 | C | Loss critic (22) viết không bình phương: $\mathbb E[r+\gamma V'-V]$ | Dùng MSE $\mathbb E[(\hat G-V)^2]$ | Gần như chắc chắn là lỗi đánh máy trong bài; bài của tôi cũng ghi "squared TD error" [Của tôi, Sec. 5.3] |
| H8 | C | Không nói có dùng tanh / log-prob ra sao | Gaussian + tanh, log-prob trước tanh | [Của tôi, Sec. 5.3] |
| H9 | C | Môi trường đơn (Fig. 2: khoảng 3000 episode) | 128 môi trường song song, khoảng 38 400 episode `[CHƯA RÕ]` | [Của tôi, Sec. 5.3] |

## Baseline B5 Hung-PPO / B6 Hung-TD3 (cài lại, cùng MDP)

| # | Loại | Gốc-Hung | B5 / B6 | Lý do |
|---|---|---|---|---|
| B7-1 | H | State $\{\mathbf g_s,\mathbf h_m,\hat{\mathbf h}_{\rm eva}\}$ | $\{\hat{\mathbf h}_k,\hat{\mathbf h}_0\}$ + $\mathbf T^{t-1}$ + $p_{\max}$ | Không có radar. $\mathbf T^{t-1}$ cần cho tính Markov khi có $\Delta_{\max}$. $p_{\max}$ cần vì được rút ngẫu nhiên mỗi episode |
| B7-2 | H | $\mathbf x$ tuyệt đối, không giới hạn bước | Vị trí tuyệt đối (giữ như gốc); môi trường chung cắt về $\Delta_{\max}$ + repair | Cùng ràng buộc vật lý (C2) với mọi thuật toán |
| B7-3 | H | Chuẩn hóa $\mathbf W$ không nêu | Chiếu vào (C1), scale nếu vượt $p_{\max}$ (**bộ khả thi**) | — |
| B7-4 | H | Constraint (15b)–(15f) | (C1)–(C3), trong đó (C3) robust tính từ ước lượng (**bộ khả thi**) | Ràng buộc của bài toán covert |
| B7-8 | H | Hyper-param PPO và mạng không nêu | **Bộ khả thi** = bộ của agent đề xuất. ⚠️ Tác giả có thể train lại với bộ khác (`ppo_override`) | Tác giả chốt 2026-11-06 |
| B7-5 | H | Không rescale | Không rescale (giữ thiết kế gốc) | So sánh công bằng với ý tưởng gốc |
| B7-6 | H | Có ràng buộc rate tối thiểu $R_{\min}$ (15e) | Bỏ | Bài toán của tôi không có $R_{\min}$ |
| B7-7 | H | Baseline PPO, A2C, TD3, DDPG + bản FPA | Giữ **PPO** và **TD3**; bỏ A2C, DDPG, FPA-DRL | Tác giả chốt: mỗi họ giữ bản mạnh nhất (PPO ⊃ A2C, TD3 ⊃ DDPG); FPA đại diện bằng FPA-WMMSE |
| B7-9 | H | Hyper-param TD3 không nêu | **Bộ khả thi** theo bài TD3 gốc (Fujimoto 2018); cùng tổng số bước môi trường với agent. ⚠️ Có thể train lại (`td3_override`) | Không có trong bài |

## Lựa chọn khi cài đặt code (Giai đoạn 3–4)

| # | Loại | Nội dung | Lý do |
|---|---|---|---|
| I1 | C | **Metric chính `R_bar` = sum covert rate**: slot có $P_w^{\rm true}>p_{th}$ được tính rate = 0. Rate thô ghi ở `R_bar_raw` | *Đã chốt (giữ như đề xuất).* Với Hung-PPO (không rescale), rate thô sẽ cộng cả những slot đã lộ — không công bằng. Với agent đề xuất $c_t\equiv0$ nên hai số trùng nhau |
| I2 | C | BSUM-PDA: **cận trên đúng Mao** — $H=\sum_j|\alpha_j|\omega_j\omega_j^T$ theo từng hạng tử (n′, ℓ, ℓ′) của (20)–(27), gradient chính xác; ràng buộc (C3′) giữ dạng ellipse; bài toán lồi (29) giải bằng **cvxpy** (CLARABEL/ECOS) thay CVX (MATLAB), gộp cả batch thành 1 bài toán tách được | *Đã chốt: giải theo CVX dù chậm.* Khác Mao chỉ ở công cụ giải. Để d = 0 luôn khả thi (tránh 1 instance làm cả batch vô nghiệm): nếu $g(t_0)>p_{th}$ thì cận trên leakage không được tăng; nếu đang gần anten khác hơn $d_{\min}$ thì không được lại gần thêm. Bản nhanh `bsum.solver: dykstra` (cận đẳng hướng, không đúng Mao) chỉ để thử |
| I3 | C | PDA (16): $\varsigma$ tính bằng **nghiệm đóng** (Sherman–Morrison) thay bisection | Tương đương, chính xác hơn |
| I4 | C | BSUM-PDA $M_{\max}=10$, $S_{\max}=50$; mỗi slot W tinh chỉnh bằng 10 vòng PDA warm-start | Thời gian chạy; [CHƯA RÕ] trong bài gốc |
| I5 | C | Hung-TD3: 16 gradient step / 128 transition (UTD 0.125), buffer trên RAM | Thời gian chạy; [CHƯA RÕ] |
| I6 | C | Chọn model cho đánh giá cuối: best (thỏa `viol_rate ≤ 0.01`) → nếu không có thì best không ràng buộc → nếu không thì model cuối | Hung-PPO có thể không bao giờ thỏa ràng buộc |
| I7 | C | Baseline không học tất định → 1 seed; error bar = std giữa các episode | Không có nguồn ngẫu nhiên nào khác |

## Thay đổi so với BẢN THẢO bài của tôi (cần sửa trong bài, tác giả chốt 2026-11-06)

| # | Bản thảo | Sửa thành | Chỗ cần sửa trong bài |
|---|---|---|---|
| P1 | $d_0=\varsigma_d\bar d_u$, $\varsigma_d=1.5$ (sweep 1–3) | Vị trí warden **độc lập** với user; $d_0\sim\mathcal U[300,450]$ m, đủ xa hệ thống; sweep $d_0$ 300–750 m | Sec. 2.1 (đoạn sau Eq. (5)), Table 1 ("Geometry and path loss"), Sec. 6.2 (câu sweep $\varsigma_d$). Các ví dụ $d_0/d_k$ ở Sec. 3.3 vẫn dùng được |
| P2 | CQI $\gamma_k^{t-1}$ không nói rõ | **SINR ước lượng** | Sec. 5.2, Eq. (28) (đổi ký hiệu thành $\hat\gamma_k^{t-1}$) |
| P3 | Không nói vị trí đầu episode | Episode đầu: mảng cố định; các episode sau tiếp tục từ vị trí cuối của episode trước | Sec. 5.2 |
| P4 | BSUM-PDA "external reference" | Đi dần với $\Delta_{\max}$, có $\eta_{\rm mov}$ | Sec. 6.2 |
| P5 | Sweep (a) $p_{\max}$, (b) $N$ 5–9, (c) $\mu_a$, (d) $A/\lambda$, + $\delta_0$, $\varsigma_d$ | $K=4$ cố định. Quét $p_{\max}$ 0–30 dBm; $N\in\{4,6,8\}$; $L_k=L_0=4$ cố định (sweep $L$ đã BỎ 2026-11-07); $\mu_a$ 0–0.35. Baseline chạy lại ở mọi điểm | Sec. 6.2 (đoạn "As in [1], the sum rate is evaluated versus…"), Table 1 (cột sweep của $N$, $L$; bỏ sweep $A$, $\delta_0$, $\varsigma_d$) |
| P6 | Sai số góc trên $\theta,\phi$, "để tái tạo [1]" | Sai số trên **virtual AoD** $\hat{\boldsymbol\rho}=\boldsymbol\rho+\mathbf e$, $\mathbf e\sim\mathcal U[-\mu_a,\mu_a]^2$, cho user và warden, đúng như [Gốc-Mao, Sec. IV]. State dùng $\hat{\boldsymbol\rho}$ (2 số/path) thay $\sin/\cos$ của $\hat\theta,\hat\phi$ (4 số/path), thêm $\mu_a$ → **164** chiều thay vì 203 | Sec. 2.2 (đoạn sai số góc), Eq. (28) và câu "203 dimensions", Sec. 5.3 nếu nhắc kích thước |
| P8 | Baseline (i)–(v) + BSUM-PDA; Kết luận: "comparing against off-policy agents such as SAC and TD3 … future research" | Baseline: FPA-WMMSE, PGA **hoặc** PGA-hold, PGA-oracle, BSUM-PDA, **Hung-PPO**, **Hung-TD3**. Bỏ random walk | Sec. 6.2 (đoạn Baselines); Sec. 7 (bỏ TD3 khỏi "future research", có thể giữ SAC) |
| P9 | State Eq. (28) | **Thêm $\nabla_{\mathbf T}\hat R(\mathbf T^{t-1})$** (gradient của sum rate ước lượng với MMSE + $\chi$ theo vị trí anten; hướng đơn vị $2N$ + $\log(1+\|\cdot\|)$ $N$) → 182 chiều mặc định. *Tác giả duyệt 2026-11-07* sau khi run đầu cho LagPPO‑MA (10.16) < FPA‑WMMSE (11.0) < PGA‑hold (15.05) ở 30 dBm | Sec. 5.2 (State Definition), Eq. (28), câu "203/164 dimensions" |
| P10 | Table 1: lr $10^{-4}$; (không nêu) log-std ban đầu, khởi tạo margin | lr $3\times10^{-4}$; log_std_init $-1.0$; bias đầu ra $a_m$ = −1.5 (margin ban đầu ≈ 0.5 dB thay vì 5 dB) | Table 1 (Learning) |
| P11 | Action vị trí Eq. (29): $\mathbf t_n^{t}=\mathbf t_n^{t-1}+\frac{\Delta_{\max}}{\sqrt2}\mathbf a_n$ ($2N$ chiều) | **v3, phương án E1 + E2** (*tác giả duyệt 2026-11-07*): $\boldsymbol\Delta_n=\Delta_{\max}\big(\beta_n\,\hat{\mathbf g}_n+c\,\mathbf a_n\big)$, $\beta_n=\tfrac12(1+b_n)\in[0,1]$, $\hat{\mathbf g}_n$ = hướng đơn vị của $\nabla_{\mathbf t_n}\hat R$ (cùng gradient trong state P9), $c=0.25$; **deadzone**: $\|\boldsymbol\Delta_n\|<0.1\Delta_{\max}\Rightarrow\boldsymbol\Delta_n=\mathbf 0$. Action $3N+2=20$ chiều. Lý do: v2 (it 1→118) $\eta_{\rm mov}$ kẹt 0.86 vì nhiễu thăm dò làm mọi anten nhúc nhích mỗi slot; R̄ ≈ FPA‑WMMSE → lợi ích vị trí bị mất hết. Thời gian tính gradient được cộng vào `inference_time_ms` | Sec. 5.2 (Action Definition), Eq. (29), câu "action có 2N+2 chiều"; Sec. 5.3 nếu mô tả actor |
| P12 | (không nêu) chuẩn hóa critic | **v3, phương án E4**: chuẩn hóa return cho $V_r$ (running mean/std, critic học trên thang chuẩn hóa, GAE dùng thang gốc). Lý do: v2 loss_v ≈ 2000–3300 chiếm gần hết ngân sách `max_grad_norm = 0.5` (clip chung actor + critic) → gradient actor bị nén. Áp cho mọi agent PPO kể cả Hung‑PPO (cùng bộ khả thi B7‑8) | Sec. 5.3 / Table 1 (Learning) |
| P13 | Action vị trí (P11, v3) | **v4, phương án E5 + E6 + E7** (*tác giả duyệt 2026-11-07*): $\boldsymbol\Delta_n=\beta_n(\mathbf t_n^{\rm PGA}-\mathbf t_n^{t-1})+c\,\Delta_{\max}\mathbf a_n$, với $\mathbf t^{\rm PGA}$ = đích leo dốc $G=10$ bước $0.05\lambda$ (gradient chuẩn hóa từng anten, chiếu $\Delta_{\max}$ và $\mathcal M$) — **cùng thủ tục với baseline PGA** trên $\hat R$ (MMSE + $\chi$). Khởi tạo bias $b_n=1.1$ ($\beta\approx0.9$). State thêm $(\mathbf T^{\rm PGA}-\mathbf T)/\Delta_{\max}$ ($2N$) và ${\rm sign}\cdot\log(1+|\hat R(\mathbf T^{\rm PGA})-\hat R(\mathbf T)|)$ (1) → **195** chiều. Giữ deadzone (E2), value norm (P12). `n_iters` 300 → 150 (Hung‑TD3 cùng ngân sách 2.88M bước). Lý do: `diag_scripted.py` cho thấy trần của action v3 (1 bước Δmax theo gradient) chỉ ~6.1 (TB 0/10/20/30 dBm) do vượt đỉnh và va chạm (rep 0.2–0.6), trong khi PGA‑hold 7.08. Diễn giải trong bài: RL ở vòng ngoài điều khiển bộ tối ưu dựa trên mô hình ở vòng trong (đúng triết lý WMMSE + $\chi$ đã dùng cho beamforming): **khi nào / đi bao xa**, $\mu_w$, margin. Cần ablation v2/v3 (bỏ PGA bên trong) | Sec. 5.2 (Action, State), Eq. (28)–(29), Table 1 (n_iters), Sec. 6.2 (ablation) |
| P14 | Cost CMDP $c_t=\max(0,P_w-p_{\rm th})/p_{\rm th}$, một nhân tử $\Lambda$ (Eq. (30)–(31)) | **F1 + F2, chỉ kịch bản `mu_robust`** (*viết 2026-11-07, chờ kết quả*): **F1** $c_t=\mathbb 1\{P_w^{\rm thật}>p_{\rm th}\}$, nên $\mathbb E[c_t]$ = tỉ lệ slot vi phạm, khớp trực tiếp $d_c=0.01$. **F2** $\Lambda_j$ riêng cho từng khoảng $\mu_a\in[0,.05),[.05,.1),[.1,.2),[.2,.35]$, cập nhật (31) trên các episode thuộc khoảng $j$; $A=(A^r-\Lambda_{j(s)}A^c)/(1+\Lambda_{j(s)})$. Margin tối đa 30 dB, ban đầu 15 dB. Kịch bản `default` giữ nguyên (cost relative, 1 $\Lambda$). Lý do: run 035413 dùng 1 $\Lambda$ chung, $\Lambda$ tăng lên 144 vì cost relative lên tới ~200 và vì các episode $\mu_a$ lớn; agent chọn margin 18.7 dB **ngay cả khi $\mu_a=0$**, nên $\bar R$ chỉ 0.96 (bản default đạt 15.87) | Sec. 5.1 (CMDP, Eq. (30)–(31)), Sec. 5.3 (dual update), Table 1 (margin max) |
| P15 | Table 1: lr $10^{-4}$ (P10 đã đổi thành $3\times10^{-4}$) | **E8** (*tác giả chốt 2026-11-07*): lr $1.5\times10^{-4}$, bias $a_m$ = −2.0 (margin ban đầu ≈ 0.18 dB). Lý do: v4 với lr $3\times10^{-4}$ bị trôi sau it 20 (clip_frac 0.43). E8 đạt 15.87 bit/s/Hz @30 dBm, so với PGA-hold 15.05. Hung-PPO giữ lr $3\times10^{-4}$ (run đã có) | Table 1 (Learning) |
| P16 | (P14, F1 + F2) 4 $\Lambda$ theo khoảng $\mu_a$, $\mu_a\sim\mathcal U[0,0.35]$ khi train, margin ban đầu 15 dB | **F3, chỉ kịch bản `mu_robust`** (*tác giả duyệt 2026-11-07*): (i) khi train $\mu_a$ lấy đều từ lưới $\{0,0.05,\dots,0.35\}$ (= lưới đánh giá); (ii) $\Lambda_{j,i}$ riêng cho từng ô ($\mu_a$ × khoảng $p_{\max}$ $[<10, 10\text{–}20, 20\text{–}25, \ge 25]$ dBm) = 32 nhân tử, mỗi ô thỏa $d_c$ riêng; (iii) margin ban đầu ≈ 22.5 dB; (iv) chọn best_model khi viol ≤ 1% ở **mọi** điểm đánh giá lúc train (30 dBm, $\mu_a\in\{0,.1,.2,.35\}$). Không tăng $lpha_\Lambda$: run 132252 có $\Lambda$ tới 30–42 mà viol vẫn 10%, nên tốc độ dual không phải nút thắt. | Run 132252 (F2): margin 14 dB cả khi $\mu_a=0$ (R̄ 4.07 so với 15.75 của gs_full), viol 24–64% @30 dBm: khoảng $[0,0.05)$ gộp $\mu_approx0$ với $\mu_approx0.04$; ràng buộc lấy TB theo $p_{\max}\sim\mathcal U[-5,30]$ nên slot công suất thấp che vi phạm ở 30 dBm | Sec. 5.1 (CMDP, Eq. (30)–(31)), Sec. 5.3, Sec. 6.2 (kịch bản sai số AoD) |
| P17 | Actor: một MLP chung xuất cả $3N+2$ chiều, kể cả margin $a_m$ (Sec. 5.3) | **F4, v8, MỌI kịch bản** (*tác giả chốt 2026-11-07, phương án (a): train lại E8 bằng cùng kiến trúc*): chiều margin lấy từ **nhánh riêng** chỉ nhận $(p_n,\mu_n)$ (giá trị thô, không qua chuẩn hóa obs): $u_m=b_m+w_m\,\mu_n+f_m(p_n,\mu_n)$, $f_m$ = MLP [32] đầu ra khởi tạo ≈ 0, $\mu_n=\mu_a/0.35$. Khởi tạo $b_m=-2.0$ (như E8), $w_m=8.2$ → margin ban đầu ≈ 0.2 / 4.8 / 20 / 28.6 dB tại $\mu_a$ = 0 / 0.05 / 0.1 / 0.15 (margin max 30 dB, lấy từ diag margin cố định: $\mu_a=0.1$ cần ~20 dB). $b_m,w_m,f_m$ đều học được. Hệ quả: margin chỉ phụ thuộc mức sai số CSI và công suất, không phụ thuộc kênh tức thời. Giữ F3 (P16) cho `mu_robust`, bỏ margin ban đầu 22.5 dB của F3 | Run F3 214939 (mạng chung): viol tốt (max 0.37 → 0.023 ở it 60) nhưng margin ≈ 20 dB cả khi $\mu_a=0$ (R̄ 0.86 so với 15.75 của gs_full): áp lực an toàn của các ô $\mu_a$ lớn kéo margin mọi $\mu_a$ lên; tín hiệu reward hạ margin ở $\mu_a=0$ quá yếu | Sec. 5.3 (kiến trúc actor), Fig. kiến trúc, Table 1; nói rõ lịch khởi tạo là **prior** từ diag, RL tinh chỉnh |
| P18 | (v4/E8) Mỗi slot agent chạy đích PGA 10 bước rồi chọn $\beta_n$, residual | **BC, thử nghiệm** (*tác giả đồng ý thử 2026-11-07*; bài này chỉ làm kịch bản default, AoD để bài sau): PGA-WMMSE (gs_full) làm **thầy lúc train**; học trò xuất thẳng dịch chuyển $\boldsymbol\Delta_n=\Delta_{\max}\mathbf a_n$ (`displacement_full`, môi trường chiếu $\|\boldsymbol\Delta_n\|\le\Delta_{\max}$), state **không** có đích PGA (182 chiều, giữ gradient $\hat R$). Nhãn $\mathbf a_n=(\mathbf t_n^{\rm PGA}-\mathbf t_n)/\Delta_{\max}$, $a_\mu=0$, $a_m=-1$. Học bằng MSE trong không gian action, DAgger 4 vòng × 4 rollout (vòng 0 thầy lái, sau đó học trò lái). Bước 2 (nếu bước 1 tốt): Lagrangian PPO tinh chỉnh từ actor + obs_rms của BC (lr $10^{-4}$, log_std $-1.5$). Lúc suy luận **không** chạy PGA (chỉ 1 lần tính gradient + WMMSE + $\chi$) | Ở $\mu_a=0$, E8 ≈ gs_full (TB 8.05 so với 8.06): RL không hơn bản w/o RL về rate. Hướng BC đổi luận điểm thành *rate gần PGA-WMMSE với thời gian ra quyết định nhỏ hơn* (learning to optimize). Bằng chứng trước: RL tự học vị trí (v2: 5.48, v3: 5.96) thất bại → thiếu thầy | Sec. 5.2 (action, state), Sec. 5.3 (huấn luyện 2 pha), Sec. 6 (bảng có gs_full = thầy + thời gian suy luận đo khi máy rảnh) |
| P7 | Ablation "enable warden angle errors" | Gộp vào sweep $\mu_a$ bằng một agent robust ($\mu_a\sim\mathcal U[0,0.35]$ khi train) | Sec. 6.2 (câu Ablations) |

## Chi tiết cài đặt của bài tôi chưa nêu (sẽ ghi vào bài nếu anh/chị đồng ý)

Xem toàn bộ các mục `[CHƯA RÕ]` trong `02_mdp_design.md`, `05_hyperparameters.yaml`, `06_baselines.md`, `07_experiment_plan.md`.

## Bài MONET (Quantum AI-enabled 6G Networks), branch `quantum-ppo`, từ 2026-11-30

| # | Bản hội nghị | Sửa thành | Ghi chú |
|---|---|---|---|
| Q1 | Actor / critic MLP 256×256 | `network.type` ∈ {mlp, vqc, hybrid, mlp_matched} (`networks/factory.py`). VQC (`networks/vqc.py`): n = 8 qubit, L = 4 lớp, data re-uploading $\phi_\ell=\pi\tanh(A_\ell s+c_\ell)$, mỗi qubit $R_Z(\theta^z)R_Y(\theta^y)R_Z(\phi)R_Y(\phi)$, CZ vòng, đo $\langle Z_i\rangle$ và $\langle Z_iZ_{i+1}\rangle$ (15 giá trị). Actor: $\mu=Bz+b$; critic: $V=w\,\overline{\langle Z\rangle}+v$. Mô phỏng statevector theo batch bằng PyTorch (không PennyLane), khớp ma trận đầy đủ (tests/test_vqc.py). Số tham số (obs 195, act 20): VQC actor 12 948 / critic 12 610; MLP 121 128 / 116 225; mlp_matched rộng 49 (actor 13 074) | Config: `qppo.yaml`, `qppo_hybrid.yaml`, `ppo_mlp_matched.yaml` (đều tắt margin_head). Chưa đổi môi trường (χ Prop. 2, Γ0, active warden: việc 2–3 tuần 1) |
| Q2 | Warden thụ động, AoD cố định theo episode, sai số virtual AoD $\mathcal U[-\mu_a,\mu_a]^2$ cho mọi node; chi Corollary 1 (chỉ sai số gain) | `--experiment monet` (khối `monet` trong default.yaml; `envs/robust_aod.py`, `CovertMAEnv._monet_*`, `est_model`, `chi_rescale`): gốc tọa độ ở tâm vùng; AoD warden trôi $\|a^{t+1}-a^t\|=\omega_w=v_wT_s/d_0$ (hướng random walk), ước lượng ở đầu block + sai số trong hình tròn $\varepsilon_a^{\rm est}(\gamma_J)$; $\varepsilon_\rho^t=L_\rho(\varepsilon_a^{\rm est}+\omega_w\tau_t)$ (**nhân $L_\rho$ cả phần trôi**, bản .tex Eq. (9) thiếu); $\varepsilon_g^t=\delta_0(\tau_t)\|\hat g_0\|$, $\Delta g_0$ đều trong quả cầu theo slot; user biết AoD đúng, $\nu^2=\nu_0^2(1+\gamma_J)$; chi theo Cor. 2.3 ($\vartheta$ = min 3 cận), $\Gamma_0$ (22), $\mu$ chuẩn hóa mỗi vòng WMMSE × mu_mult; state +4 ($\varepsilon_\rho$, $\varepsilon_g/\|\hat g_0\|$, $\tau/T_b$, $\log_{10}(1+\gamma_J)$); action $3N+1$ (bỏ margin). Baseline: `chi_mode`/`gamma0_mode = gain_only` (thiết kế hội nghị / chỉ null $\hat F_0$). BSUM-PDA: xem Q3 | [CHƯA RÕ]: $T_s$ = 10 ms, $c_a$ = 0.02, $c_g$ = 0.1, $\xi_g$ = 0, heading_std 0.3; mặc định không jam ($P_J$ = null). Test: cận luôn đúng (test_monet), chi mới 0 vi phạm, chi hội nghị vi phạm khi $\varepsilon_a$ = 0.1 |
| Q3 | Baseline MONET (2026-12-01) | (a) **BSUM-PDA** chạy trên MONET: kênh ước lượng lấy từ `env.est_model` (AoD warden ước lượng theo block, gốc tọa độ ở tâm vùng); SCA của Mao giữ nguyên bằng cách dồn hệ số pha $e^{j2\pi c^\top\rho_{k,l}}$ ($c$ = tâm vùng) vào $\hat g$ (`BSUMPDAPolicy._model`). Ràng buộc covert của Mao vẫn KHÔNG robust ($\hat h_0$), môi trường áp $\chi$ Cor. 2.3 như mọi baseline. (b) **Cận CSI hoàn hảo `pga_oracle_wmmse`**: PGA mỗi slot + WMMSE (`wmmse_iters`, $\mu_w=\mu_{\rm ref}$, $\mu$ chuẩn hóa như env) + $\chi$, tất cả trên kênh THẬT ($\Sigma_k=0$, $\varepsilon_g=\varepsilon_\rho=0$, AoD thật theo slot). Bản `pga_oracle` cũ (MMSE một lần) ở MONET thấp hơn gs_full (16.76 < 17.24) nên KHÔNG dùng làm cận. (c) **Hung**: `hung_ppo`/`hung_td3` (algo tag cũ) chạy với `env.interface_overrides.rescale=true` (cho Hung dùng $\chi$ robust của mình, khác bài gốc); bản đúng bài gốc (không rescale) là `hung_ppo_orig`/`hung_td3_orig` | Test: `test_bsum_monet_model_and_run` (dồn pha khớp kênh, 0 vi phạm), `test_oracle_wmmse_bound` |\r
| Q4 | Q2: warden DI CHUYỂN, AoD trôi $\omega_w=v_wT_s/d_0$, $\varepsilon_\rho^t=L_\rho(\varepsilon_a+\omega_w\tau_t)$; mặc định không jam | **Tác giả chốt 2026-12-01:** warden ĐỨNG YÊN, "active" = chỉ jam pha training. Bỏ hẳn mô hình di chuyển (`v_w`, `slot_s`, `heading_std`; đặt khác 0 thì báo lỗi), bỏ sweep $v_w$. AoD warden cố định trong episode, AP ước lượng lại mỗi lần training với sai số $\le\varepsilon_a^{\rm est}(\gamma_J)$: $\varepsilon_\rho=L_\rho\varepsilon_a^{\rm est}$ (hằng theo slot). **Jam lúc train:** `monet.P_J_train_dBm: [-10, 30]` → mỗi instance rút $P_J\sim\mathcal U[-10,30]$ dBm khi train (agent học với mọi mức jam, state có $\log_{10}(1+\gamma_J)$); đánh giá dùng `monet.P_J_dBm: 20` [CHƯA CHỐT], sweep $P_J\in\{-10,\dots,30\}$. $\gamma_J[\mathrm{dB}]\approx P_J[\mathrm{dBm}]-16.4$ với $d_0\approx375$ m. | Mọi run trước 2026-12-01 18:50 (v_w = 1, không jam) là SAI bài toán → chạy lại vào `results_static`. Test: `test_aod_error_within_bound` (AoD hằng), `test_pj_random_in_training_fixed_in_eval` |

### Q5. Gradient của PGA perfect-CSI

Khi dùng kênh thật, hệ số co beamformer được tính trực tiếp từ công suất rò rỉ thật. Nhánh này tránh truyền gradient qua các hạng sai số AoD bằng 0, vốn có thể làm đạo hàm của `sqrt(0)` không hữu hạn và khiến PGA đứng yên. Cả mục tiêu MMSE của PGA và các ứng viên WMMSE của oracle dùng cùng phép co chính xác. `pga_oracle_best` là tham chiếu perfect-CSI với tìm kiếm cục bộ và lưới hữu hạn.

### Q6. Đích PGA với CSI ước lượng và sai số AoD bằng 0

Tính các chuẩn Euclid và Frobenius trong cận AoD bằng `vector_norm` để gradient tại chuẩn bằng 0 hữu hạn. Giá trị cận, hạng bất định gain và cấu hình QPPO giữ nguyên. Test `test_estimated_pga_moves_with_zero_aod_error` kiểm tra đích PGA có dịch chuyển khi sai số AoD bằng 0 nhưng gain vẫn bất định.

### Q7. Chốt Proposed Hybrid biên độ

Proposed là `qppo_amplitude_mlp` tại tag `monet-hybrid-fd-v1` (`f4fc775`), dùng `monet_fd`: Willie jam pilot và mọi slot dữ liệu. Actor mã hóa biên độ thực, mạch 4 qubit, hai lớp strongly entangling và đọc bốn ZZ vòng. Hai critic MLP `[50,50]`, PGA–WMMSE và phép co $\chi$ phục vụ chính sách tại AP.

- Ablation học trọng số AoD `532d724` dừng sau một seed. Validation chọn vòng 0 (5,5995 so với 5,5846 ở vòng 15 và 5,5526 ở vòng 20). Vòng 20 tăng 0,0373 bit/s/Hz trên bộ 510000, với độ lệch chuẩn $\log_{10}w_\rho=0{,}0018$. [CSV] `20261203_175508_qppo_amplitude_learned_aod_ma_monet_fd_N6_seed0`

### Q8. Readout và đối chứng tham số kiểu QIMARL

- Linear readout của Proposed nhận bốn giá trị ZZ vòng, nên vector trung bình Gaussian trước tanh nằm trong không gian affine hạng tối đa 4. Đích PGA và phép chiếu khả thi vẫn phụ thuộc trạng thái. Các ablation thử 4 qubit với 10 đầu đo, 6 qubit với ZZ vòng, 6 qubit với 21 đầu đo (6 Z và 15 ZZ), và bỏ khối cục bộ. Ở $N=6$, readout 21 đầu đo cho phép ma trận đầu ra đạt hạng 19. Hạng thực tế còn phụ thuộc đặc trưng và trọng số học được. Suy luận dạng toàn phương thực hỗ trợ các biến thể này.
- Ba actor cùng môi trường, thuật toán PPO, hai critic `[50,50]` và solver PGA–WMMSE. Ở $N=6$, số tham số actor lần lượt là 2.921 (Hybrid), 2.936 (MLP `[14,14]` ghép tham số) và 114.982 (MLP `[256,256]`). Mỗi critic có 11.251 tham số, gồm cả estimator chi phí riêng.
- Bảng dùng trung bình qua seed, CI Student t 95% và p-value Welch so với Hybrid. Validation chọn checkpoint dùng seed base 200000, sinh kênh trên CPU và 32 episode mỗi mức công suất ở cả hai plan train. Test 760000 cũng sinh kênh trên CPU, cùng cấu hình lấy mẫu cho các phương pháp. Ở `unseen_aod`, sai số AoD lớn hơn và AP dùng cận đã cập nhật với `c_a=0.10` khi lập quan sát và tính $\chi$. Lưu riêng số đo batch 1; chỉ gộp khi cùng profile và thiết bị.
- Mức tham chiếu khi quyết định mở rộng ablation ở một seed là 0,3 bit/s/Hz trên validation. Số liệu test dành cho các cấu hình đã chốt, gồm đối chứng ghép tham số và MLP lớn.
