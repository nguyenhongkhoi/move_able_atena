# 02 — Thiết kế môi trường và CMDP

Môi trường là **một bản duy nhất** (`code/envs/`), dùng chung cho agent đề xuất, mọi baseline và mọi ablation. Môi trường được vector hóa thành $B$ instance song song (mặc định $B=128$) bằng tensor PyTorch có chiều batch đầu tiên.

## 1. Thang thời gian

| Mức | Ký hiệu | Giá trị mặc định | Cái gì được rút mới | Nguồn |
|---|---|---|---|---|
| Episode | $N_s$ slot | 150 | Góc path $\theta_{k,\ell},\phi_{k,\ell}$; khoảng cách $d_k$, $d_0$ (rút **độc lập**); $p_{\max}$ (lúc train); $\mu_a$ và sai số virtual AoD (chỉ với agent sweep $\mu$). Vị trí anten **không** bị reset (xem bên dưới) | [Của tôi, Sec. 2.1, 5.2, Table 1] |
| Block | $T_b$ slot | 30 (→ 5 block/episode) | Path gain $\hat{\mathbf g}_k,\Delta\mathbf g_k$ ($k\ge1$), $\hat{\mathbf g}_0,\Delta\mathbf g_0$ | [Của tôi, Sec. 2.1, Eq. (5)] |
| Slot | $t$ | — | Action → vị trí $\mathbf T^t$ → $\mathbf W^t$ → reward, cost | [Của tôi, Sec. 5.2] |

**Vị trí ban đầu $\mathbf T^0$** *(đã chốt với tác giả, 2026-11-06)*:

- **Episode đầu tiên** của mỗi instance môi trường bắt đầu từ **mảng cố định** (lưới FPA, cùng bố trí với baseline B1).
- **Các episode sau** bắt đầu từ vị trí cuối $\mathbf T^{N_s}$ của episode trước: anten được giữ nguyên chỗ, và episode sau tiếp tục tối ưu từ kết quả của episode trước.
- Khi đánh giá: mỗi chuỗi đánh giá (mỗi điểm kịch bản) bắt đầu từ lưới FPA, các episode trong chuỗi nối tiếp nhau theo cùng thứ tự seed cho mọi thuật toán.
- Hàm `reset()` có tham số `keep_positions=True` (mặc định). Đặt `False` thì quay về lưới FPA.

Bài đang viết chưa mô tả điểm này, cần bổ sung vào Sec. 5.2.

## 2. Sinh kênh (mỗi instance)

Mọi đại lượng được chuẩn hóa theo công suất nhiễu: $\tilde{\mathbf g}=\mathbf g/\sigma$, nên $\sigma^2=\hat\sigma_w^2=1$ và $p_{th}\to(\tau^{2\epsilon_c}-1)/\tau$ [Của tôi, Sec. 5.1]. Công suất $p_{\max}$ được đổi sang đơn vị chuẩn hóa là $p_{\max}/\sigma^2$.

**Hướng path** [Của tôi, Sec. 2.1, Eq. (1)]

$$\boldsymbol\rho_{k,\ell}=[\sin\theta_{k,\ell}\cos\phi_{k,\ell},\ \cos\theta_{k,\ell}]^T,\quad \theta=\arccos(1-2u),\ u\sim\mathcal U[0,1],\ \phi\sim\mathcal U[0,\pi]$$

$$[\mathbf f_k(\mathbf t_n)]_\ell=e^{j\frac{2\pi}{\lambda}\mathbf t_n^T\boldsymbol\rho_{k,\ell}},\qquad \mathbf F_k(\mathbf T)\in\mathbb C^{L_k\times N},\qquad \mathbf h_k(\mathbf T)=\mathbf F_k^H(\mathbf T)\,\mathbf g_k$$

**User** $k=1..K$ (Rician) [Của tôi, Eq. (3)–(4)]

- $d_k\sim\mathcal U[200,300]$ m, $\beta_k=\beta_0d_k^{-\alpha_{pl}}$, $\beta_0=(\lambda/4\pi)^2$.
- $\Omega_{k,1}=\frac{\kappa_k}{\kappa_k+1}\beta_k$, $\Omega_{k,\ell}=\frac{\beta_k}{(\kappa_k+1)(L_k-1)}$ với $\ell\ge2$.
- Ước lượng: $\hat g_{k,1}=\sqrt{\Omega_{k,1}}e^{j\psi_k}$ với $\psi_k\sim\mathcal U[0,2\pi)$, và $\hat g_{k,\ell}\sim\mathcal{CN}(0,\Omega_{k,\ell})$ với $\ell\ge2$.
- Sai số: $\Delta g_{k,\ell}\sim\mathcal{CN}(0,\nu^2\Omega_{k,\ell})$, kênh thật $\mathbf g_k=\hat{\mathbf g}_k+\Delta\mathbf g_k$ [Của tôi, Eq. (6)].
- Hiệp phương sai sai số: $\boldsymbol\Sigma_{e,k}(\mathbf T)=\nu^2\mathbf F_k^H\mathbf D_k\mathbf F_k$, $\mathbf D_k=\mathrm{diag}(\Omega_{k,\cdot})$ [Của tôi, Eq. (7)].

**Warden** $k=0$ (Rayleigh) [Của tôi, Eq. (5), (8)]

- **Vị trí warden độc lập với user** *(đã chốt với tác giả)*. Bỏ quan hệ $d_0=\varsigma_d\bar d_u$ trong bản thảo, vì quan hệ này là AI tự thêm, không phải thiết kế của tác giả.
  - $d_0\sim\mathcal U[d_{0,\min},d_{0,\max}]$ được rút **độc lập** với $d_k$. Góc path của warden vốn đã độc lập với góc của user.
  - Warden phải **đủ xa hệ thống**: chọn $d_{0,\min}\ge\max d_k=300$ m, để warden luôn xa hơn mọi user (khớp câu "located farther from the AP than the users" ở Sec. 2.1).
  - `[CHƯA RÕ]` Đề xuất mặc định $d_0\sim\mathcal U[300,450]$ m (trung bình 375 m, bằng giá trị mặc định cũ $1.5\times250$ m, nên các ví dụ số ở Sec. 3.3 vẫn cùng bậc).
  - Sweep cũ theo $\varsigma_d$ được thay bằng sweep theo $d_0$ cố định, xem `07_experiment_plan.md`.
- $\hat g_{0,\ell}\sim\mathcal{CN}(0,\beta_0d_0^{-\alpha_{pl}}/L_0)$.
- Sai số $\Delta\mathbf g_0$ với $\|\Delta\mathbf g_0\|\le\varepsilon_g=\delta_0\|\hat{\mathbf g}_0\|$, sinh theo một trong ba chế độ:
  - `ball` (train và đánh giá thường): đều trong quả cầu $\mathbb C^{L_0}\cong\mathbb R^{2L_0}$.
  - `sphere` (stress test): hướng ngẫu nhiên trên mặt cầu.
  - `worst` (sanity check): gradient ascent trên mặt cầu, tối đa $P_w$ [Của tôi, Sec. 6.3].
- Khi $L_0<L_k$: zero-pad các path của warden trong observation [Của tôi, Sec. 5.2].

**Sai số góc kiểu Mao: sai số trên virtual AoD** *(tác giả chốt 2026-11-06: "giống bài sum-rate")* [Gốc-Mao, Sec. IV, Fig. 2c]

- Mao định nghĩa sai số là hiệu giữa virtual AoD thật và virtual AoD ước lượng, phân bố đều trong $[-\mu,\mu]$. Virtual AoD là **các thành phần của $\boldsymbol\rho$** (không phải góc $\theta$, $\phi$):
  $$\hat{\boldsymbol\rho}_{k,\ell}=\boldsymbol\rho_{k,\ell}+\mathbf e_{k,\ell},\qquad [\mathbf e_{k,\ell}]_i\sim\mathcal U[-\mu_a,\mu_a],\ i\in\{x,y\}$$
- Áp cho **mọi path của cả user và warden**. Rút một lần mỗi episode, vì góc thật cũng cố định trong episode.
- AP dùng $\hat{\mathbf F}_k$ (tính từ $\hat{\boldsymbol\rho}$) cho $\hat{\mathbf h}_k$, $\boldsymbol\Sigma_{e,k}$, $\boldsymbol\Gamma_0$, $\chi$. Kênh thật dùng $\boldsymbol\rho$ thật.
- Khi $\mu_a>0$, Prop. 1 không còn được đảm bảo, nên cost có giá trị khác 0, $\Lambda$ tăng, và agent phải học thêm safety margin $a_m$ [Của tôi, Sec. 5.2].
- **Agent cho sweep $\mu$:** mỗi episode rút $\mu_a\sim\mathcal U[0,0.35]$ và đưa $\mu_a$ vào state. AP biết cận sai số, giống như biết $\nu$ và $\delta_0$. Agent mặc định (cho sweep $p_{\max}$, $N$, $L$) dùng $\mu_a=0$ cố định.
- Bản thảo (Sec. 2.2) ghi sai số trên $\theta$, $\phi$ và nói là "để tái tạo [1]". Điều này không khớp với Mao, nên cần sửa bài (xem DEVIATIONS P6).

**AP biết / không biết** [Của tôi, Sec. 2.2]

| AP biết (policy, beamformer, $\chi$ được dùng) | Chỉ simulator biết (chỉ dùng tính reward/cost) |
|---|---|
| $\hat{\mathbf g}_k$, $\hat{\boldsymbol\rho}$, $\mu_a$, $\nu$, $\delta_0$, $\{\mathbf D_k\}$, $\mathbf T$, $p_{\max}$, $\beta_k$, SINR ước lượng | $\mathbf g_k$, $\mathbf g_0$, $P_w^{\rm true}$, $\boldsymbol\rho$ thật, SINR thật |

## 3. Action $\mathbf a_t\in[-1,1]^{3N+2}$ (v4, DEVIATIONS P13; v3 = P11)

> **v4 (mặc định):** cùng bố cục, nhưng hướng di chuyển là **đích PGA** chứ không phải 1 bước gradient:
> $\mathbf d_n^t=\beta_n(\mathbf t_n^{\rm PGA}-\mathbf t_n^{t-1})+c\,\Delta_{\max}\mathbf a_{{\rm res},n}$, với $\mathbf t^{\rm PGA}$ = 10 bước ascent $0.05\lambda$ trên $\hat R$ (MMSE + $\chi$), chiếu $\Delta_{\max}$ và $\mathcal M$ (giống baseline PGA). Bias khởi tạo $b_n=1.1$ ⇒ $\beta_n\approx0.9$. State thêm $(\mathbf T^{\rm PGA}-\mathbf T)/\Delta_{\max}$ và mức tăng $\hat R$ dự đoán ⇒ 195 chiều. Bảng dưới là bản v3 (`pos_action: grad_guided`).

Actor xuất mẫu Gaussian thô $\mathbf u_t$, sau đó $\mathbf a_t=\tanh(\mathbf u_t)$ [Của tôi, Sec. 5.3]. Ánh xạ sang tham số điều khiển [Của tôi, Eq. (29), sửa ở v3]:

| Thành phần | Chiều | Ánh xạ | Miền |
|---|---|---|---|
| $\mathbf b$ (bước theo gradient) | $N$ | $\beta_n=\frac12(1+b_n)$ | $\beta_n\in[0,1]$ |
| $\mathbf a_{\rm res}$ (residual) | $2N$ | $\mathbf d_n^t=\Delta_{\max}\big(\beta_n\hat{\mathbf g}_n+c\,\mathbf a_{{\rm res},n}\big)$, $c=0.25$; $\hat{\mathbf g}_n$ = hướng đơn vị của $\nabla_{\mathbf t_n}\hat R(\mathbf T^{t-1})$ (cùng gradient trong state, P9) | sau đó cắt $\|\mathbf d_n^t\|\le\Delta_{\max}=0.25\lambda$ |
| deadzone | — | $\|\mathbf d_n^t\|<0.1\Delta_{\max}\Rightarrow\mathbf d_n^t=\mathbf 0$ (anten đứng yên, không tốn overhead) | — |
| $a_\mu$ | 1 | $\mu_w=\mu_{\rm ref}10^{3a_\mu}$, $\mu_{\rm ref}=\mathrm{tr}(\hat{\mathbf H}\hat{\mathbf H}^H)/\mathrm{tr}(\boldsymbol\Gamma_0)$ [Eq. (27)] | $\mu_w\in[10^{-3},10^{3}]\mu_{\rm ref}$ |
| $a_m$ | 1 | $m_{dB}=\frac12 m_{\max}(1+a_m)$, $p^{\rm eff}_{th}=p_{th}10^{-m_{dB}/10}$ | $m_{dB}\in[0,10]$ dB |

Với $N=6$, action có **20 chiều** (v1/v2: $2N+2=14$ chiều với $\mathbf d_n^t=\frac{\Delta_{\max}}{\sqrt2}\mathbf a_{{\rm pos},n}$; vẫn chạy được bằng `env.interface_overrides: {pos_action: displacement}`). Hung giữ vị trí tuyệt đối $2N$ chiều.

## 4. Chuyển trạng thái trong một slot (thứ tự thực thi)

1. **Vị trí thô:** $\mathbf t_n'=\Pi_{\mathcal M}(\mathbf t_n^{t-1}+\mathbf d_n^t)$, với $\Pi_{\mathcal M}$ là clip từng tọa độ vào $[0,A]$ [Của tôi, Sec. 5.2].
2. **Repair** tối đa $I_{\rm rep}$ vòng [Của tôi, Sec. 5.2]:
   - Mỗi cặp $(n,n')$ có khoảng cách $<d_{\min}$ được đẩy ra xa nhau dọc đường nối, mỗi anten một nửa phần thiếu hụt.
   - Chiếu lại vào $\mathcal M$ và kiểm tra $\|\mathbf t_n-\mathbf t_n^{t-1}\|\le\Delta_{\max}$.
   - Nếu vẫn vi phạm: các anten liên quan trở về $\mathbf t_n^{t-1}$, và $\bar\rho^t_{\rm rep}$ là tỉ lệ anten bị trả về.
   - `[CHƯA RÕ]` $I_{\rm rep}$. Đề xuất: **5**.
   - `[CHƯA RÕ]` "Đẩy một nửa phần thiếu hụt" có nghĩa là mỗi anten dịch $\frac12(d_{\min}-\|\cdot\|)$ hay tổng dịch $\frac12$? Đề xuất: **mỗi anten dịch $\frac12$ phần thiếu hụt**, tức cặp anten vừa đủ $d_{\min}$ sau một bước.
3. **Overhead:** $\eta^t_{\rm mov}=1-\varsigma_m\max_n\|\mathbf d_n^t\|/\Delta_{\max}$, với $\mathbf d_n^t$ là dịch chuyển **thực tế** sau repair [Của tôi, Eq. (10)].
4. **Kênh ước lượng tại $\mathbf T^t$:** $\hat{\mathbf h}_k=\hat{\mathbf F}_k^H\hat{\mathbf g}_k$, $\boldsymbol\Sigma_{e,k}$, $\hat{\mathbf h}_0=\hat{\mathbf F}_0^H\hat{\mathbf g}_0$, $\boldsymbol\Gamma_0=\hat{\mathbf h}_0\hat{\mathbf h}_0^H+\varepsilon_g^2\hat{\mathbf F}_0^H\hat{\mathbf F}_0$.
5. **WMMSE** (8 vòng, $\mu_w$ từ $a_\mu$) cho ra $\mathbf W_0$, xem `04_algorithm.md` [Của tôi, Eq. (24)–(26)].
6. **Rescaling:** $\chi=\min\!\big(1,\sqrt{p^{\rm eff}_{th}}/(\|\mathbf W_0^H\hat{\mathbf h}_0\|+\varepsilon_g\|\hat{\mathbf F}_0\mathbf W_0\|_2)\big)$, $\mathbf W^t=\chi\mathbf W_0$ [Của tôi, Eq. (17)].
7. **Đánh giá trên kênh thật:**
   - $\gamma_k$, $R_k=\log_2(1+\gamma_k)$ [Eq. (9)], $R^t_{\rm sum}=\eta^t_{\rm mov}\sum_kR_k$ [Eq. (10)].
   - $P_w^{t,\rm true}=\|\mathbf W^{tH}\mathbf h_0\|^2$ [Eq. (11)].
8. **Reward, cost** (mục 6), cập nhật CQI ước lượng $\hat\gamma_k^{t}$ cho observation kế tiếp.
9. Nếu $t \bmod T_b=0$: rút lại path gain (block mới). Nếu $t=N_s$: kết thúc episode.

`[CHƯA RÕ]` **Kết thúc tại $t=N_s$: terminal hay time-limit truncation?** Đề xuất: coi là **terminal thật** (horizon cố định, không bootstrap), vì $N_s$ là độ dài khung đánh giá (23).

## 5. Observation $\mathbf s_t$ [Của tôi, Eq. (28)]

$L\triangleq\max(L_k,L_0)$. Kích thước tổng quát: $2N+4(K+1)L+2(K+1)N+2K+4$.

Có **hai thay đổi so với Eq. (28) của bản thảo**, do sai số được đặt trên virtual AoD:

- Đặc trưng góc là $\hat{\boldsymbol\rho}_{k,\ell}$ (2 số/path) thay cho $\sin/\cos$ của $\hat\theta,\hat\phi$ (4 số/path). Field response chỉ phụ thuộc vào $\boldsymbol\rho$, nên $\hat{\boldsymbol\rho}$ đủ thông tin. Hơn nữa, khi có sai số trên $\boldsymbol\rho$ thì $\hat\theta,\hat\phi$ không còn xác định.
- Thêm 1 chiều $\mu_a$.

| Thành phần | Chiều ($N{=}6,K{=}4,L{=}4$) | Chuẩn hóa `[Đề xuất]` |
|---|---|---|
| $\mathbf T^{t-1}$ | $2N=12$ | $/A$ về $[0,1]$ |
| $\hat{\boldsymbol\rho}_{k,\ell}$ (virtual AoD ước lượng), $k=0..K$ | $2(K+1)L=40$ | không cần (đã nằm trong khoảng $[-1.35,1.35]$) |
| $\hat{\mathbf g}_k$ (Re, Im), $k=0..K$ | $2(K+1)L=40$ | $/\sqrt{\beta_k}$ (biên độ được giữ trong $\log\beta_k$) |
| $\hat{\mathbf h}_k(\mathbf T^{t-1})$ (Re, Im), $k=0..K$ | $2(K+1)N=60$ | $/\sqrt{\beta_k}$ |
| $\log\beta_k$, $k=0..K$ | $K+1=5$ | đơn vị dB, chuẩn hóa bằng running mean/std |
| $\hat\gamma_k^{t-1}$ (CQI ước lượng), $k=1..K$ | $K=4$ | $10\log_{10}$, chuẩn hóa bằng running mean/std |
| Tuổi block | 1 | $(t-1\bmod T_b)/T_b$ |
| $p_{\max}$ | 1 | $(p_{\max}^{\rm dBm}-12.5)/17.5$ về $[-1,1]$ |
| $\mu_a$ | 1 | $/0.35$ (bằng 0 với agent mặc định) |
| **Tổng** | **164** (bản thảo ghi 203 — cần sửa, DEVIATIONS P6) | Thêm running mean/std cho toàn vector `[Đề xuất]` (cột có std = 0 thì bỏ qua chuẩn hóa) |

- **CQI $\gamma_k^{t-1}$ = SINR ước lượng** *(đã chốt với tác giả)*. Tính bằng $\hat{\mathbf h}_k(\mathbf T^{t-1})$ và $\mathbf W^{t-1}$ đã rescale, dùng công thức (9) với $\hat{\mathbf h}$ thay cho $\mathbf h$. Như vậy policy **hoàn toàn không** thấy đại lượng nào tính từ kênh thật.
- CQI tại $t=1$: nếu là episode đầu thì tính SINR ước lượng tại $\mathbf T^0$ với $\mathbf W$ MMSE khởi tạo (26) đã rescale. Nếu là episode sau thì tính với $\mathbf W$ của episode mới (path gain mới) tại $\mathbf T^0$. `[Đề xuất]`
- Đặc trưng $\hat{\mathbf h}_k$ của warden ($k=0$) **là ước lượng**, nên được phép đưa vào observation. $P_w^{\rm true}$ thì không bao giờ được đưa vào.

## 6. Reward, cost, dual [Của tôi, Eq. (30)–(31)]

$$r_t=R^t_{\rm sum}-\rho_{\rm rep}\bar\rho^t_{\rm rep},\qquad c_t=\frac{[P_w^{t,\rm true}-p_{th}]_+}{p_{th}}$$

$$\mathcal L(\pi,\Lambda)=J_r(\pi)-\Lambda(J_c(\pi)-d_c),\qquad \Lambda\leftarrow[\Lambda+\alpha_\Lambda(\hat J_c-d_c)]_+$$

- $d_c=0.01$, $\alpha_\Lambda=1$ [Của tôi, Table 1].
- `[CHƯA RÕ]` $\rho_{\rm rep}$. Đề xuất: **1.0** (bit/s/Hz trên mỗi phần anten bị trả về), cùng bậc với một user.
- `[CHƯA RÕ]` **$\hat J_c$ là cost trung bình mỗi bước hay cost chiết khấu?** Đề xuất: **trung bình cost mỗi bước của batch rollout** (cách phổ biến trong PPO-Lagrangian). Khi đó $d_c=0.01$ có nghĩa là vi phạm trung bình 1% $p_{th}$.
- Ở cấu hình danh nghĩa (sai số gain bị chặn, có rescaling), $c_t\equiv0$ và $\Lambda\to0$. Cost chỉ khác 0 khi bật sai số góc warden, trong stress test, hoặc ở ablation bỏ rescaling.

## 7. Ký hiệu trùng, cần tách tên biến trong code

| Ký hiệu | Nghĩa 1 | Nghĩa 2 | Tên biến đề xuất |
|---|---|---|---|
| $\lambda$ | bước sóng | hệ số điều chuẩn WMMSE (25) | `wavelength`, `lam_reg` |
| $\boldsymbol\rho$ | hướng path | $\rho_{\rm rep}$ phạt repair | `rho_dir`, `rho_rep` |
| $\varrho$ | tỉ lệ PPO (33) | hệ số phạt PDA [Gốc-Mao] | `ratio`, `pda_penalty` |
| $\beta$ | path gain | trọng số WMMSE [Gốc-Mao, Eq. (11)] | `path_gain`, `wmmse_beta` |
| $\kappa$ | hệ số Rician | hệ số tăng $\varrho$ [Gốc-Mao] | `rician_k`, `pda_kappa` |
| $\tau$ | bất định nhiễu | chu kỳ lấy mẫu [Gốc-Hung] | `tau_nu` |
| $\epsilon$ | $\epsilon_c$ covert | $\epsilon_p$ clip PPO | `eps_covert`, `clip_eps` |
