"""Cập nhật vị trí anten của BSUM-PDA [Gốc-Mao, Sec. III-B] (batched, PyTorch).

Bài toán con theo từng anten n (các anten khác cố định), (19):
    min_{t_n}  f(t_n) = sum_k beta_k ( |phi_k|^2 sum_i |w_i^H h_k|^2 - 2 Re{phi_k^* h_k^H w_k} )
    s.t.       t_n ∈ M,  ||t_n - t_n'|| >= d_min,  g(t_n) = sum_k |w_k^H h_0|^2 <= p_th
Như Mao: dựng CẬN TRÊN bậc hai cho f và g quanh t_n^(m), tuyến tính hóa ràng buộc khoảng cách (28),
rồi giải bài toán lồi (29).

solver = "cvxpy" (MẶC ĐỊNH, đúng Mao):
  Mao khai triển |w_i^H h_k(t_n)|^2 (20) và Re{phi^* h^H w} (24) thành tổng các hạng tử
  |alpha_j| cos(omega_j^T t_n + angle_j) rồi chặn TỪNG hạng tử bằng Taylor bậc 2 psi^ub (23) /
  psi^lb (27) với độ cong (2pi/lambda)^2 (rho^T d)^2. Cộng lại, cận trên đúng bằng
      f(t0) + grad f(t0)^T d + 1/2 d^T H_f d,   H_f = sum_j |alpha_j| omega_j omega_j^T
  (gradient của mỗi psi^ub bằng gradient thật). H_f ở đây được tính với ĐÚNG biên độ từng hạng tử
  của Mao: hạng tử cùng anten |alpha^{n,n,l,l'}| (tần số rho_l - rho_l') và hạng tử khác anten
  |alpha^{n,n',l,l'}| (tần số rho_l) — cộng theo n', l' riêng rẽ như (20)–(22).
  Tương tự cho ràng buộc (C3') với h0 -> ellipse. Bài toán lồi (29) (QCQP 2 biến / anten, gộp cho
  cả batch thành 1 bài toán tách được) giải bằng cvxpy thay cho CVX (MATLAB) [Gốc-Mao, ref. 19].
solver = "dykstra" (tùy chọn nhanh, KHÔNG đúng Mao): cận đẳng hướng lambda_max(H) I với biên độ gộp
  |c| |b|, giải bằng phép chiếu Dykstra — chỉ dùng khi cần chạy nhanh.
Độ dài theo lambda: pha = 2 pi rho^T t.
"""
from __future__ import annotations

import math

import torch

from envs.channel import channels, field_response


def _x_all(T, W, rho, g, mask):
    """x[b,i,e] = w_i^H h_e(T)  (e = 0 warden, 1..K user)."""
    h = channels(field_response(T, rho, mask), g)                       # [B,E,N]
    return torch.einsum("bni,ben->bie", W.conj(), h), h


def f_and_g(T, W, phi, beta, rho, g, mask):
    """f (hàm mục tiêu con (19a), bỏ hằng) và g (leakage, (19b)) -> [B], [B]."""
    x, _ = _x_all(T, W, rho, g, mask)
    xu = x[:, :, 1:]                                                    # [B,K(i),K(k)] = w_i^H h_k
    pw = (xu.abs() ** 2).sum(1)                                         # sum_i |w_i^H h_k|^2  [B,K]
    dk = torch.diagonal(xu, dim1=-2, dim2=-1)                           # w_k^H h_k
    # Re{phi^* h^H w} = Re{phi^* conj(w^H h)}
    lin = (phi.conj() * dk.conj()).real
    f = (beta * ((phi.abs() ** 2) * pw - 2.0 * lin)).sum(-1)
    gl = (x[:, :, 0].abs() ** 2).sum(-1)
    return f, gl


def curvature_matrices(T, n, W, phi, beta, rho, g, mask, mao: bool = True):
    """Ma trận độ cong của cận trên H_f, H_g [B,2,2] theo t_n.

    mao=True : biên độ từng hạng tử đúng như [Gốc-Mao, Eq. (20)–(27)]:
               hạng tử khác anten: 2 |w_in||w_in'||g_kl||g_kl'|, tần số 2pi rho_kl (cộng theo n'≠n, l')
               hạng tử cùng anten: 2 |w_in|^2 |g_kl||g_kl'| (l<l'), tần số 2pi (rho_kl - rho_kl')
               hạng tử tuyến tính (24): 2 beta_k |phi_k||w_kn||g_kl|, tần số 2pi rho_kl
    mao=False: gộp các hạng tử khác anten thành |c_ik| (chặt hơn) — dùng cho solver dykstra.
    """
    x, h = _x_all(T, W, rho, g, mask)                                   # x [B,K,E], h [B,E,N]
    Wn = W[:, n, :]                                                     # [B,K]
    hn = h[:, :, n]                                                     # [B,E]
    bco = Wn.conj()[:, :, None, None] * g[:, None, :, :]                # b_{i,e,l} = w_in^* g_el [B,K,E,L]
    om = 2.0 * math.pi * rho                                            # [B,E,L,2]
    O = om[..., :, None] * om[..., None, :]                             # [B,E,L,2,2]
    dom = om[:, :, :, None, :] - om[:, :, None, :, :]                   # [B,E,L,L,2]
    DO = dom[..., :, None] * dom[..., None, :]                          # [B,E,L,L,2,2]
    ab = bco.abs()
    if mao:
        # sum_{n'≠n} |w_in'| * sum_l' |g_el'|  (mỗi hạng tử (n', l, l') được chặn riêng)
        w_other = W.abs().sum(1) - Wn.abs()                             # [B,K]
        ac = w_other[:, :, None] * g.abs().sum(-1)[:, None, :]          # [B,K,E]
    else:
        ac = (x - Wn.conj()[:, :, None] * hn[:, None, :]).abs()         # |c_ie| (phần không phụ thuộc t_n)
    S1 = 2.0 * torch.einsum("bie,biel,belxy->biexy", ac, ab, O)
    P = torch.einsum("biel,biem,belmxy->biexy", ab, ab, DO)
    Q = S1 + P                                                          # chặn độ cong của |x_ie|^2
    cu = beta * phi.abs() ** 2                                          # [B,K]
    Hf = torch.einsum("bk,bikxy->bxy", cu, Q[:, :, 1:])
    bkk = torch.diagonal(ab[:, :, 1:, :], dim1=1, dim2=2).permute(0, 2, 1)   # |b_{k,k,l}| [B,K,L]
    Hf = Hf + torch.einsum("bk,bkl,bklxy->bxy", 2.0 * beta * phi.abs(), bkk, O[:, 1:])
    Hg = Q[:, :, 0].sum(1)
    return 0.5 * (Hf + Hf.transpose(-1, -2)), 0.5 * (Hg + Hg.transpose(-1, -2))


def curvature_bounds(T, n, W, phi, beta, rho, g, mask):
    """Hằng số đẳng hướng L_f = lambda_max(H_f), L_g = lambda_max(H_g) (solver dykstra)."""
    Hf, Hg = curvature_matrices(T, n, W, phi, beta, rho, g, mask, mao=False)
    Lf = torch.linalg.eigvalsh(Hf)[..., -1].clamp_min(1e-12)
    Lg = torch.linalg.eigvalsh(Hg)[..., -1].clamp_min(1e-12)
    return Lf, Lg


def _proj_ball(x, c, r):
    d = x - c
    nrm = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    return c + d * torch.clamp(r[:, None] / nrm.clamp_min(1e-300), max=1.0)


def _proj_half(x, a, beta):
    """Chiếu lên {t : a^T t >= beta}, a đơn vị."""
    v = (x * a).sum(-1)
    return x + torch.clamp(beta - v, min=0.0)[:, None] * a


def _grads(T0, n, W, phi, beta, rho, g, mask):
    """grad_{t_n} f, grad_{t_n} g (chính xác, autograd) và f, g tại T0."""
    with torch.enable_grad():
        Tv = T0.clone().requires_grad_(True)
        f, gl = f_and_g(Tv, W, phi, beta, rho, g, mask)
        gf = torch.autograd.grad(f.sum(), Tv, retain_graph=True)[0][:, n]
        gg = torch.autograd.grad(gl.sum(), Tv)[0][:, n]
    return gf.detach(), gg.detach(), f.detach(), gl.detach()


def _halfspaces(T0, n, d_min):
    """(28): a_m^T t >= d_min + a_m^T t_m,  a_m = (t0 - t_m)/||t0 - t_m||."""
    t0 = T0[:, n]
    A_list, b_list = [], []
    for m in range(T0.shape[1]):
        if m == n:
            continue
        diff = t0 - T0[:, m]
        a = diff / torch.linalg.vector_norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
        A_list.append(a)
        b_list.append(d_min + (a * T0[:, m]).sum(-1))
    return A_list, b_list


# ------------------------------------------------------------------------------------------ cvxpy
_CVX_CACHE: dict = {}


def _cvx_problem(B: int, M: int):
    """Bài toán (29) cho cả batch: B khối 2 biến độc lập, tham số hóa (DPP) -> compile 1 lần.

    Biến d_b = t_b - t0_b. Với mỗi b:
        min  gf_b^T d_b + ||Lf_b d_b||^2                       (= cận trên (22)/(26) của f, bỏ hằng)
        s.t. gg_b^T d_b + ||Lg_b d_b||^2 <= s_b                 (C3'), s_b = p_th - g(t0)
             A_b d_b >= c_b                                     (C2', (28))
             lo_b <= d_b <= hi_b                                (t ∈ M)
    """
    key = (B, M)
    if key in _CVX_CACHE:
        return _CVX_CACHE[key]
    import cvxpy as cp
    d = cp.Variable((B, 2))
    P = {"gf": cp.Parameter((B, 2)), "gg": cp.Parameter((B, 2)), "s": cp.Parameter(B),
         "lo": cp.Parameter((B, 2)), "hi": cp.Parameter((B, 2)),
         "Lf": [cp.Parameter((2, 2)) for _ in range(B)], "Lg": [cp.Parameter((2, 2)) for _ in range(B)]}
    if M > 0:
        P["A"] = [cp.Parameter((M, 2)) for _ in range(B)]
        P["c"] = cp.Parameter((B, M))
    obj = cp.sum(cp.multiply(P["gf"], d))
    cons = [d >= P["lo"], d <= P["hi"]]
    for b in range(B):
        obj = obj + cp.sum_squares(P["Lf"][b] @ d[b])
        cons.append(P["gg"][b] @ d[b] + cp.sum_squares(P["Lg"][b] @ d[b]) <= P["s"][b])
        if M > 0:
            cons.append(P["A"][b] @ d[b] >= P["c"][b])
    prob = cp.Problem(cp.Minimize(obj), cons)
    _CVX_CACHE[key] = (prob, d, P)
    return _CVX_CACHE[key]


def _half_sqrt(H: torch.Tensor):
    """L với ||L d||^2 = 1/2 d^T H d  (H đối xứng PSD [B,2,2])."""
    D, U = torch.linalg.eigh(H)
    return (torch.sqrt(D.clamp_min(0.0) / 2.0)[..., :, None] * U.transpose(-1, -2))


def sca_update_antenna_cvx(T, n, W, phi, beta, rho, g, mask, p_th, A, d_min):
    """Một bước SCA cho anten n đúng cận trên của Mao, giải (29) bằng cvxpy. Trả về T mới."""
    import cvxpy as cp
    T0 = T.detach()
    gf, gg, f, gl = _grads(T0, n, W, phi, beta, rho, g, mask)
    Hf, Hg = curvature_matrices(T0, n, W, phi, beta, rho, g, mask, mao=True)
    B = T0.shape[0]
    t0 = T0[:, n].clamp(0.0, A)
    A_list, b_list = _halfspaces(T0, n, d_min)
    M = len(A_list)
    prob, dvar, P = _cvx_problem(B, M)
    np_ = lambda x: x.detach().cpu().double().numpy()  # noqa: E731
    P["gf"].value = np_(gf)
    P["gg"].value = np_(gg)
    # bảo đảm d = 0 luôn khả thi (tránh 1 instance làm cả batch vô nghiệm):
    #  - nếu g(t0) > p_th (W chưa thỏa (6)): không cho cận trên của leakage tăng thêm
    #  - nếu đang gần anten khác hơn d_min: không cho lại gần thêm theo hướng đó
    P["s"].value = np_((p_th - gl).clamp_min(0.0))
    P["lo"].value = np_(-t0)
    P["hi"].value = np_(A - t0)
    Lf, Lg = np_(_half_sqrt(Hf)), np_(_half_sqrt(Hg))
    for b in range(B):
        P["Lf"][b].value = Lf[b]
        P["Lg"][b].value = Lg[b]
    if M > 0:
        Am = torch.stack(A_list, dim=1)                                   # [B,M,2]
        cm = torch.stack(b_list, dim=1) - (Am * t0[:, None, :]).sum(-1)  # a^T d >= c - a^T t0
        Am_np = np_(Am)
        for b in range(B):
            P["A"][b].value = Am_np[b]
        P["c"].value = np_(cm.clamp_max(0.0))
    d_val = None
    for solver in ("CLARABEL", "ECOS", "SCS"):
        if solver not in cp.installed_solvers():
            continue
        try:
            prob.solve(solver=solver, warm_start=True)
        except Exception:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and dvar.value is not None:
            d_val = dvar.value
            break
    T_new = T0.clone()
    if d_val is not None:
        T_new[:, n] = t0 + torch.as_tensor(d_val, dtype=T0.dtype, device=T0.device)
    return T_new


# ------------------------------------------------------------------------------------------ dykstra
def sca_update_antenna(T, n, W, phi, beta, rho, g, mask, p_th, A, d_min, n_dykstra=50, solver="dykstra"):
    """Một bước SCA cho anten n (mọi instance song song). Trả về T mới.

    solver = "cvxpy" -> sca_update_antenna_cvx (đúng Mao); "dykstra" -> bản nhanh bên dưới.
    """
    if solver == "cvxpy":
        return sca_update_antenna_cvx(T, n, W, phi, beta, rho, g, mask, p_th, A, d_min)
    T0 = T.detach()
    gf, gg, f, gl = _grads(T0, n, W, phi, beta, rho, g, mask)
    Lf, Lg = curvature_bounds(T0, n, W, phi, beta, rho, g, mask)
    t0 = T0[:, n]
    p = t0 - gf / Lf[:, None]                                            # cực tiểu của cận trên đẳng hướng
    # cận trên của g: g0 + gg^T d + Lg/2 ||d||^2 <= p_th  <=>  ||t - (t0 - gg/Lg)||^2 <= r^2
    center = t0 - gg / Lg[:, None]
    r2 = (gg ** 2).sum(-1) / Lg ** 2 + 2.0 * (p_th - gl) / Lg
    r = torch.sqrt(r2.clamp_min(0.0))
    # (28): (t0 - t_m)^T (t - t_m) / ||t0 - t_m|| >= d_min
    halves = list(zip(*_halfspaces(T0, n, d_min)))
    projs = [lambda x: x.clamp(0.0, A), lambda x: _proj_ball(x, center, r)]
    projs += [(lambda x, a=a, bb=bb: _proj_half(x, a, bb)) for a, bb in halves]
    x = p.clone()
    incs = [torch.zeros_like(x) for _ in projs]
    for _ in range(n_dykstra):                                           # Dykstra -> chiếu lên giao
        for i, pr in enumerate(projs):
            y = pr(x + incs[i])
            incs[i] = x + incs[i] - y
            x = y
    T_new = T0.clone()
    T_new[:, n] = x
    return T_new
