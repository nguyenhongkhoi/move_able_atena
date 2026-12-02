"""Mô hình kênh field-response cho MA 2D.

Nguồn:
- Field response, h_k(T) = F_k^H(T) g_k                     [Của tôi, Eq. (1)–(2)] = [Gốc-Mao, Eq. (1)]
- rho = [sin(theta)cos(phi), cos(theta)], theta = arccos(1-2u), phi ~ U[0, pi]   [Của tôi, Sec. 2.1]
- User Rician: Omega_{k,1}, Omega_{k,l}                      [Của tôi, Eq. (3)–(4)]
- Warden Rayleigh: g_{0,l} ~ CN(0, beta0 d0^-alpha / L0)     [Của tôi, Eq. (5)]
- Sai số user: Delta g ~ CN(0, nu^2 Omega)                  [Của tôi, Eq. (6)–(7)]
- Sai số warden: ||Delta g0|| <= eps_g = delta0 ||g0_hat||  [Của tôi, Eq. (8)]
- Sai số virtual AoD: rho_hat = rho + e, e ~ U[-mu, mu]^2   [Gốc-Mao, Sec. IV] (tác giả chốt)
- Vị trí warden độc lập với user: d0 ~ U[d0_min, d0_max]    (tác giả chốt, sửa bản thảo)

Quy ước chỉ số thực thể: k = 0 là warden, k = 1..K là user. Tất cả mảng có
L_max = max(L_users, L_warden) path; path thừa được che bằng `path_mask`.
Chuẩn hóa: mọi path gain chia cho sigma (noise user) -> noise = 1; công suất phát giữ đơn vị W.
Vị trí anten tính theo đơn vị bước sóng lambda.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .utils import crandn, rand, uniform


@dataclass
class EpisodeGeometry:
    """Đại lượng cố định trong 1 episode (B instance)."""
    rho: torch.Tensor        # [B, K+1, L, 2] virtual AoD thật
    rho_hat: torch.Tensor    # [B, K+1, L, 2] virtual AoD ước lượng (AP biết)
    path_mask: torch.Tensor  # [K+1, L] float (1 = path tồn tại)
    dist_m: torch.Tensor     # [B, K+1] khoảng cách (m)
    beta: torch.Tensor       # [B, K+1] path gain trung bình ĐÃ chuẩn hóa theo sigma^2
    omega: torch.Tensor      # [B, K+1, L] công suất từng path (chuẩn hóa), = 0 ở path thừa
    mu_a: torch.Tensor       # [B] cận sai số virtual AoD của episode


@dataclass
class BlockGains:
    """Path gain của MỌI block trong episode (rút trước -> common random numbers)."""
    g_hat: torch.Tensor      # [B, nB, K+1, L] complex
    g_true: torch.Tensor     # [B, nB, K+1, L] complex
    eps_g: torch.Tensor      # [B, nB] bán kính sai số warden


def field_response(T: torch.Tensor, rho: torch.Tensor, path_mask: torch.Tensor) -> torch.Tensor:
    """F[b,k,l,n] = mask[k,l] * exp(j 2pi t_n^T rho_{k,l})   (t theo đơn vị lambda).

    T: [B, N, 2], rho: [B, K+1, L, 2] -> F: [B, K+1, L, N] complex128.
    Path thừa có hàng 0 -> không đóng góp vào h, Sigma_e hay F0^H F0.
    """
    phase = 2.0 * math.pi * torch.einsum("bnd,bkld->bkln", T.to(rho.dtype), rho)
    F = torch.complex(torch.cos(phase), torch.sin(phase))      # khả vi theo T (dùng cho PGA, SCA)
    return F * path_mask[None, :, :, None].to(F.real.dtype)


def channels(F: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """h_k = F_k^H g_k:  F [B,K+1,L,N], g [B,K+1,L] -> h [B,K+1,N]."""
    return torch.einsum("bkln,bkl->bkn", F.conj(), g)


def error_covariance(F: torch.Tensor, omega: torch.Tensor, nu) -> torch.Tensor:
    """Sigma_{e,k} = nu^2 F_k^H D_k F_k  -> [B, K+1, N, N]   [Của tôi, Eq. (7)].
    nu: số thực, hoặc tensor [B] (MONET: nu^2(gamma_J) = nu0^2 (1 + gamma_J) theo từng instance)."""
    S = torch.einsum("bkln,bkl,bklm->bknm", F.conj(), omega.to(F.dtype), F)
    if torch.is_tensor(nu):
        return (nu ** 2).to(S.real.dtype)[:, None, None, None] * S
    return (nu ** 2) * S


class ChannelSampler:
    """Rút hình học episode và path gain theo block, batched trên GPU/CPU."""

    def __init__(self, cfg: dict, device: torch.device) -> None:
        s, c = cfg["system"], cfg["csi"]
        self.device = device
        self.K = int(s["K"])
        self.Lu = int(s["L_users"])
        self.Lw = int(s["L_warden"])
        self.L = max(self.Lu, self.Lw)
        self.wavelength = float(s["wavelength_m"])
        self.alpha = float(s["pathloss_exp"])
        beta0 = s.get("beta0", "auto")
        self.beta0 = (self.wavelength / (4 * math.pi)) ** 2 if beta0 in (None, "auto") else float(beta0)
        self.kappa = 10.0 ** (float(s["rician_k_dB"]) / 10.0)
        self.d_user = tuple(float(x) for x in s["d_user_range_m"])
        self.d_warden = tuple(float(x) for x in s["d_warden_range_m"])
        self.d_warden_fixed = s.get("d_warden_fixed_m")
        self.noise_w = 10.0 ** ((float(s["noise_dBm"]) - 30.0) / 10.0)
        self.nu = float(c["nu"])
        self.delta0 = float(c["delta0"])
        self.warden_err_mode = str(c.get("warden_err_mode", "ball"))
        self.err_users = bool(c.get("angle_err_users", True))
        self.err_warden = bool(c.get("angle_err_warden", True))
        # mask path: hàng 0 = warden (L_w path), hàng 1..K = user (L_u path)
        mask = torch.zeros(self.K + 1, self.L, dtype=torch.float64, device=device)
        mask[0, : self.Lw] = 1.0
        mask[1:, : self.Lu] = 1.0
        self.path_mask = mask

    def sample_data_interference(self, geo: EpisodeGeometry, p_j_w: torch.Tensor,
                                 n_blocks: int, n_meas: int, gen: torch.Generator, *,
                                 slots_per_block: int, fading_corr: float = 1.0
                                 ) -> tuple[torch.Tensor, torch.Tensor]:
        """Nhiễu thật theo slot [B, nB, Tb, K] và báo cáo đầu block [B, nB, K]."""
        bearing = uniform(geo.dist_m.shape, 0.0, 2.0 * math.pi, gen, self.device)
        xy = geo.dist_m[..., None] * torch.stack([bearing.cos(), bearing.sin()], dim=-1)
        distance = torch.linalg.vector_norm(xy[:, 1:] - xy[:, :1], dim=-1).clamp_min(1.0)
        gain = self.beta0 * distance.pow(-self.alpha) / self.noise_w
        shape = (geo.dist_m.shape[0], n_blocks, self.K)
        link_scale = (p_j_w[:, None, None] * gain[:, None, :]).sqrt()
        link = link_scale * crandn(shape, gen, self.device)
        # Willie phát cùng một chuỗi mẫu đến các user, mỗi user có nhiễu thu riêng.
        jam_samples = crandn((shape[0], n_blocks, 1, n_meas), gen, self.device)
        receiver_noise = crandn((*shape, n_meas), gen, self.device)
        samples = link[..., None] * jam_samples + receiver_noise
        noise_est = samples.abs().square().mean(-1).clamp_min(1.0)
        first = 1.0 + link.abs().square()
        if fading_corr == 1.0 or slots_per_block == 1:
            return first.unsqueeze(2).expand(-1, -1, slots_per_block, -1), noise_est

        # AR(1) trên hệ số phức, giữ nguyên phương sai biên. Rút sau lượt đo để giữ
        # cùng mẫu đầu block và cùng báo cáo giữa các mức tương quan khi cùng seed.
        innovation_shape = (shape[0], n_blocks, slots_per_block - 1, self.K)
        innovations = crandn(innovation_shape, gen, self.device)
        innovations = innovations * (math.sqrt(1.0 - fading_corr**2) * link_scale.unsqueeze(2))
        per_slot = [first]
        for innovation in innovations.unbind(dim=2):
            link = fading_corr * link + innovation
            per_slot.append(1.0 + link.abs().square())
        return torch.stack(per_slot, dim=2), noise_est

    # ---------------------------------------------------------------- episode
    def sample_geometry(self, B: int, gen: torch.Generator, mu_a: torch.Tensor) -> EpisodeGeometry:
        dev, K, L = self.device, self.K, self.L
        # Góc path [Của tôi, Sec. 2.1]: theta = arccos(1-2u), phi ~ U[0, pi]
        u = rand((B, K + 1, L), gen, dev)
        theta = torch.arccos(1.0 - 2.0 * u)
        phi = uniform((B, K + 1, L), 0.0, math.pi, gen, dev)
        rho = torch.stack([torch.sin(theta) * torch.cos(phi), torch.cos(theta)], dim=-1)
        # Sai số virtual AoD kiểu Mao: e ~ U[-mu, mu] cho từng thành phần
        e = uniform((B, K + 1, L, 2), -1.0, 1.0, gen, dev) * mu_a[:, None, None, None]
        ent_mask = torch.ones(K + 1, dtype=torch.float64, device=dev)
        ent_mask[0] = 1.0 if self.err_warden else 0.0
        ent_mask[1:] = 1.0 if self.err_users else 0.0
        rho_hat = rho + e * ent_mask[None, :, None, None]
        m = self.path_mask[None, :, :, None]
        rho, rho_hat = rho * m, rho_hat * m

        # Khoảng cách: user ~ U[200,300] m; warden ĐỘC LẬP ~ U[d0_min, d0_max]
        d_u = uniform((B, K), *self.d_user, gen, dev)
        if self.d_warden_fixed is not None:
            d_0 = torch.full((B, 1), float(self.d_warden_fixed), dtype=torch.float64, device=dev)
        else:
            d_0 = uniform((B, 1), *self.d_warden, gen, dev)
        dist = torch.cat([d_0, d_u], dim=1)
        beta = self.beta0 * dist ** (-self.alpha) / self.noise_w          # chuẩn hóa theo sigma^2

        omega = torch.zeros(B, K + 1, L, dtype=torch.float64, device=dev)
        omega[:, 0, : self.Lw] = beta[:, :1] / self.Lw                    # Eq. (5)
        if self.Lu == 1:
            omega[:, 1:, 0] = beta[:, 1:]
        else:
            omega[:, 1:, 0] = self.kappa / (self.kappa + 1.0) * beta[:, 1:]              # Eq. (3) LoS
            omega[:, 1:, 1: self.Lu] = (beta[:, 1:] / ((self.kappa + 1.0) * (self.Lu - 1)))[..., None]
        return EpisodeGeometry(rho=rho, rho_hat=rho_hat, path_mask=self.path_mask, dist_m=dist,
                               beta=beta, omega=omega, mu_a=mu_a)

    # ---------------------------------------------------------------- blocks
    def sample_blocks(self, geo: EpisodeGeometry, n_blocks: int, gen: torch.Generator) -> BlockGains:
        dev, K, L = self.device, self.K, self.L
        B = geo.omega.shape[0]
        om = geo.omega[:, None]                                  # [B,1,K+1,L]
        sq = torch.sqrt(om)
        # Ước lượng: user LoS = sqrt(Omega) e^{j psi}, NLoS ~ CN(0, Omega); warden ~ CN(0, Omega)
        g_hat = crandn((B, n_blocks, K + 1, L), gen, dev) * sq
        psi = uniform((B, n_blocks, K), 0.0, 2 * math.pi, gen, dev)
        los = sq[:, :, 1:, 0] * torch.polar(torch.ones_like(psi), psi)
        g_hat[:, :, 1:, 0] = los
        # Sai số user ~ CN(0, nu^2 Omega)  [Eq. (6)]
        dg = crandn((B, n_blocks, K + 1, L), gen, dev) * (self.nu * sq)
        # Sai số warden: ||dg0|| <= eps_g = delta0 ||g0_hat||  [Eq. (8)]
        eps_g = self.delta0 * torch.linalg.vector_norm(g_hat[:, :, 0, :], dim=-1)   # [B,nB]
        direction = crandn((B, n_blocks, L), gen, dev) * self.path_mask[0][None, None]
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-30)
        if self.warden_err_mode == "ball":
            # đều trong quả cầu R^{2 L0}: bán kính = eps * U^{1/(2 L0)}
            r = rand((B, n_blocks), gen, dev) ** (1.0 / (2 * self.Lw))
        elif self.warden_err_mode in ("sphere", "worst"):
            r = torch.ones(B, n_blocks, dtype=torch.float64, device=dev)  # 'worst' tìm lại ở bước step
        else:
            raise ValueError(f"warden_err_mode không hợp lệ: {self.warden_err_mode}")
        dg[:, :, 0, :] = direction * (r * eps_g)[..., None]
        g_true = g_hat + dg
        return BlockGains(g_hat=g_hat, g_true=g_true, eps_g=eps_g)
