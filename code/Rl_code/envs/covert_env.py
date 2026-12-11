"""Môi trường vector hóa: MA-assisted multiuser covert communication với CSI không hoàn hảo.

MỘT bản duy nhất, dùng chung cho model đề xuất + mọi baseline + ablation (CLAUDE.md mục 3).
Thiết kế chi tiết: idea_structure_RL_model/02_mdp_design.md.

API (kiểu Gym, batched B instance, tensor PyTorch):
    env = CovertMAEnv(cfg, n_envs=128, device="cuda", seed=0)
    obs = env.reset(seed=None, p_max_dBm=None, mu_a=None)        # [B, obs_dim] float32
    obs, reward, cost, done, info = env.step(action)             # action [B, act_dim] ∈ [-1, 1]
    # baseline không học điều khiển trực tiếp:
    obs, reward, cost, done, info = env.step_controls(T_raw=..., W_raw=..., a_mu=..., margin_db=...)

Quy ước:
- Kênh chuẩn hóa theo sigma (h~ = h / sigma) -> noise = 1; p_max và ||W||_F^2 tính bằng W;
  leakage P_w = ||W^H h~0||^2 và p_th đều là tỉ số so với sigma^2.
- Vị trí anten theo đơn vị bước sóng lambda.
- Mọi realization ngẫu nhiên của 1 episode (hình học + path gain của MỌI block) được rút
  ngay lúc reset() từ `torch.Generator` riêng -> mọi thuật toán gặp CÙNG kênh khi cùng seed
  (common random numbers), bất kể hành động.
"""
from __future__ import annotations

import math
import time
from dataclasses import fields
from typing import Callable

import torch

from .beamforming import (gamma0, mmse_precoder, mu_from_action, mu_reference, project_power, scale_to_power,
                          sinr, wmmse)
from .channel import ChannelSampler, channels, error_covariance, field_response
from .covert import (dep_min, leakage_true, lemma1_validity_bound, p_threshold,
                     rescale_chi, robust_leakage_amp, worst_case_dg0)
from .gradient import grad_features, grad_unit_mag, pga_target
from .interfaces import resolve_interface
from .positions import fpa_grid, move_and_repair
from .robust_aod import (gamma0_aod, rescale_chi_aod, rescale_chi_aod_grid, rho_of_angles, robust_amp_aod,
                         robust_amp_aod_grid)
from .utils import crandn, rand, uniform


def _resolve_device(device) -> torch.device:
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class CovertMAEnv:
    """Xem docstring module."""

    def __init__(self, cfg: dict, n_envs: int | None = None, device=None, seed: int = 0, *,
                 sampling_device: torch.device | str | None = None) -> None:
        self.cfg = cfg
        s, tcfg, pcfg = cfg["system"], cfg["time"], cfg["power"]
        bcfg, rcfg, ccfg = cfg["beamforming"], cfg["repair"], cfg["csi"]
        ecfg = cfg.get("env", {})
        self.itf = resolve_interface(ecfg)
        self.antenna_mode = ecfg.get("antenna_mode", "ma")
        self.device = _resolve_device(device if device is not None else
                                      (cfg.get("runtime") or {}).get("device", "auto"))
        self.sampling_device = self.device if sampling_device is None else torch.device(sampling_device)
        self.B = int(n_envs if n_envs is not None else ecfg.get("n_envs", 1))

        # ---- hệ thống
        self.N, self.K = int(s["N"]), int(s["K"])
        self.sampler = ChannelSampler(cfg, self.sampling_device)
        self.L = self.sampler.L
        self.A = float(s["region_A"])
        self.d_min = float(s["d_min"])
        self.dmax = float(s["delta_max"])
        self.varsigma_m = float(s["varsigma_m"])
        # ---- thời gian
        self.N_s, self.T_b = int(tcfg["N_s"]), int(tcfg["T_b"])
        self.n_blocks = int(math.ceil(self.N_s / self.T_b))
        self.keep_positions_default = bool(tcfg.get("keep_positions", True))
        # ---- covert [Eq. (12)–(13)]
        self.tau = float(s["tau_noise"])
        self.eps_c = float(s["eps_covert"])
        self.sw2 = 10.0 ** ((float(s["warden_noise_nominal_dBm"]) - float(s["noise_dBm"])) / 10.0)
        self.p_th = p_threshold(self.tau, self.eps_c, self.sw2)
        self.lemma1_bound = lemma1_validity_bound(self.tau, self.sw2)
        self.noise_w = self.sampler.noise_w
        # ---- công suất
        self.p_train_range = tuple(float(x) for x in pcfg["p_max_train_dBm"])
        # ---- beamforming
        self.wmmse_iters = int(bcfg["wmmse_iters"])
        self.mu_log_span = float(bcfg["mu_w_log_span"])
        self.margin_max = float(bcfg["margin_max_dB"])
        self.bisection_steps = int(bcfg.get("bisection_steps", 40))
        # ---- repair
        self.I_rep = int(rcfg["I_rep"])
        self.rho_rep = float(rcfg["rho_rep"])
        # ---- sai số góc
        self.mu_a_default = float(ccfg.get("mu_a", 0.0))
        rng = ccfg.get("mu_a_train_range")
        self.mu_a_train_range = tuple(float(x) for x in rng) if rng else None
        # F3 (mu_robust, 2026-11-07): rút mu_a từ LƯỚI RỜI RẠC (= lưới đánh giá) thay vì U[range].
        # Ưu tiên hơn mu_a_train_range. Lý do: run 132252 rút U[0,0.35] nên mu_a = 0 gần như không bao giờ
        # xuất hiện đúng, và khoảng Lambda [0,0.05) gộp mu_a≈0 (không cần margin) với mu_a≈0.04 (cần >15 dB).
        vals = ccfg.get("mu_a_train_values")
        self.mu_a_train_values = (torch.tensor([float(x) for x in vals], dtype=torch.float64, device=self.sampling_device)
                                  if vals else None)
        self.mu_a_scale = float(ccfg.get("mu_a_obs_scale", 0.35))
        # F1 (mu_robust, 2026-11-07): cost CMDP
        #   relative : c_t = max(0, P_w - p_th)/p_th  (bản thảo; có thể tới ~200 -> Lambda nổ)
        #   indicator: c_t = 1{P_w > p_th}  -> E[c_t] = tỉ lệ slot vi phạm, khớp trực tiếp d_c
        self.cost_type = str(cfg.get("cmdp", {}).get("cost_type", "relative"))
        if self.cost_type not in ("relative", "indicator"):
            raise ValueError(f"cmdp.cost_type={self.cost_type} (relative | indicator)")
        self.warden_err_mode = self.sampler.warden_err_mode

        self.gen = torch.Generator(device=self.sampling_device)
        self.gen.manual_seed(int(seed))
        self.fpa_positions = fpa_grid(self.N, self.A, float(s.get("fpa_spacing", 0.5)), self.device)

        self.T: torch.Tensor | None = None
        self.t = 0
        # đo thời gian phía AP (beamforming + rescaling) khi đánh giá -> inference_time_ms
        self.timing = False
        self.last_bf_time = 0.0
        self.profile_ap = False
        self.last_obs_time = 0.0
        self.last_ap_step_time = 0.0
        self.bootstrap_cqi_mmse = bool(ecfg.get("bootstrap_cqi_mmse", True))
        self.frozen_beamformer = None
        if self.itf["bf_mode"] == "learned":
            from networks.neural_beamforming import load_frozen_beamformer

            checkpoint = ecfg.get("frozen_beamformer_checkpoint")
            if not checkpoint:
                raise ValueError("Missing frozen beamformer checkpoint")
            self.frozen_beamformer = load_frozen_beamformer(checkpoint, self.N, self.K, self.device)
        # phương án A: thêm gradient của rate ước lượng theo vị trí vào state (chỉ obs_mode proposed)
        self.obs_grad = bool(ecfg.get("obs_grad", True)) and self.itf["obs_mode"] == "proposed"
        # phương án E1 (v3): action vị trí dẫn hướng gradient; E2: deadzone di chuyển
        self.pos_residual = float(ecfg.get("pos_residual_scale", 0.25))
        self.move_deadzone = float(ecfg.get("move_deadzone", 0.1))
        # bf_mode mmse_residual: W = W_MMSE robust + rho * sqrt(p_max/(N K)) * (action) (khoi tao MMSE)
        self.bf_residual = float(ecfg.get("bf_residual_scale", 0.3))
        self._gdir: torch.Tensor | None = None      # hướng grad R_hat tại T hiện tại [B,N,2] (cache từ _obs)
        self.last_grad_time = 0.0
        # v4 (tác giả duyệt E5+E6+E7, 2026-11-07): action vị trí dẫn bởi đích PGA nhiều bước
        self.pga_iters = int(ecfg.get("pga_target_iters", 10))
        self.pga_step = float(ecfg.get("pga_target_step", 0.05))
        self.obs_target = bool(ecfg.get("obs_target", True)) and self.itf["obs_mode"] == "proposed"
        self._tpga: torch.Tensor | None = None      # đích PGA tại T hiện tại [B,N,2] (cache từ _obs)
        # True khi policy không đọc obs (baseline không học): bỏ qua gradient/đích PGA, điền 0
        self.skip_obs_features = False
        # MONET (2026-11-30): active warden + sai số AoD theo tuổi ước lượng + cận Prop. 2.2 (khối `monet`)
        mc = cfg.get("monet") or {}
        self.monet = bool(mc.get("enabled", False))
        self.data_jamming = bool(mc.get("data_jamming", False))
        self.data_jam_feedback = self.data_jamming and bool(mc.get("data_jam_feedback", True))
        self.obs_use_pilot_aod = self.monet and bool(mc.get("obs_use_pilot_aod", self.data_jam_feedback))
        if self.data_jamming and not self.monet:
            raise ValueError("monet.data_jamming cần monet.enabled=true")
        self.mon: dict | None = None
        if self.monet:
            self._monet_init(mc)
        if self.data_jamming:
            self.data_gen = torch.Generator(device=self.sampling_device)
            self.data_gen.manual_seed(int(seed) ^ 0x4A414D)
        self._dims()

    # ------------------------------------------------------------------ MONET
    def _monet_init(self, mc: dict) -> None:
        """Tham số mô hình MONET (sec_model_covertness Sec. 1.2–1.3, 2.2; kế hoạch mục 2, 5).

        Warden đứng yên và luôn jam pilot theo P_J. Kịch bản full-duplex còn jam data.
        AoD warden cố định trong episode, AP ước lượng lại đầu block.

        Ký hiệu: tau_t = (t mod T_b) + 1 (tuổi ước lượng), gamma_J = P_J beta0 d0^-alpha / sigma^2 (JNR),
            nu^2(gamma_J)     = nu0^2 (1 + gamma_J)                                   (6)
            eps_a_est(gamma_J) = min(eps_a_max, c_a / sqrt(gamma_J))                    (10)
            delta0(tau)       = min(delta0_max, c_g / sqrt(gamma_J)) + xi_g tau          (10)
            eps_rho           = L_rho eps_a_est                                          (9) (không trôi)
        """
        if self.warden_err_mode == "worst":
            raise ValueError("monet: chưa hỗ trợ csi.warden_err_mode=worst")
        for k in ("v_w", "slot_s", "heading_std"):
            if mc.get(k) not in (None, 0, 0.0):
                raise ValueError(f"monet.{k}: warden đứng yên (2026-12-01), không còn mô hình di chuyển")
        virtual_aod_mu = mc.get("virtual_aod_mu")
        if virtual_aod_mu is not None:
            virtual_aod_mu = float(virtual_aod_mu)
            if not math.isfinite(virtual_aod_mu) or virtual_aod_mu < 0:
                raise ValueError("monet.virtual_aod_mu must be finite and nonnegative")
        self.mon_cfg = {
            "P_J_dBm": None if mc.get("P_J_dBm") is None else float(mc["P_J_dBm"]),
            "P_J_train_dBm": (None if mc.get("P_J_train_dBm") is None
                              else tuple(float(x) for x in mc["P_J_train_dBm"])),
            "eps_a_max": float(mc.get("eps_a_max", 0.02)),
            "c_a": float(mc.get("c_a", 0.02)),
            "virtual_aod_mu": virtual_aod_mu,
            "delta0_max": float(mc.get("delta0_max", 0.1)),
            "c_g": float(mc.get("c_g", 0.1)),
            "xi_g": float(mc.get("xi_g", 0.0)),
            "L_rho": float(mc.get("L_rho", math.sqrt(2.0))),
            "mu_mult": float(mc.get("mu_mult", 100.0)),
            "mu_norm_iter": bool(mc.get("mu_norm_iter", True)),
            "chi_mode": str(mc.get("chi_mode", "aod")),          # aod (Prop. 2.2) | aod_grid (lưới) | gain_only
            "chi_grid": int(mc.get("chi_grid", 41)),             # số điểm lưới mỗi trục cho aod_grid
            "gamma0_mode": str(mc.get("gamma0_mode", "aod")),    # aod (Gamma0 (22)) | gain_only
            "obs_extra": bool(mc.get("obs_extra", True)),
        }
        if self.mon_cfg["chi_mode"] not in ("aod", "aod_grid", "gain_only"):
            raise ValueError("monet.chi_mode phải là aod | aod_grid | gain_only")
        if self.mon_cfg["gamma0_mode"] not in ("aod", "gain_only"):
            raise ValueError("monet.gamma0_mode phải là aod | gain_only")
        if self.mon_cfg["chi_grid"] < 3:
            raise ValueError("monet.chi_grid phải >= 3")
        if self.data_jamming:
            if float(mc.get("self_interference", 0.0)) != 0.0:
                raise ValueError("Mô hình MONET full-duplex hiện dùng khử tự nhiễu lý tưởng (0)")
            self.jam_measurement_samples = mc.get("jam_measurement_samples", 64)
            if type(self.jam_measurement_samples) is not int or self.jam_measurement_samples < 1:
                raise ValueError("monet.jam_measurement_samples phải là số nguyên dương")
            self.data_fading_corr = float(mc.get("data_fading_corr", 1.0))
            if not 0.0 <= self.data_fading_corr <= 1.0:
                raise ValueError("monet.data_fading_corr phải nằm trong [0, 1]")

    def _monet_episode(self, train: bool = False) -> None:
        """Rút AoD warden (cố định), ước lượng theo block, sai số gain theo slot (common random numbers).

        P_J: train=True và có monet.P_J_train_dBm = [lo, hi] -> mỗi instance rút P_J ~ U[lo, hi] dBm
        (tác giả 2026-12-01: phải jam lúc train thì agent mới học được cách tránh active warden);
        ngược lại dùng monet.P_J_dBm cố định (đánh giá / sweep P_J; null = không jam).
        """
        mc, B, dev, g = self.mon_cfg, self.B, self.sampling_device, self.gen
        Ns, Tb, nB, L, L0 = self.N_s, self.T_b, self.n_blocks, self.L, self.sampler.Lw
        f64 = torch.float64
        mask0 = self.geo.path_mask[0]                                         # [L]
        beta_w = self.geo.beta[:, 0]                                          # beta0 d0^-alpha / sigma^2
        if train and mc["P_J_train_dBm"] is not None:
            lo, hi = mc["P_J_train_dBm"]
            pj = lo + (hi - lo) * rand((B,), g, dev)
            p_j_w = 10.0 ** ((pj - 30.0) / 10.0)
        elif mc["P_J_dBm"] is None:
            p_j_w = torch.zeros(B, dtype=f64, device=dev)
        else:
            p_j_w = torch.full((B,), 10.0 ** ((mc["P_J_dBm"] - 30.0) / 10.0), dtype=f64, device=dev)
        gJ = p_j_w * beta_w
        inv_sq = gJ.clamp_min(1e-300).rsqrt()
        eps_a = torch.where(gJ > 0, (mc["c_a"] * inv_sq).clamp_max(mc["eps_a_max"]), mc["eps_a_max"])
        d0g = torch.where(gJ > 0, (mc["c_g"] * inv_sq).clamp_max(mc["delta0_max"]), mc["delta0_max"])
        # AoD (th, ph) thật của từng path warden: CỐ ĐỊNH trong episode (warden đứng yên)
        u = rand((B, L), g, dev)
        a0 = torch.stack([torch.arccos(1.0 - 2.0 * u), uniform((B, L), 0.0, math.pi, g, dev)], dim=-1)
        u_radius = rand((B, nB, L), g, dev)
        u_direction = rand((B, nB, L), g, dev)
        m4 = mask0[None, None, :, None]
        rho_true = (rho_of_angles(a0[:, None]) * m4).expand(B, Ns, L, 2)     # giống nhau mọi slot
        virtual_mu = mc["virtual_aod_mu"]
        if virtual_mu is None:
            r = eps_a[:, None, None] * u_radius.sqrt()
            pe = (2 * math.pi) * u_direction
            ang_hat = a0[:, None] + torch.stack([r * pe.cos(), r * pe.sin()], dim=-1)
            rho_hat = rho_of_angles(ang_hat) * m4
            eps_rho = (mc["L_rho"] * eps_a)[:, None].expand(B, Ns)
            aod_bound = {"eps_a": eps_a}
        else:
            # Reuse the same draws so changing the error model never shifts the gain RNG.
            delta_rho = virtual_mu * (2.0 * torch.stack((u_radius, u_direction), dim=-1) - 1.0)
            rho_hat = (rho_true[:, :1] + delta_rho) * m4
            eps_rho = torch.full((B, Ns), math.sqrt(2.0) * virtual_mu, dtype=f64, device=dev)
            aod_bound = {"virtual_aod_mu": torch.full_like(eps_a, virtual_mu)}
        tau = (torch.arange(Ns, device=dev) % Tb + 1).to(f64)                # [Ns]
        # sai số gain warden: ||dg0^t|| <= eps_g^t = delta0(tau_t) ||g0^_j||, đều trong quả cầu R^{2 L0}
        bidx = torch.clamp(torch.arange(Ns, device=dev) // Tb, max=nB - 1)
        g0h = self.blocks.g_hat[:, :, 0]                                      # [B,nB,L]
        g0n = torch.linalg.vector_norm(g0h, dim=-1)                           # [B,nB]
        eps_g = (d0g[:, None] + mc["xi_g"] * tau[None]) * g0n[:, bidx]        # [B,Ns]
        dirn = crandn((B, Ns, L), g, dev) * mask0[None, None]
        dirn = dirn / torch.linalg.vector_norm(dirn, dim=-1, keepdim=True).clamp_min(1e-30)
        rad = rand((B, Ns), g, dev) ** (1.0 / (2 * L0)) * eps_g
        g0_true = g0h[:, bidx] + dirn * rad[..., None]
        # user: AoD biết đúng; sai số gain nu^2(gamma_J) = nu0^2 (1 + gamma_J)
        sc = torch.sqrt(1.0 + gJ)
        gh, gt = self.blocks.g_hat, self.blocks.g_true
        gt[:, :, 1:] = gh[:, :, 1:] + (gt[:, :, 1:] - gh[:, :, 1:]) * sc[:, None, None, None]
        self.geo.rho_hat[:, 1:] = self.geo.rho[:, 1:]
        self.mon = {"rho_true": rho_true, "rho_hat": rho_hat, "eps_rho": eps_rho, "eps_g": eps_g,
                     "g0_true": g0_true, "gammaJ": gJ, "nu": self.sampler.nu * sc, "tau": tau, **aod_bound}
        if self.data_jamming:
            # Dùng nhánh RNG riêng để pilot-only và full-duplex giữ cùng mẫu kênh AP.
            self.mon["data_noise_true"], self.mon["data_noise_est"] = self.sampler.sample_data_interference(
                self.geo, p_j_w, nB, self.jam_measurement_samples, self.data_gen,
                slots_per_block=self.T_b, fading_corr=self.data_fading_corr)

    def user_noise(self, oracle: bool = False) -> float | torch.Tensor:
        """Q/sigma² thật của slot hoặc báo cáo tại đầu block hiện tại."""
        if not self.data_jamming:
            return 1.0
        if oracle:
            return self.mon["data_noise_true"][:, self.block_idx, self._slot() % self.T_b]
        return self.mon["data_noise_est"][:, self.block_idx]

    def _slot(self) -> int:
        return min(self.t, self.N_s - 1)

    def est_model(self, T: torch.Tensor | None = None, oracle: bool = False, *,
                  normalize_users: bool = False) -> dict:
        """Kênh + mô hình robust tại vị trí T cho slot hiện tại.

        oracle=False: những gì AP biết (ước lượng). oracle=True: kênh thật, sai số = 0 (PGA-oracle).
        normalize_users=True: tạo kênh user tương đương với nhiễu chuẩn hóa bằng 1.
        Bản hội nghị (monet tắt): y hệt estimates()/truth() cũ. MONET: gốc tọa độ ở tâm vùng,
        AoD warden ước lượng theo block / thật theo slot, eps_g và eps_rho theo slot.
        """
        T = self.T if T is None else T
        b, B, dev = self.block_idx, self.B, self.device
        zeros = torch.zeros(B, dtype=torch.float64, device=dev)
        if self.monet:
            s = self._slot()
            Tc = T - 0.5 * self.A
            rho = (self.geo.rho if oracle else self.geo.rho_hat).clone()
            rho[:, 0] = self.mon["rho_true"][:, s] if oracle else self.mon["rho_hat"][:, b]
            g = (self.blocks.g_true[:, b] if oracle else self.blocks.g_hat[:, b]).clone()
            if oracle:
                g[:, 0] = self.mon["g0_true"][:, s]
            eps_g = zeros if oracle else self.mon["eps_g"][:, s]
            eps_rho = zeros if oracle else self.mon["eps_rho"][:, s]
            nu = self.mon["nu"]
        else:
            Tc = T
            rho = self.geo.rho if oracle else self.geo.rho_hat
            g = self.blocks.g_true[:, b] if oracle else self.blocks.g_hat[:, b]
            eps_g = zeros if oracle else self.blocks.eps_g[:, b]
            eps_rho = zeros
            nu = self.sampler.nu
        F = field_response(Tc, rho, self.geo.path_mask)
        h = channels(F, g)
        Hc = h[:, 1:]
        H = Hc.transpose(1, 2)
        if oracle:
            Sig = torch.zeros(B, self.K, self.N, self.N, dtype=H.dtype, device=dev)
        else:
            Sig = error_covariance(F[:, 1:], self.geo.omega[:, 1:], nu)
        g0n = torch.linalg.vector_norm(g[:, 0], dim=-1)
        if self.monet and self.mon_cfg["gamma0_mode"] == "aod" and not oracle:
            G0 = gamma0_aod(h[:, 0], F[:, 0], g0n, eps_g, Tc, eps_rho)
        else:
            G0 = gamma0(h[:, 0], F[:, 0], eps_g)
        if normalize_users and self.data_jamming and (self.data_jam_feedback or oracle):
            # Chỉ chuẩn hóa các link user, giữ nguyên link warden để tính leakage.
            noise = self.user_noise(oracle)
            scale = noise.rsqrt()
            Hc = Hc * scale[..., None]
            H = Hc.transpose(1, 2)
            Sig = Sig / noise[..., None, None]
            g = torch.cat([g[:, :1], g[:, 1:] * scale[..., None]], dim=1)
        return {"F": F, "Hc": Hc, "H": H, "h0": h[:, 0], "F0": F[:, 0], "Sigma_k": Sig,
                "eps_g": eps_g, "eps_rho": eps_rho, "Tc": Tc, "g_hat": g, "g0_norm": g0n,
                "G0": G0, "mu_ref": mu_reference(H, G0), "rho": rho}

    def chi_rescale(self, W0: torch.Tensor, est: dict, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """chi theo Cor. 2.3 (MONET, chi_mode aod) hoặc Corollary 1 bản hội nghị."""
        if self.monet and self.mon_cfg["chi_mode"] == "aod_grid":
            return rescale_chi_aod_grid(W0, est["h0"], est["F0"], est["g0_norm"], est["eps_g"], est["Tc"],
                                        est["eps_rho"], self.sampler.Lw, est["rho"][:, 0, 0], p,
                                        self.mon_cfg["chi_grid"])
        if self.monet and self.mon_cfg["chi_mode"] == "aod":
            return rescale_chi_aod(W0, est["h0"], est["F0"], est["g0_norm"], est["eps_g"], est["Tc"],
                                   est["eps_rho"], self.sampler.Lw, p)
        return rescale_chi(W0, est["h0"], est["F0"], est["eps_g"], p)

    def robust_amp(self, W: torch.Tensor, est: dict) -> torch.Tensor:
        """Vế trái ràng buộc covert robust mà AP dùng (bình phương = P_bar)."""
        if self.monet and self.mon_cfg["chi_mode"] == "aod_grid":
            return robust_amp_aod_grid(W, est["h0"], est["F0"], est["g0_norm"], est["eps_g"], est["Tc"],
                                       est["eps_rho"], self.sampler.Lw, est["rho"][:, 0, 0],
                                       self.mon_cfg["chi_grid"])
        if self.monet and self.mon_cfg["chi_mode"] == "aod":
            return robust_amp_aod(W, est["h0"], est["F0"], est["g0_norm"], est["eps_g"], est["Tc"],
                                  est["eps_rho"], self.sampler.Lw)
        return robust_leakage_amp(W, est["h0"], est["F0"], est["eps_g"])

    def mu_mmse(self, est: dict, a_mu: torch.Tensor) -> torch.Tensor:
        """mu_w cho MMSE (26): mu_ref 10^{span a_mu} (× mu_mult khi MONET)."""
        m = mu_from_action(a_mu, est["mu_ref"], self.mu_log_span)
        return m * self.mon_cfg["mu_mult"] if self.monet else m

    def mu_rel(self, a_mu: torch.Tensor) -> torch.Tensor | None:
        """MONET: trọng số leakage chuẩn hóa mỗi vòng WMMSE (Remark 2.7); None = bản hội nghị."""
        if self.monet and self.mon_cfg["mu_norm_iter"]:
            return self.mon_cfg["mu_mult"] * 10.0 ** (self.mu_log_span * a_mu)
        return None

    # ------------------------------------------------------------------ kích thước
    def _dims(self) -> None:
        N, K, L = self.N, self.K, self.L
        if self.itf["obs_mode"] == "proposed":
            # 2N + 2(K+1)L (rho_hat) + 2(K+1)L (g_hat) + 2(K+1)N (h_hat) + (K+1) + K + 1 + 1 + 1
            self.obs_dim = 2 * N + 4 * (K + 1) * L + 2 * (K + 1) * N + 2 * K + 4
            if self.obs_grad:
                self.obs_dim += 3 * N                       # hướng (2N) + log độ lớn (N) của grad R_hat
            if self.obs_target:
                self.obs_dim += 2 * N + 1                   # (T_pga - T)/Δmax (2N) + mức tăng R_hat dự đoán (1)
            if self.monet and self.mon_cfg["obs_extra"]:
                self.obs_dim += 4                           # MONET: eps_rho, eps_g/||g0^||, tau/T_b, log10(1+gamma_J)
        elif self.itf["obs_mode"] == "hung":
            # h_hat_k (k=0..K) + T + p_max + mu_a
            self.obs_dim = 2 * (K + 1) * N + 2 * N + 2
        else:
            raise ValueError(self.itf["obs_mode"])
        if self.data_jam_feedback:
            self.obs_dim += K
        a = 0
        if self.itf["pos_action"] in ("grad_guided", "pga_guided"):
            a += 3 * N                                      # beta_n (N) + residual (2N)
        elif self.itf["pos_action"] != "none":
            a += 2 * N
        if self.itf["bf_mode"] in ("raw", "mmse_residual", "wmmse_residual"):
            a += 2 * N * K
        if self.itf["use_mu_action"]:
            a += 1
        if self.itf["use_margin"]:
            a += 1
        self.act_dim = a
        # F4 (v8): vị trí (p_n, mu_n) trong state cho nhánh margin riêng của actor.
        # Chỉ có khi obs proposed + có action margin (agent đề xuất, kể cả bản FPA); Hung -> None.
        if self.itf["obs_mode"] == "proposed" and self.itf["use_margin"]:
            i_p = 2 * N + 4 * (K + 1) * L + 2 * (K + 1) * N + 2 * K + 2
            self.obs_cond_idx = (i_p, i_p + 1)
        else:
            self.obs_cond_idx = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, p_max_dBm: float | None = None,
              mu_a: float | None = None, keep_positions: bool | None = None) -> torch.Tensor:
        """Bắt đầu episode mới.

        - seed: đặt lại generator (dùng khi đánh giá để mọi thuật toán gặp cùng kênh).
        - p_max_dBm: None -> rút U[p_train_range] mỗi instance (lúc train) [Của tôi, Sec. 5.2].
        - mu_a: None -> rút U[mu_a_train_range] nếu có (agent robust), ngược lại csi.mu_a.
        - keep_positions: None -> time.keep_positions. Episode đầu luôn từ lưới FPA
          (tác giả chốt); các episode sau giữ vị trí cuối episode trước.
        """
        B, dev = self.B, self.sampling_device
        if seed is not None:
            self.gen.manual_seed(int(seed))
            if self.data_jamming:
                self.data_gen.manual_seed(int(seed) ^ 0x4A414D)
        if p_max_dBm is None:
            lo, hi = self.p_train_range
            p_dbm = lo + (hi - lo) * torch.rand(B, generator=self.gen, device=dev, dtype=torch.float64)
        else:
            p_dbm = torch.full((B,), float(p_max_dBm), dtype=torch.float64, device=dev)
        if mu_a is None and self.mu_a_train_values is not None:
            # F3: mỗi instance một giá trị mu_a lấy đều từ lưới
            idx = torch.randint(0, int(self.mu_a_train_values.numel()), (B,), generator=self.gen, device=dev)
            mu = self.mu_a_train_values[idx]
        elif mu_a is None and self.mu_a_train_range is not None:
            lo, hi = self.mu_a_train_range
            mu = lo + (hi - lo) * torch.rand(B, generator=self.gen, device=dev, dtype=torch.float64)
        else:
            mu = torch.full((B,), float(self.mu_a_default if mu_a is None else mu_a),
                            dtype=torch.float64, device=dev)
        self.p_max_dBm = p_dbm
        # Công suất phát theo W. Kênh đã chia cho sigma nên SINR = |h~^H w|^2 / (... + 1):
        # KHÔNG chia p_max cho sigma^2 lần nữa.
        self.p_max = 10.0 ** ((p_dbm - 30.0) / 10.0)
        self.geo = self.sampler.sample_geometry(B, self.gen, mu)
        self.blocks = self.sampler.sample_blocks(self.geo, self.n_blocks, self.gen)
        if self.monet:
            # train (p_max_dBm = None): P_J rút đều theo dBm mỗi instance để agent học với mọi mức jam
            self._monet_episode(train=p_max_dBm is None)

        if self.sampling_device != self.device:
            self.p_max_dBm = self.p_max_dBm.to(self.device)
            self.p_max = self.p_max.to(self.device)
            for samples in (self.geo, self.blocks):
                for field in fields(samples):
                    value = getattr(samples, field.name)
                    setattr(samples, field.name, value.to(self.device))
            if self.mon is not None:
                self.mon = {key: value.to(self.device) for key, value in self.mon.items()}

        keep =self.keep_positions_default if keep_positions is None else keep_positions
        if (self.T is None or not keep or self.antenna_mode == "fpa" or self.T.shape[0] != B):
            self.T = self.fpa_positions[None].expand(B, -1, -1).clone()
        self.t = 0
        if self.bootstrap_cqi_mmse:
            # CQI ban đầu dùng SINR ước lượng của MMSE (mu_ref) sau khi co tại T^0.
            est = self.est_model(normalize_users=True)
            a0 = torch.zeros(B, dtype=torch.float64, device=self.device)
            W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], self.mu_mmse(est, a0), self.p_max)
            W, _ = self.chi_rescale(W0, est, torch.full_like(self.p_max, self.p_th))
            self.W_prev = W
            self.cqi = sinr(est["Hc"], W)
        else:
            self.W_prev = torch.zeros(B, self.N, self.K, dtype=torch.complex128, device=self.device)
            self.cqi = torch.zeros(B, self.K, dtype=torch.float64, device=self.device)
        return self._obs()

    # ------------------------------------------------------------------ kênh
    @property
    def block_idx(self) -> int:
        return min(self.t // self.T_b, self.n_blocks - 1)

    def estimates(self, T: torch.Tensor | None = None) -> dict:
        """Mọi thứ AP biết tại vị trí T (mặc định vị trí hiện tại) cho block hiện tại."""
        return self.est_model(T, oracle=False)

    def truth(self, T: torch.Tensor | None = None) -> dict:
        """Kênh thật (chỉ simulator / PGA-oracle được dùng)."""
        if self.monet:
            e = self.est_model(T, oracle=True)
            return {"F": e["F"], "Hc": e["Hc"], "H": e["H"], "h0": e["h0"], "F0": e["F0"], "g": e["g_hat"]}
        T = self.T if T is None else T
        b = self.block_idx
        g = self.blocks.g_true[:, b]
        F = field_response(T, self.geo.rho, self.geo.path_mask)
        h = channels(F, g)
        return {"F": F, "Hc": h[:, 1:], "H": h[:, 1:].transpose(1, 2), "h0": h[:, 0],
                "F0": F[:, 0], "g": g}

    # ------------------------------------------------------------------ action -> điều khiển
    def action_to_controls(self, action: torch.Tensor) -> dict:
        a = action.to(device=self.device, dtype=torch.float64).clamp(-1.0, 1.0)
        B, N, K = self.B, self.N, self.K
        out: dict = {"T_raw": None, "W_raw": None, "a_mu": None, "margin_db": None}
        if self.itf["bf_mode"] in ("mmse_residual", "wmmse_residual"):
            out["W_res"] = None
        i = 0
        pa = self.itf["pos_action"]
        if pa == "pga_guided":
            # Phương án E5 (v4, sửa Eq. (29)):
            #   Δ_n = β_n · (t_n^PGA - t_n) + c · Δmax · a_n,   β_n = (1 + b_n)/2 ∈ [0,1]
            #   t^PGA: đích leo dốc G bước nhỏ (giống hệt baseline PGA) tính từ thông tin AP có.
            #   β = 1 -> đúng nước đi PGA; β = 0 -> đứng yên (cùng deadzone E2).
            beta = 0.5 * (1.0 + a[:, i: i + N])[..., None]                     # [B,N,1]
            res = a[:, i + N: i + 3 * N].reshape(B, N, 2)
            i += 3 * N
            tgt = self._tpga if self._tpga is not None else \
                pga_target(self, self.T, self.pga_iters, self.pga_step)["T_target"]
            d = beta * (tgt - self.T) + self.pos_residual * self.dmax * res
            out["T_raw"] = self.T + self._deadzone(d)
        elif pa == "grad_guided":
            # Phương án E1 (v3, sửa Eq. (29)):
            #   Δ_n = Δmax · ( β_n · ĝ_n + c · a_n ),  β_n = (1 + b_n)/2 ∈ [0,1]
            #   ĝ_n: hướng đơn vị của grad_{t_n} R_hat (đã có trong state, phương án A)
            #   -> agent học KHI NÀO / ĐI BAO XA theo hướng tăng rate, residual c·a_n để sửa hướng.
            beta = 0.5 * (1.0 + a[:, i: i + N])[..., None]                     # [B,N,1]
            res = a[:, i + N: i + 3 * N].reshape(B, N, 2)
            i += 3 * N
            gdir = self._gdir if self._gdir is not None else grad_unit_mag(self, self.T)[0]
            d = self.dmax * (beta * gdir + self.pos_residual * res)
            out["T_raw"] = self.T + self._deadzone(d)
        elif pa != "none":
            a_pos = a[:, i: i + 2 * N].reshape(B, N, 2)
            i += 2 * N
            if pa == "displacement":
                d = self.dmax / math.sqrt(2.0) * a_pos                         # Eq. (29)
                out["T_raw"] = self.T + self._deadzone(d)
            elif pa == "displacement_full":
                # BC (2026-11-07): Δ = Δmax · a (mỗi trục ±Δmax), môi trường chiếu ||Δ_n|| <= Δmax trong
                # move_and_repair -> nhãn của thầy a = (T_PGA - T)/Δmax nằm đúng trong [-1, 1].
                # KHÔNG tính đích PGA lúc ra quyết định (chỉ thầy dùng khi tạo nhãn).
                d = self.dmax * a_pos
                out["T_raw"] = self.T + self._deadzone(d)
            elif pa == "absolute":
                out["T_raw"] = 0.5 * (a_pos + 1.0) * self.A                     # [Gốc-Hung, Eq. (17)]
            else:
                raise ValueError(pa)
        if self.itf["bf_mode"] == "raw":
            aw = a[:, i: i + 2 * N * K].reshape(B, N, K, 2)
            i += 2 * N * K
            # [bộ khả thi] W = sqrt(p_max/(N K)) (Re + j Im), sau đó chiếu vào (C1)
            scale = torch.sqrt(self.p_max / (N * K))[:, None, None]
            out["W_raw"] = torch.complex(aw[..., 0], aw[..., 1]) * scale
        elif self.itf["bf_mode"] in ("mmse_residual", "wmmse_residual"):
            aw = a[:, i: i + 2 * N * K].reshape(B, N, K, 2)
            i += 2 * N * K
            # phan du quanh nghiem MMSE robust; action = 0 -> dung W_MMSE (cung thang do voi raw)
            scale = self.bf_residual * torch.sqrt(self.p_max / (N * K))[:, None, None]
            out["W_res"] = torch.complex(aw[..., 0], aw[..., 1]) * scale
        if self.itf["use_mu_action"]:
            out["a_mu"] = a[:, i]
            i += 1
        if self.itf["use_margin"]:
            out["margin_db"] = 0.5 * self.margin_max * (1.0 + a[:, i])            # Eq. (29)
            i += 1
        assert i == self.act_dim, (i, self.act_dim)
        return out

    def _deadzone(self, d: torch.Tensor) -> torch.Tensor:
        """Phương án E2 (v3): anten có ||Δ_n|| < δ·Δmax đứng yên (Δ_n = 0) -> không tốn overhead.

        Chỉ áp cho action của agent (displacement / grad_guided); baseline gọi step_controls trực tiếp.
        """
        if self.move_deadzone <= 0.0:
            return d
        n = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
        return torch.where(n < self.move_deadzone * self.dmax, torch.zeros_like(d), d)

    def step(self, action: torch.Tensor):
        if not self.profile_ap:
            return self.step_controls(**self.action_to_controls(action))
        self._sync()
        start = time.perf_counter()
        controls = self.action_to_controls(action)
        self._sync()
        decode_time = time.perf_counter() - start
        result = self.step_controls(**controls)
        self.last_ap_step_time += decode_time
        return result

    # ------------------------------------------------------------------ một slot
    def _true_slot_sinr_and_leakage(self, positions: torch.Tensor, W: torch.Tensor, est: dict):
        tr = self.truth(positions)
        h0_true = tr["h0"]
        if self.warden_err_mode == "worst":
            dg = worst_case_dg0(W, est["g_hat"][:, 0], tr["F0"], est["eps_g"], self.geo.path_mask[0])
            h0_true = torch.einsum("bln,bl->bn", tr["F0"].conj(), est["g_hat"][:, 0] + dg)
        noise = self.user_noise(oracle=True)
        return sinr(tr["Hc"], W, noise=noise), leakage_true(W, h0_true), tr["Hc"], noise

    def step_controls(self, T_raw: torch.Tensor | None = None, W_raw: torch.Tensor | None = None,
                      a_mu: torch.Tensor | None = None, margin_db: torch.Tensor | None = None,
                      rescale: bool | None = None, bf_mode: str | None = None,
                      W_fixed: torch.Tensor | None = None, W_res: torch.Tensor | None = None,
                      beamformer: Callable[[dict], torch.Tensor] | None = None):
        """Thực hiện một slot với điều khiển tường minh.

        - T_raw: vị trí thô mong muốn [B,N,2] (None = giữ nguyên); luôn đi qua chiếu + Δmax + repair.
        - W_raw: beamformer từ action (bf_mode raw) -> chỉ chiếu (C1).
        - W_fixed: beamformer do baseline tự tính (vd PDA) -> chiếu (C1).
        - beamformer: tính W từ kênh ước lượng tại vị trí đã chiếu, dùng lại cùng mô hình kênh cho chi.
        - a_mu: [-1,1] -> mu_w (mặc định 0 -> mu_ref); margin_db: [0, m_max] (mặc định 0).
        - rescale: None -> theo interface.
        """
        assert self.t < self.N_s, "Episode đã kết thúc, gọi reset()"
        if self.profile_ap:
            self._sync()
            ap_start = time.perf_counter()
        B, dev = self.B, self.device
        T_prev = self.T
        # 1) Vị trí: chiếu vào M, Δmax, repair [Của tôi, Sec. 5.2]
        if T_raw is None or self.antenna_mode == "fpa":
            T_new, rep = T_prev, torch.zeros(B, dtype=torch.float64, device=dev)
        else:
            T_new, rep = move_and_repair(T_prev, T_raw.to(torch.float64), self.A, self.d_min,
                                         self.dmax, self.I_rep)
        disp = torch.linalg.vector_norm(T_new - T_prev, dim=-1).amax(-1)
        eta = 1.0 - self.varsigma_m * disp / self.dmax                      # Eq. (10)

        # 2) Beamformer trên kênh ước lượng
        if self.timing:
            self._sync()
            t_bf0 = time.perf_counter()
        est = self.est_model(T_new, normalize_users=True)
        a_mu_t = torch.zeros(B, dtype=torch.float64, device=dev) if a_mu is None else a_mu.to(torch.float64)
        mu_w = self.mu_mmse(est, a_mu_t)
        mode = bf_mode or self.itf["bf_mode"]
        if W_fixed is not None:
            W0 = project_power(W_fixed.to(torch.complex128), self.p_max)
        elif W_raw is not None:
            W0 = project_power(W_raw.to(torch.complex128), self.p_max)
        elif beamformer is not None:
            W0 = project_power(beamformer(est).to(torch.complex128), self.p_max)
        elif mode == "learned" and self.frozen_beamformer is not None:
            W0 = project_power(self.frozen_beamformer(self, est), self.p_max)
        elif mode == "wmmse":
            W0 = wmmse(est["H"], est["Sigma_k"], est["G0"], mu_w, self.p_max,
                       self.wmmse_iters, self.bisection_steps, mu_rel=self.mu_rel(a_mu_t))
        elif mode == "mmse":
            W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], mu_w, self.p_max)
        elif mode == "mmse_residual":
            # PPO/TD3 [Hung] khoi tao MMSE: W = W_MMSE robust (phat Gamma0) + phan du hoc duoc
            W0 = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], mu_w, self.p_max)
            if W_res is not None:
                W0 = project_power(W0 + W_res.to(torch.complex128), self.p_max)
        elif mode == "wmmse_residual":
            # PPO/TD3 [Hung] khoi tao WMMSE: W = W_WMMSE robust (cung so vong nhu PGA) + phan du hoc duoc
            W0 = wmmse(est["H"], est["Sigma_k"], est["G0"], mu_w, self.p_max,
                       self.wmmse_iters, self.bisection_steps, mu_rel=self.mu_rel(a_mu_t))
            if W_res is not None:
                W0 = project_power(W0 + W_res.to(torch.complex128), self.p_max)
        elif mode == "mrt":
            # MRT tren kenh uoc luong, khong ne warden, khong xu ly nhieu; chi dua vao co chi
            W0 = scale_to_power(est["H"].clone(), self.p_max)
        else:
            raise ValueError(f"bf_mode={mode} cần W_raw/W_fixed")

        # 3) Rescaling chi với p_th^eff = p_th 10^{-m/10} [Eq. (17), (29)]
        m_db = torch.zeros(B, dtype=torch.float64, device=dev) if margin_db is None else margin_db.to(torch.float64)
        p_eff = self.p_th * 10.0 ** (-m_db / 10.0)
        do_rescale = self.itf["rescale"] if rescale is None else rescale
        if do_rescale:
            W, chi = self.chi_rescale(W0, est, p_eff)
        else:
            W, chi = W0, torch.ones(B, dtype=torch.float64, device=dev)
        if self.timing:
            self._sync()
            self.last_bf_time = time.perf_counter() - t_bf0
        if self.profile_ap:
            self._sync()
            self.last_ap_step_time = time.perf_counter() - ap_start

        # 4) Đánh giá trên kênh THẬT [Eq. (9)–(11)]
        gam, P_true, _, _ = self._true_slot_sinr_and_leakage(T_new, W, est)
        rate = torch.log2(1.0 + gam).sum(-1)
        R_sum = eta * rate
        P_bar = self.robust_amp(W, est) ** 2
        c3_ok = P_bar <= self.p_th * (1.0 + 1e-6)

        # 5) Reward / cost [Eq. (30)] hoặc [Gốc-Hung, Eq. (18)]
        if self.itf["reward_mode"] == "proposed":
            reward = R_sum - self.rho_rep * rep
        elif self.itf["reward_mode"] == "zero_if_violate":
            reward = torch.where(c3_ok, R_sum, torch.zeros_like(R_sum))
        else:
            raise ValueError(self.itf["reward_mode"])
        viol = P_true > self.p_th * (1 + 1e-9)
        if self.cost_type == "indicator":
            cost = viol.to(P_true.dtype)                                    # F1: 1{P_w > p_th}
        else:
            cost = torch.relu(P_true - self.p_th) / self.p_th

        dep = dep_min(P_true, self.tau, self.sw2)
        dep_valid = P_true <= self.lemma1_bound
        info = {
            # R_sum_covert: rate chỉ được tính ở slot thỏa covert thật (P_w^true <= p_th) —
            # metric chính khi so sánh (eval.rate_metric = covert), xem DEVIATIONS.
            "R_sum": R_sum, "R_sum_covert": torch.where(viol, torch.zeros_like(R_sum), R_sum),
            "sum_rate": rate, "eta_mov": eta, "rep_frac": rep,
            # dung sai 1e-9 tương đối: chỉ để bỏ qua sai số làm tròn khi (C3) chặt
            "P_w_true": P_true, "P_w_bar": P_bar, "chi": chi, "viol": viol,
            "dep": dep, "dep_valid": dep_valid, "c3_ok_est": c3_ok,
            "mu_w_log10_rel": torch.log10((mu_w / est["mu_ref"]).clamp_min(1e-300)),
            "margin_dB": m_db, "p_max_dBm": self.p_max_dBm, "mu_a": self.geo.mu_a,
            "disp_max": disp,
        }
        if self.monet:
            info["eps_rho"] = est["eps_rho"]
            info["gammaJ"] = self.mon["gammaJ"]
        if self.data_jamming:
            info["data_noise_est"] = self.user_noise()
            info["data_noise_true"] = self.user_noise(oracle=True)

        # 6) Cập nhật trạng thái
        self.T = T_new
        self.W_prev = W
        self.cqi = sinr(est["Hc"], W)              # CQI = SINR ƯỚC LƯỢNG (tác giả chốt)
        self.t += 1
        info["block_end"] = (self.t % self.T_b == 0) or (self.t == self.N_s)
        done = self.t >= self.N_s
        obs = self._obs()
        if self.timing:
            # gradient (state + hướng action) là một phần quyết định của AP -> tính vào inference_time_ms
            self.last_bf_time += self.last_grad_time
        return obs, reward.float(), cost.float(), done, info

    # ------------------------------------------------------------------ observation
    def _obs(self) -> torch.Tensor:
        """Observation tại đầu slot kế tiếp (02_mdp_design.md mục 5)."""
        if self.profile_ap:
            self._sync()
            obs_start = time.perf_counter()
        B = self.B
        est = self.estimates()                                   # block hiện tại, vị trí T^{t-1}
        sqb = torch.sqrt(self.geo.beta).clamp_min(1e-300)        # [B,K+1]
        h_n = torch.cat([est["h0"][:, None], est["Hc"]], dim=1) / sqb[..., None]   # [B,K+1,N]
        T_n = (self.T / self.A).reshape(B, -1)
        p_n = ((self.p_max_dBm - 12.5) / 17.5)[:, None]
        mu_n = (self.geo.mu_a / self.mu_a_scale)[:, None]
        if self.itf["obs_mode"] == "hung":
            parts = [T_n, h_n.real.reshape(B, -1), h_n.imag.reshape(B, -1), p_n, mu_n]
        else:
            g_n = est["g_hat"] / sqb[..., None]                              # [B,K+1,L]
            logb = (10.0 * torch.log10(self.geo.beta.clamp_min(1e-300)) / 20.0)
            cqi_db = (10.0 * torch.log10(self.cqi.clamp_min(1e-3))).clamp(-30.0, 60.0) / 20.0
            age = torch.full((B, 1), (self.t % self.T_b) / self.T_b, dtype=torch.float64, device=self.device)
            rho = est["rho"] if self.obs_use_pilot_aod else self.geo.rho_hat
            parts = [T_n, rho.reshape(B, -1),
                     g_n.real.reshape(B, -1), g_n.imag.reshape(B, -1),
                     h_n.real.reshape(B, -1), h_n.imag.reshape(B, -1),
                     logb, cqi_db, age, p_n, mu_n]
            if self.obs_cond_idx is not None:                # F4: kiểm vị trí (p_n, mu_n) khớp _dims()
                assert sum(x.shape[-1] for x in parts[:-2]) == self.obs_cond_idx[0]
        # gradient / đích PGA tính MỘT lần/slot, dùng chung cho state (A, E7) và action vị trí (E1, E5)
        ma = self.antenna_mode != "fpa" and not self.skip_obs_features
        need_dir = self.itf["pos_action"] == "grad_guided" and ma
        need_tgt = (self.itf["pos_action"] == "pga_guided" or self.obs_target) and ma
        um, pt = None, None
        self.last_grad_time = 0.0
        if need_dir or need_tgt or (self.obs_grad and ma):
            if self.timing:
                self._sync()
                t_g0 = time.perf_counter()
            if need_tgt:
                pt = pga_target(self, self.T, self.pga_iters, self.pga_step)
                um = (pt["unit0"], pt["mag0"])                  # gradient tại T = bước 0 của ascent
            else:
                um = grad_unit_mag(self, self.T)
            if self.timing:
                self._sync()
                self.last_grad_time = time.perf_counter() - t_g0
        self._gdir = um[0] if (um is not None and need_dir) else None
        self._tpga = pt["T_target"] if (pt is not None and self.itf["pos_action"] == "pga_guided") else None
        if self.itf["obs_mode"] != "hung" and self.obs_grad:
            if um is None:                                      # FPA hoặc skip_obs_features
                parts.append(torch.zeros(B, 3 * self.N, dtype=torch.float64, device=self.device))
            else:
                parts.append(grad_features(self, self.T, um))
        if self.obs_target:
            if pt is None:                                      # FPA: không có đích
                parts.append(torch.zeros(B, 2 * self.N + 1, dtype=torch.float64, device=self.device))
            else:
                gain = pt["rate_tgt"] - pt["rate0"]
                parts += [((pt["T_target"] - self.T) / self.dmax).reshape(B, -1),
                          (torch.sign(gain) * torch.log1p(gain.abs()))[:, None]]
        if self.monet and self.mon_cfg["obs_extra"] and self.itf["obs_mode"] != "hung":
            s = self._slot()
            parts.append(torch.stack([
                est["eps_rho"] / 0.1,
                est["eps_g"] / est["g0_norm"].clamp_min(1e-300),
                torch.full((B,), float(self.mon["tau"][s]) / self.T_b, dtype=torch.float64, device=self.device),
                torch.log10(1.0 + self.mon["gammaJ"]) / 2.0], dim=-1))
        if self.data_jam_feedback:
            parts.append(self.user_noise().log())
        obs = torch.cat(parts, dim=-1).float()
        assert obs.shape[-1] == self.obs_dim, (obs.shape, self.obs_dim)
        if self.profile_ap:
            self._sync()
            self.last_obs_time = time.perf_counter() - obs_start
        return obs

    # ------------------------------------------------------------------ tiện ích
    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def state_dict(self) -> dict:
        """Trạng thái cần lưu để --resume giữ đúng vị trí anten và generator."""
        state = {"T": None if self.T is None else self.T.cpu(), "gen": self.gen.get_state()}
        if self.data_jamming:
            state["data_gen"] = self.data_gen.get_state()
        return state

    def load_state_dict(self, d: dict) -> None:
        if d.get("T") is not None:
            self.T = d["T"].to(self.device)
        if d.get("gen") is not None:
            self.gen.set_state(d["gen"].cpu())
        if self.data_jamming and d.get("data_gen") is not None:
            self.data_gen.set_state(d["data_gen"].cpu())
