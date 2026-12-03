"""Lagrangian PPO [Của tôi, Sec. 5.2–5.3]; tắt Lagrangian -> PPO thường kiểu [Gốc-Hung, Sec. III-B].

- Actor Gaussian + tanh, log-prob trên mẫu thô u (trước tanh)                 [Sec. 5.3]
- Hai critic V_r, V_c (MSE TD)                                                  [Sec. 5.3]
- A = (A^r - Lambda A^c) / (1 + Lambda), chuẩn hóa theo batch                  [Sec. 5.3]
- L^CLIP với clip eps_p                                                         [Eq. (33)]
- Dual: Lambda <- [Lambda + alpha (J_c_hat - d_c)]_+                            [Eq. (31)]
- F2 (mu_robust, 2026-11-07): cmdp.lambda_bins_mu_a = [e_0, ..., e_J] -> J nhân tử Lambda_j, mỗi
  khoảng sai số góc mu_a ∈ [e_j, e_{j+1}) một nhân tử (cập nhật (31) trên các episode của khoảng đó).
  Một Lambda chung bị kéo lên bởi episode mu_a lớn và ép cả episode mu_a = 0 dùng margin lớn.
- F3 (mu_robust, 2026-11-07): thêm cmdp.lambda_bins_p_max_dBm -> lưới Lambda (mu_a × p_max), chỉ số
  ô = i_mu * J_p + i_p. Mỗi ô thỏa d_c riêng, nên vi phạm ở 30 dBm không bị slot công suất thấp che đi.
Hung-PPO: ppo.lagrangian = false -> chỉ 1 critic (V_r), Lambda ≡ 0.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import torch
import torch.nn as nn

from networks.factory import build_actor, build_critic, n_params, net_type

from .normalizer import RunningMeanStd


class LagPPO:
    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device,
                 cond_idx: tuple[int, int] | None = None) -> None:
        p, n, c = cfg["ppo"], cfg["network"], cfg.get("cmdp", {})
        if n.get("type") == "antenna_motion":
            s = cfg["system"]
            n = {**n, "motion_shape": (s["N"], s["K"], max(s["L_users"], s["L_warden"]))}
        self.device = device
        self.cfg = cfg
        self.lagrangian = bool(p.get("lagrangian", True))
        # F4 (v8): nhánh margin riêng theo (p_n, mu_n). cond_idx = env.obs_cond_idx (None -> tắt).
        # Config cũ không có khóa margin_head -> tắt, nên run v4–v7 vẫn nạp được checkpoint.
        mh = n.get("margin_head") or {}
        mh = mh if mh.get("enabled", False) and cond_idx is not None else None
        self.raw_idx = list(cond_idx) if mh else None
        # MONET (2026-11-30): network.type = mlp | vqc | hybrid | mlp_matched (networks/factory.py)
        self.actor = build_actor(obs_dim, act_dim, n, margin_head=mh,
                                 cond_idx=cond_idx if mh else None).to(device)
        self.vr = build_critic(obs_dim, n).to(device)
        params = list(self.actor.parameters()) + list(self.vr.parameters())
        if self.lagrangian:
            self.vc = build_critic(obs_dim, n).to(device)
            params += list(self.vc.parameters())
        else:
            self.vc = None
        self.net_info = {"net_type": net_type(n), "actor_params": n_params(self.actor),
                         "critic_params": n_params(self.vr),
                         "n_critics": 2 if self.vc is not None else 1}
        self.params = params
        self.lr0 = float(p["lr"])
        self.opt = torch.optim.Adam(params, lr=self.lr0, eps=float(p.get("adam_eps", 1e-5)))
        self.obs_rms = RunningMeanStd(obs_dim, device) if p.get("obs_norm", True) else None
        # Phương án E4 (v3): chuẩn hóa return cho critic V_r. v2: loss_v ~2500 (return 50–1200 do
        # p_max ∈ U[-5,30] dBm) chiếm gần hết ngân sách clip_grad_norm chung -> gradient actor bị nén.
        # V_r học trên thang chuẩn hóa; act()/values() trả về thang gốc để tính GAE.
        self.ret_rms = RunningMeanStd(1, device, clip=1e9) if p.get("value_norm", True) else None
        self.lam = float(c.get("lambda_init", 0.0)) if self.lagrangian else 0.0
        self.alpha_lam = float(c.get("alpha_lambda", 1.0))
        self.d_c = float(c.get("d_c", 0.01))
        # F2: Lambda theo khoảng mu_a (None = một Lambda chung như bản thảo)
        edges = c.get("lambda_bins_mu_a") if self.lagrangian else None
        # F3: thêm chiều p_max -> lưới Lambda (mu_a × p_max). Ràng buộc (31) lấy TB theo cả p_max ~ U[-5,30]
        # dBm: slot công suất thấp gần như không vi phạm nên "pha loãng" J_c, cho phép vi phạm nhiều ở 30 dBm.
        pedges = c.get("lambda_bins_p_max_dBm") if self.lagrangian else None
        if edges:
            self.bin_edges = torch.tensor([float(e) for e in edges], dtype=torch.float64, device=device)
            self.p_edges = (torch.tensor([float(e) for e in pedges], dtype=torch.float64, device=device)
                            if pedges else None)
            self.n_p_bins = (len(pedges) - 1) if pedges else 1
            self.lam_bins = torch.full(((len(edges) - 1) * self.n_p_bins,), self.lam,
                                       dtype=torch.float64, device=device)
        else:
            self.bin_edges, self.p_edges, self.n_p_bins, self.lam_bins = None, None, 1, None

    # ------------------------------------------------------------------ F2: Lambda theo mu_a
    @property
    def n_bins(self) -> int:
        return 0 if self.lam_bins is None else int(self.lam_bins.numel())

    @staticmethod
    def _bucket(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        inner = edges[1:-1].to(x.device, torch.float64)
        return torch.bucketize(x.to(torch.float64), inner, right=True).clamp(0, edges.numel() - 2)

    def bin_index(self, mu_a: torch.Tensor, p_max_dBm: torch.Tensor | None = None) -> torch.Tensor:
        """mu_a [B] (+ p_max_dBm [B] nếu có lưới p, F3) -> chỉ số ô [B] (long) = i_mu * J_p + i_p."""
        i_mu = self._bucket(mu_a, self.bin_edges)
        if self.p_edges is None:
            return i_mu
        if p_max_dBm is None:
            raise ValueError("cmdp.lambda_bins_p_max_dBm đã đặt -> bin_index cần p_max_dBm")
        return i_mu * self.n_p_bins + self._bucket(p_max_dBm, self.p_edges)

    def lambda_of(self, bins: torch.Tensor) -> torch.Tensor:
        """Lambda cho từng mẫu theo chỉ số khoảng."""
        return self.lam_bins.to(bins.device)[bins].float()

    # ------------------------------------------------------------------ tiện ích
    def set_action_bias(self, idx: int, value: float) -> None:
        """Đặt bias đầu ra của mean actor cho chiều action `idx` (phương án B: margin ban đầu ~0 dB)."""
        self.actor.set_bias(idx, value)

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(self.device)
        out = self.obs_rms.normalize(obs) if self.obs_rms is not None else obs.float()
        if self.raw_idx is not None and self.obs_rms is not None:
            # F4: (p_n, mu_n) giữ giá trị THÔ (đã ở thang ~[-1,1] / [0,1]) để lịch margin khởi tạo
            # u_m = b_m + w_m·mu_n không bị lệch khi thống kê chuẩn hóa thay đổi trong lúc train
            out = out.clone()
            out[..., self.raw_idx] = obs[..., self.raw_idx].float()
        return out

    def _ret_std_mean(self) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(self.ret_rms.var + self.ret_rms.eps).float()
        return std, self.ret_rms.mean.float()

    def vr_raw(self, obs_n: torch.Tensor) -> torch.Tensor:
        """V_r ở thang return gốc (bỏ chuẩn hóa nếu value_norm)."""
        v = self.vr(obs_n)
        if self.ret_rms is None:
            return v
        std, mean = self._ret_std_mean()
        return v * std + mean

    @torch.no_grad()
    def act(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs đã chuẩn hóa -> (u thô, log pi(u), V_r, V_c)."""
        d = self.actor.dist(obs_n)
        u = d.sample()
        logp = d.log_prob(u).sum(-1)
        vr = self.vr_raw(obs_n)
        vc = self.vc(obs_n) if self.vc is not None else torch.zeros_like(vr)
        return u, logp, vr, vc

    @torch.no_grad()
    def values(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vr = self.vr_raw(obs_n)
        vc = self.vc(obs_n) if self.vc is not None else torch.zeros_like(vr)
        return vr, vc

    @torch.no_grad()
    def policy_action(self, obs_raw: torch.Tensor) -> torch.Tensor:
        """Hành động tất định khi đánh giá: a = tanh(mu(s))."""
        return self.actor.deterministic(self.norm(obs_raw))

    def inference_action(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """Tạo hàm suy luận cho checkpoint đã chọn, giữ nguyên actor và optimizer dùng để train."""
        if self.net_info["net_type"] != "amplitude_mlp":
            return self.policy_action

        actor = deepcopy(self.actor).eval().requires_grad_(False)
        actor.mean[0] = actor.mean[0].freeze()

        @torch.no_grad()
        def action(obs_raw: torch.Tensor) -> torch.Tensor:
            return actor.deterministic(self.norm(obs_raw))

        return action

    def set_lr(self, frac_done: float) -> float:
        p = self.cfg["ppo"]
        final = float(p.get("lr_final_frac", 0.1))
        if p.get("lr_schedule", "linear") == "cosine":
            import math
            f = final + (1 - final) * 0.5 * (1 + math.cos(math.pi * frac_done))
        else:
            f = 1.0 - (1.0 - final) * frac_done                            # tuyến tính về 10%
        lr = self.lr0 * f
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    # ------------------------------------------------------------------ cập nhật
    def update(self, batch: dict, check_ratio: bool = False) -> dict:
        """batch: obs [M,D] (đã chuẩn hóa), u [M,A], logp [M], adv_r, adv_c, ret_r, ret_c [M]."""
        p = self.cfg["ppo"]
        clip = float(p["clip_eps"])
        vcoef = float(p.get("value_coef", 0.5))
        ecoef = float(p.get("entropy_coef", 0.0))
        M = batch["obs"].shape[0]
        n_mb = int(p.get("n_minibatches", 8))
        mb = max(1, M // n_mb)

        if self.lagrangian and self.lam_bins is not None and "bin" in batch:
            lam_s = self.lambda_of(batch["bin"])                             # F2: Lambda của từng mẫu
            adv = (batch["adv_r"] - lam_s * batch["adv_c"]) / (1.0 + lam_s)
        elif self.lagrangian:
            adv = (batch["adv_r"] - self.lam * batch["adv_c"]) / (1.0 + self.lam)
        else:
            adv = batch["adv_r"]
        if p.get("adv_norm", True):
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        if "motion_delta" in batch:
            delta = batch["motion_delta"]
            delta = (delta - delta.mean()) / (delta.std(unbiased=False) + 1e-8)
            adv = adv + float(p["motion_counterfactual_weight"]) * delta
        ret_r = batch["ret_r"]
        if self.ret_rms is not None:
            # E4: cập nhật thống kê return rồi đưa target về thang chuẩn hóa
            self.ret_rms.update(ret_r[:, None])
            std, mean = self._ret_std_mean()
            ret_r = (ret_r - mean) / std

        stats = {"loss_pi": 0.0, "loss_v": 0.0, "loss_vc": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0}
        n_upd = 0
        ratio_check = float("nan")
        for epoch in range(int(p.get("n_epochs", 10))):
            perm = torch.randperm(M, device=self.device)
            for s in range(0, M, mb):
                idx = perm[s: s + mb]
                d = self.actor.dist(batch["obs"][idx])
                logp = d.log_prob(batch["u"][idx]).sum(-1)
                ratio = torch.exp(logp - batch["logp"][idx])
                if check_ratio and epoch == 0 and s == 0:
                    # sanity check [Của tôi, Sec. 6.3]: trước update đầu, ratio ≡ 1
                    ratio_check = (ratio - 1.0).abs().max().item()
                a = adv[idx]
                l_pi = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()   # Eq. (33)
                l_v = ((self.vr(batch["obs"][idx]) - ret_r[idx]) ** 2).mean()
                if self.vc is not None:
                    l_vc = ((self.vc(batch["obs"][idx]) - batch["ret_c"][idx]) ** 2).mean()
                else:
                    l_vc = torch.zeros((), device=self.device)
                ent = d.entropy().sum(-1).mean()
                loss = l_pi + vcoef * (l_v + l_vc) - ecoef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, float(p.get("max_grad_norm", 0.5)))
                self.opt.step()
                with torch.no_grad():
                    stats["loss_pi"] += l_pi.item()
                    stats["loss_v"] += l_v.item()
                    stats["loss_vc"] += l_vc.item()
                    stats["entropy"] += ent.item()
                    stats["approx_kl"] += (batch["logp"][idx] - logp).mean().item()
                    stats["clip_frac"] += ((ratio - 1).abs() > clip).float().mean().item()
                n_upd += 1
        stats = {k: v / max(1, n_upd) for k, v in stats.items()}
        stats["ratio_check"] = ratio_check
        stats["log_std_mean"] = self.actor.log_std.mean().item()
        if self.actor.use_mhead:                                             # F4: theo dõi lịch margin
            stats["m_bias"] = self.actor.m_bias.item()
            stats["m_slope"] = self.actor.m_slope.item()
        return stats

    def dual_update(self, mean_cost: float) -> float:
        """Lambda <- [Lambda + alpha (J_c - d_c)]_+   [Eq. (31)]."""
        if self.lagrangian:
            self.lam = max(0.0, self.lam + self.alpha_lam * (mean_cost - self.d_c))
        return self.lam

    def dual_update_bins(self, cost_per_env: torch.Tensor, bins: torch.Tensor) -> float:
        """F2: Lambda_j <- [Lambda_j + alpha (J_c,j - d_c)]_+ với J_c,j = cost TB của các env thuộc khoảng j.

        cost_per_env [B] = cost trung bình theo slot của từng env; khoảng không có env nào: giữ nguyên.
        Trả về Lambda trung bình (để log cột lambda_dual).
        """
        c = cost_per_env.to(torch.float64)
        for j in range(self.n_bins):
            m = bins == j
            if bool(m.any()):
                jc = c[m].mean()
                self.lam_bins[j] = torch.clamp(self.lam_bins[j] + self.alpha_lam * (jc - self.d_c), min=0.0)
        self.lam = float(self.lam_bins.mean())
        return self.lam

    # ------------------------------------------------------------------ lưu / nạp
    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "vr": self.vr.state_dict(),
                "vc": None if self.vc is None else self.vc.state_dict(),
                "opt": self.opt.state_dict(), "lam": self.lam,
                "lam_bins": None if self.lam_bins is None else self.lam_bins.cpu().tolist(),
                "obs_rms": None if self.obs_rms is None else self.obs_rms.state_dict(),
                "ret_rms": None if self.ret_rms is None else self.ret_rms.state_dict()}

    def load_state_dict(self, d: dict, load_opt: bool = True) -> None:
        self.actor.load_state_dict(d["actor"])
        self.vr.load_state_dict(d["vr"])
        if self.vc is not None and d.get("vc") is not None:
            self.vc.load_state_dict(d["vc"])
        if load_opt and d.get("opt") is not None:
            self.opt.load_state_dict(d["opt"])
        self.lam = float(d.get("lam", 0.0))
        if self.lam_bins is not None and d.get("lam_bins") is not None:
            self.lam_bins = torch.tensor(d["lam_bins"], dtype=torch.float64, device=self.device)
        if self.obs_rms is not None and d.get("obs_rms") is not None:
            self.obs_rms.load_state_dict(d["obs_rms"])
        if self.ret_rms is not None and d.get("ret_rms") is not None:
            self.ret_rms.load_state_dict(d["ret_rms"])
