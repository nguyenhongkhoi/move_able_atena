"""Lagrangian PPO [Của tôi, Sec. 5.2–5.3]; tắt Lagrangian -> PPO thường kiểu [Gốc-Hung, Sec. III-B].

- Actor Gaussian + tanh, log-prob trên mẫu thô u (trước tanh)                 [Sec. 5.3]
- Hai critic V_r, V_c (MSE TD)                                                  [Sec. 5.3]
- A = (A^r - Lambda A^c) / (1 + Lambda), chuẩn hóa theo batch                  [Sec. 5.3]
- L^CLIP với clip eps_p                                                         [Eq. (33)]
- Dual: Lambda <- [Lambda + alpha (J_c_hat - d_c)]_+                            [Eq. (31)]
Hung-PPO: ppo.lagrangian = false -> chỉ 1 critic (V_r), Lambda ≡ 0.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from networks.mlp import GaussianActor, ValueNet

from .normalizer import RunningMeanStd


class LagPPO:
    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device) -> None:
        p, n, c = cfg["ppo"], cfg["network"], cfg.get("cmdp", {})
        self.device = device
        self.cfg = cfg
        self.lagrangian = bool(p.get("lagrangian", True))
        self.actor = GaussianActor(obs_dim, act_dim, n["actor_hidden"], n["activation"],
                                   n["log_std_init"], n.get("ortho_init", True)).to(device)
        self.vr = ValueNet(obs_dim, n["critic_hidden"], n["activation"], n.get("ortho_init", True)).to(device)
        params = list(self.actor.parameters()) + list(self.vr.parameters())
        if self.lagrangian:
            self.vc = ValueNet(obs_dim, n["critic_hidden"], n["activation"], n.get("ortho_init", True)).to(device)
            params += list(self.vc.parameters())
        else:
            self.vc = None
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

    # ------------------------------------------------------------------ tiện ích
    def set_action_bias(self, idx: int, value: float) -> None:
        """Đặt bias đầu ra của mean actor cho chiều action `idx` (phương án B: margin ban đầu ~0 dB)."""
        with torch.no_grad():
            self.actor.mean[-1].bias[idx] = float(value)

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(self.device)
        return self.obs_rms.normalize(obs) if self.obs_rms is not None else obs.float()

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

        if self.lagrangian:
            adv = (batch["adv_r"] - self.lam * batch["adv_c"]) / (1.0 + self.lam)
        else:
            adv = batch["adv_r"]
        if p.get("adv_norm", True):
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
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
        return stats

    def dual_update(self, mean_cost: float) -> float:
        """Lambda <- [Lambda + alpha (J_c - d_c)]_+   [Eq. (31)]."""
        if self.lagrangian:
            self.lam = max(0.0, self.lam + self.alpha_lam * (mean_cost - self.d_c))
        return self.lam

    # ------------------------------------------------------------------ lưu / nạp
    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "vr": self.vr.state_dict(),
                "vc": None if self.vc is None else self.vc.state_dict(),
                "opt": self.opt.state_dict(), "lam": self.lam,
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
        if self.obs_rms is not None and d.get("obs_rms") is not None:
            self.obs_rms.load_state_dict(d["obs_rms"])
        if self.ret_rms is not None and d.get("ret_rms") is not None:
            self.ret_rms.load_state_dict(d["ret_rms"])
