"""TD3 (Fujimoto et al., 2018) — đại diện họ DDPG/TD3 trong [Gốc-Hung, Sec. IV].

Twin critic, delayed policy update, target policy smoothing. Hung không nêu hyper-param ->
bộ khả thi theo bài TD3 gốc (configs/hung_td3.yaml). Mạng dùng chung từ code/Rl_code/networks.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as Fn

from agents.normalizer import RunningMeanStd
from networks.mlp import DeterministicActor, QNet


class ReplayBuffer:
    """Bộ đệm vòng; lưu float32 trên `store_device` (mặc định CPU/RAM)."""

    def __init__(self, obs_dim: int, act_dim: int, size: int, store_device="cpu") -> None:
        self.size, self.ptr, self.count = int(size), 0, 0
        dev = torch.device(store_device)
        self.o = torch.zeros(self.size, obs_dim, device=dev)
        self.a = torch.zeros(self.size, act_dim, device=dev)
        self.r = torch.zeros(self.size, device=dev)
        self.o2 = torch.zeros(self.size, obs_dim, device=dev)
        self.d = torch.zeros(self.size, device=dev)
        self.dev = dev

    def __len__(self) -> int:
        return self.count

    def add(self, o, a, r, o2, d) -> None:
        n = o.shape[0]
        idx = ((torch.arange(n) + self.ptr) % self.size).to(self.dev)
        self.o[idx], self.a[idx], self.r[idx] = o.to(self.dev), a.to(self.dev), r.to(self.dev)
        self.o2[idx], self.d[idx] = o2.to(self.dev), d.to(self.dev)
        self.ptr = (self.ptr + n) % self.size
        self.count = min(self.count + n, self.size)

    def sample(self, n: int, device) -> dict:
        idx = torch.randint(0, len(self), (n,), device=self.dev)
        return {k: getattr(self, k)[idx].to(device, non_blocking=True) for k in ("o", "a", "r", "o2", "d")}


class TD3:
    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device) -> None:
        c = cfg["td3"]
        self.c, self.device = c, device
        hid, act = c["actor_hidden"], c.get("activation", "relu")
        self.actor = DeterministicActor(obs_dim, act_dim, hid, act).to(device)
        self.q1 = QNet(obs_dim, act_dim, c["critic_hidden"], act).to(device)
        self.q2 = QNet(obs_dim, act_dim, c["critic_hidden"], act).to(device)
        self.actor_t = copy.deepcopy(self.actor)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for m in (self.actor_t, self.q1_t, self.q2_t):
            m.requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=float(c["lr_actor"]))
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()),
                                      lr=float(c["lr_critic"]))
        self.obs_rms = RunningMeanStd(obs_dim, device) if c.get("obs_norm", True) else None
        self.n_updates = 0
        self.act_dim = act_dim

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(self.device)
        return self.obs_rms.normalize(obs) if self.obs_rms is not None else obs.float()

    @torch.no_grad()
    def act(self, obs_raw: torch.Tensor, noise_std: float) -> torch.Tensor:
        a = self.actor(self.norm(obs_raw))
        if noise_std > 0:
            a = a + noise_std * torch.randn_like(a)
        return a.clamp(-1.0, 1.0)

    @torch.no_grad()
    def policy_action(self, obs_raw: torch.Tensor) -> torch.Tensor:
        return self.actor(self.norm(obs_raw))

    def update(self, batch: dict) -> dict:
        c = self.c
        o, a, r, o2, d = (batch[k] for k in ("o", "a", "r", "o2", "d"))
        o, o2 = self.norm(o), self.norm(o2)
        gamma, tau = float(c["gamma_disc"]), float(c["tau_polyak"])
        with torch.no_grad():
            noise = (torch.randn_like(a) * float(c["policy_noise"])).clamp(-float(c["noise_clip"]),
                                                                           float(c["noise_clip"]))
            a2 = (self.actor_t(o2) + noise).clamp(-1.0, 1.0)
            q_t = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2))
            y = r + gamma * (1.0 - d) * q_t
        lq = Fn.mse_loss(self.q1(o, a), y) + Fn.mse_loss(self.q2(o, a), y)
        self.opt_q.zero_grad(set_to_none=True)
        lq.backward()
        self.opt_q.step()
        stats = {"loss_q": lq.detach()}                 # tensor: tránh đồng bộ GPU mỗi update
        self.n_updates += 1
        if self.n_updates % int(c["policy_delay"]) == 0:
            la = -self.q1(o, self.actor(o)).mean()
            self.opt_a.zero_grad(set_to_none=True)
            la.backward()
            self.opt_a.step()
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_t), (self.q1, self.q1_t), (self.q2, self.q2_t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1.0 - tau).add_(tau * p)
            stats["loss_pi"] = la.detach()
        return stats

    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "actor_t": self.actor_t.state_dict(), "q1_t": self.q1_t.state_dict(),
                "q2_t": self.q2_t.state_dict(), "opt_a": self.opt_a.state_dict(),
                "opt_q": self.opt_q.state_dict(), "n_updates": self.n_updates,
                "obs_rms": None if self.obs_rms is None else self.obs_rms.state_dict()}

    def load_state_dict(self, d: dict, load_opt: bool = True) -> None:
        self.actor.load_state_dict(d["actor"])
        for k in ("q1", "q2", "actor_t", "q1_t", "q2_t"):
            if d.get(k) is not None:
                getattr(self, k).load_state_dict(d[k])
        if load_opt:
            for k in ("opt_a", "opt_q"):
                if d.get(k) is not None:
                    getattr(self, k).load_state_dict(d[k])
        self.n_updates = int(d.get("n_updates", 0))
        if self.obs_rms is not None and d.get("obs_rms") is not None:
            self.obs_rms.load_state_dict(d["obs_rms"])
