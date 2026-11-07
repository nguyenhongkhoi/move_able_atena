"""B7 — gs_full: ablation "KHÔNG RL" của agent đề xuất [Của tôi, Sec. 6.2 — ablation, 2026-11-07].

Dùng ĐÚNG vòng trong của agent v4 (pga_guided) nhưng thay policy RL bằng luật cố định:
    beta_n = 1      -> mỗi slot đi trọn về đích PGA (10 bước ascent 0.05 lambda, như baseline PGA)
    a_n    = 0      -> không residual
    a_mu   = 0      -> mu_w = mu_ref (Eq. (27))
    a_m    = -1     -> margin 0 dB (Eq. (29))
Beamformer: WMMSE (Eq. (24)–(26)) + rescaling chi robust (Corollary 1) do môi trường tính.
Khác PGA (B2) ở beamformer: PGA dùng MMSE (26), gs_full dùng WMMSE -> tách được phần lợi do WMMSE
với phần lợi do RL (agent − gs_full).
Trùng với policy 'gs_full' của Rl_code/diag_scripted.py (diag v4: 7.69 TB 0/10/20/30 dBm, 32 ep).
"""
from __future__ import annotations

import torch


class GSFullPolicy:
    # Cần obs/đặc trưng: môi trường tính đích PGA T^PGA trong lúc tạo state (dùng cho action pga_guided)
    needs_obs = True

    def __init__(self, cfg: dict, device) -> None:
        c = cfg.get("gs_full", {})
        self.beta = float(c.get("beta", 1.0))
        self.margin_db = float(c.get("margin_dB", 0.0))
        self.hold_slots = c.get("hold_slots")          # None = đi mọi slot; k = chỉ k slot đầu block

    def act(self, env, obs):
        assert env.itf["pos_action"] == "pga_guided", "gs_full cần interface proposed (pos_action pga_guided)"
        N = env.N
        a = torch.zeros(env.B, env.act_dim, device=env.device)
        move = self.hold_slots is None or (env.t % env.T_b) < int(self.hold_slots)
        a[:, :N] = (2.0 * self.beta - 1.0) if move else -1.0          # beta = (1 + b)/2
        i = 3 * N                                                     # bỏ qua 2N residual (= 0)
        if env.itf["use_mu_action"]:
            a[:, i] = 0.0                                             # mu_w = mu_ref
            i += 1
        if env.itf["use_margin"]:
            # m = 0.5 m_max (1 + a_m)  [Eq. (29)]  ->  a_m = 2 m / m_max - 1
            a[:, i] = 2.0 * min(self.margin_db, env.margin_max) / env.margin_max - 1.0
        return a
