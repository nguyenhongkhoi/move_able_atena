"""B4 — BSUM-PDA [Gốc-Mao, Alg. 2] gắn vào khung nhiều slot (06_baselines.md, tác giả chốt: đi dần).

- Đầu mỗi block: giải BSUM-PDA trên kênh ƯỚC LƯỢNG của block (ràng buộc covert KHÔNG robust (6) của
  Mao với h0_hat), khởi tạo vị trí = vị trí hiện tại, W = ZF giảm công suất -> vị trí đích T*.
- Mỗi slot: anten đi về T* tối đa Delta_max (môi trường chiếu + repair, tính overhead eta_mov);
  W = PDA (Alg. 1, warm start) tại vị trí mới; môi trường áp rescaling chi robust.
- antenna_mode = fpa -> FPA-PDA của Mao (không cập nhật vị trí).
"""
from __future__ import annotations

import torch

from envs.beamforming import sinr
from envs.channel import channels, field_response
from envs.positions import move_and_repair

from .pda import pda_beamformer, phi_beta, zf_covert_init
from .sca import sca_update_antenna


class BSUMPDAPolicy:
    needs_obs = False      # không đọc obs -> env bỏ qua đặc trưng gradient/đích PGA (v4)

    def __init__(self, cfg: dict, device) -> None:
        # MONET (2026-12-01): kênh ước lượng lấy từ env.est_model (AoD warden theo block, gốc tọa độ ở tâm);
        # ràng buộc covert của Mao vẫn KHÔNG robust (h0_hat), môi trường áp chi robust Cor. 2.3 như mọi baseline.
        self.monet = bool((cfg.get("monet") or {}).get("enabled", False))
        c = cfg.get("bsum", {})
        self.rho0 = float(c.get("pda_penalty_init", 0.05))
        self.kappa = float(c.get("pda_kappa", 1.1))
        self.tol = float(c.get("tol", 1e-3))
        self.S_max = int(c.get("S_max", 500))
        self.M_max = int(c.get("M_max", 30))
        self.feas_tol = float(c.get("feas_tol", 1e-4))
        self.n_dyk = int(c.get("dykstra_iters", 50))
        # mỗi slot: PDA warm start, cũng chạy tới khi khả thi (trần slot_pda_iters vòng)
        self.slot_iters = int(c.get("slot_pda_iters", 500))
        self.solver = str(c.get("solver", "cvxpy"))        # cvxpy (đúng Mao) | dykstra (nhanh)
        self.T_star = None
        self.W = None

    def reset_episode(self, env) -> None:
        self.T_star, self.W = None, None

    # -------------------------------------------------------------- kênh ước lượng (AP biết)
    def _est(self, env, T):
        if self.monet:
            e = env.est_model(T, normalize_users=True)
            return e["Hc"], e["h0"]
        b = env.block_idx
        h = channels(field_response(T, env.geo.rho_hat, env.geo.path_mask), env.blocks.g_hat[:, b])
        return h[:, 1:], h[:, 0]                                         # Hc [B,K,N], h0 [B,N]

    def _model(self, env):
        """(rho, g, mask) sao cho channels(field_response(T, rho, mask), g) = kênh ước lượng tại T.

        MONET: kênh dùng T - c (c = tâm vùng, est_model). F(T - c) = F(T) * exp(-j 2pi c^T rho) theo từng path
        -> dồn hệ số pha exp(+j 2pi c^T rho) vào g (h = F^H g), SCA của Mao dùng nguyên vẹn.
        """
        b, mask = env.block_idx, env.geo.path_mask
        if not self.monet:
            return env.geo.rho_hat, env.blocks.g_hat[:, b], mask
        e = env.est_model(env.T, normalize_users=True)
        rho = e["rho"]
        c = torch.full((env.B, 1, 2), 0.5 * env.A, dtype=torch.float64, device=env.device)
        shift = field_response(c, rho, mask)[..., 0]                    # [B,K+1,L] = mask exp(j 2pi c^T rho)
        return rho, e["g_hat"] * shift, mask

    def _rate(self, Hc, W):
        return torch.log2(1.0 + sinr(Hc, W)).sum(-1)

    def _pda(self, env, Hc, h0, W_init, S_max):
        phi, beta = phi_beta(Hc, W_init)
        return pda_beamformer(Hc, h0, W_init, phi, beta, env.p_max, env.p_th, self.rho0, self.kappa,
                              S_max, self.tol, self.feas_tol)

    def solve_block(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        """Algorithm 2 [Gốc-Mao]: lặp phi, beta (10)-(11), W (Alg. 1), t_n (29) tuần tự."""
        T = env.T.detach().clone()
        Hc, h0 = self._est(env, T)
        W = zf_covert_init(Hc, h0, env.p_max, env.p_th)
        prev = self._rate(Hc, W)
        rho, g, mask = self._model(env)
        for _ in range(self.M_max):
            W = self._pda(env, Hc, h0, W, self.S_max)
            if env.antenna_mode != "fpa":
                phi, beta = phi_beta(Hc, W)
                for n in range(env.N):
                    T = sca_update_antenna(T, n, W, phi, beta, rho, g, mask, env.p_th, env.A,
                                           env.d_min, self.n_dyk, solver=self.solver)
                Hc, h0 = self._est(env, T)
            rate = self._rate(Hc, W)
            if torch.all(rate - prev <= self.tol):
                break
            prev = rate
        return T, W

    def act(self, env, obs):
        if self.T_star is None or env.t % env.T_b == 0:                 # đầu block
            self.T_star, self.W = self.solve_block(env)
        if env.antenna_mode == "fpa":
            T_new = env.T
        else:
            T_new = move_and_repair(env.T, self.T_star, env.A, env.d_min, env.dmax, env.I_rep)[0]
        Hc, h0 = self._est(env, T_new)
        self.W = self._pda(env, Hc, h0, self.W, self.slot_iters)
        return {"T_raw": None if env.antenna_mode == "fpa" else T_new, "W_fixed": self.W}
