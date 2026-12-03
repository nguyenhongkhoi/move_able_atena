"""B1 — FPA-WMMSE [Của tôi, Sec. 6.2 (i)].

Anten cố định ở lưới FPA (env.antenna_mode = fpa), beamformer = WMMSE kỳ vọng-MSE có phạt leakage
của môi trường + rescaling chi. a_mu và margin cố định; a_mu được chọn tốt nhất trên lưới bằng
seed VALIDATION (khác seed test) tại từng điểm đánh giá [Đề xuất] — để công bằng với agent vốn
tự chỉnh a_mu theo trạng thái.
"""
from __future__ import annotations

import torch

from common.console import safe_print
from evaluation import evaluate_point


class _ConstPolicy:
    needs_obs = False      # không đọc obs -> env bỏ qua đặc trưng gradient/đích PGA (v4)

    def __init__(self, a_mu: float, margin_db: float) -> None:
        self.a_mu, self.margin = float(a_mu), float(margin_db)

    def act(self, env, obs):
        B, dev = env.B, env.device
        return {"T_raw": None,
                "a_mu": torch.full((B,), self.a_mu, dtype=torch.float64, device=dev),
                "margin_db": torch.full((B,), self.margin, dtype=torch.float64, device=dev)}


class FPAWMMSEPolicy(_ConstPolicy):
    def __init__(self, cfg: dict, device) -> None:
        c = cfg.get("fpa_wmmse", {})
        super().__init__(0.0, float(c.get("margin_dB", 0.0)))
        self.grid = [float(x) for x in c.get("a_mu_grid", [-1, -0.5, 0, 0.5, 1])]
        self.chosen: dict = {}

    def tune(self, cfg: dict, point: dict, device) -> None:
        ev = cfg["eval"]
        if "qimarl_split" in ev:
            seed_val = int(ev["validation_seed_base"])
        else:
            seed_val = int(ev.get("eval_seed_base", 100000)) + int(ev.get("tune_seed_offset", 1_000_000))
        n = int(ev.get("n_tune_ep", 50))
        best_a, best_r = 0.0, -float("inf")
        for a in self.grid:
            m = evaluate_point(cfg, _ConstPolicy(a, self.margin), point["p_max_dBm"], point["mu_a"], n,
                               device, seed_base=seed_val, timing=False, do_tune=False)
            if m["R_bar"] > best_r:
                best_a, best_r = a, m["R_bar"]
        self.a_mu = best_a
        self.chosen[(point["p_max_dBm"], point["mu_a"])] = best_a
        safe_print(f"    [FPA-WMMSE] p_max={point['p_max_dBm']:g}, mu={point['mu_a']:g}: chọn a_mu={best_a:+.2f} "
                   f"(R_bar validation={best_r:.4f})")
