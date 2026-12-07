"""Các "giao diện" action/reward/observation của CÙNG một môi trường.

Môi trường vật lý là duy nhất; chỉ cách agent điều khiển và cách tính reward khác nhau
giữa agent đề xuất, baseline Hung và các ablation (xem 06_baselines.md).

Trường:
- pos_action   : pga_guided (v4, phương án E5: β_n · (đích PGA nhiều bước − t_n) + residual nhỏ)
                 | grad_guided (v3, phương án E1: bước β_n theo hướng grad R_hat + residual nhỏ)
                 | displacement (Δ, Eq. (29) bản thảo — v1/v2) | absolute (vị trí đích, kiểu Hung Eq. (17))
                 | displacement_full (Δ = Δmax·a; agent học bắt chước PGA, KHÔNG chạy PGA lúc suy luận)
                 | none (FPA)
- bf_mode      : wmmse | mmse | raw (W lấy trực tiếp từ action, kiểu Hung)
                 | mmse_residual / wmmse_residual (W = MMSE / WMMSE robust + phần dư từ action)
                 | mrt (MRT, chỉ co chi)
- use_mu_action: action có a_mu (trọng số leakage, Eq. (27))
- use_margin   : action có a_m (safety margin, Eq. (29))
- rescale      : áp rescaling chi (Corollary 1)
- reward_mode  : proposed (r = R_sum - rho_rep * rep_frac, Eq. (30))
                 | zero_if_violate (r = R_sum nếu thỏa (C1)–(C3), ngược lại 0, [Gốc-Hung, Eq. (18)])
- obs_mode     : proposed (Eq. (28), đã sửa: rho_hat + mu_a) | hung ([Gốc-Hung, Eq. (16)] chuyển sang covert)
"""
from __future__ import annotations

import copy

# v4 (tác giả duyệt E5 + E6 + E7, 2026-11-07): pos_action mặc định = pga_guided.
# v3: env.interface_overrides: {pos_action: grad_guided};  v2: {pos_action: displacement}
_PROPOSED = dict(pos_action="pga_guided", bf_mode="wmmse", use_mu_action=True, use_margin=True,
                 rescale=True, reward_mode="proposed", obs_mode="proposed")

INTERFACE_PRESETS: dict[str, dict] = {
    "proposed": _PROPOSED,
    "hung": dict(pos_action="absolute", bf_mode="raw", use_mu_action=False, use_margin=False,
                 rescale=False, reward_mode="zero_if_violate", obs_mode="hung"),
    "abl_no_rescale": {**_PROPOSED, "rescale": False},
    "abl_no_margin": {**_PROPOSED, "use_margin": False},
    "abl_mmse": {**_PROPOSED, "bf_mode": "mmse"},
    "abl_full_action": {**_PROPOSED, "bf_mode": "raw", "use_mu_action": False, "use_margin": False},
}


def resolve_interface(env_cfg: dict) -> dict:
    """Lấy preset theo env.interface rồi ghi đè bằng env.interface_overrides; FPA -> bỏ action vị trí."""
    name = env_cfg.get("interface", "proposed")
    if name not in INTERFACE_PRESETS:
        raise ValueError(f"interface '{name}' không tồn tại; chọn trong {list(INTERFACE_PRESETS)}")
    itf = copy.deepcopy(INTERFACE_PRESETS[name])
    itf.update(env_cfg.get("interface_overrides") or {})
    if env_cfg.get("antenna_mode", "ma") == "fpa":
        itf["pos_action"] = "none"
    if itf["bf_mode"] in ("raw", "mmse_residual", "wmmse_residual"):
        itf["use_mu_action"] = False
    itf["name"] = name
    return itf
