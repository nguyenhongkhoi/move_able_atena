"""Định nghĩa kịch bản thí nghiệm — 07_experiment_plan.md mục 2 (tác giả chốt 2026-11-06).

Mỗi kịch bản = các override cấu hình + danh sách sweep được ghi ra eval_sweep.csv khi đánh giá cuối.
K = 4 cố định. Sweep: p_max, N ∈ {4,6,8}, L_k = L_0 ∈ {3,5,...,15}, mu_a ∈ [0, 0.35].
"""
from __future__ import annotations

L_VALUES = (3, 5, 7, 9, 11, 13, 15)
N_VALUES = (4, 6, 8)

EXPERIMENTS: dict[str, dict] = {
    # Cấu hình mặc định: dùng cho sweep p_max, và là điểm N=6 của sweep N (L=4 thêm vào sweep L)
    "default": {"overrides": {}, "final_sweeps": ["p_max", "N", "L"]},
    "N4": {"overrides": {"system.N": 4}, "final_sweeps": ["N"]},
    "N8": {"overrides": {"system.N": 8}, "final_sweeps": ["N"]},
    **{f"L{L}": {"overrides": {"system.L_users": L, "system.L_warden": L}, "final_sweeps": ["L"]}
       for L in L_VALUES},
    # Agent robust cho sweep sai số virtual AoD (Mao Fig. 2c): mu_a ~ U[0, 0.35] khi train
    "mu_robust": {"overrides": {"csi.mu_a_train_range": [0.0, 0.35]}, "final_sweeps": ["mu_a"]},
    # Sanity check tái tạo Mao (chỉ BSUM-PDA / FPA-PDA): K=2, N=4, A=3λ, CSI hoàn hảo, không giới hạn di chuyển
    "mao_repro": {"overrides": {
        "system.K": 2, "system.N": 4, "system.region_A": 3.0, "system.delta_max": 10.0,
        "system.varsigma_m": 0.0, "csi.nu": 0.0, "csi.delta0": 0.0, "time.N_s": 1, "time.T_b": 1,
        "time.keep_positions": False, "power.p_max_eval_dBm": [-5, 0, 5, 10, 15, 20, 25, 30]},
        "final_sweeps": ["p_max"]},
}

# Kịch bản cho thuật toán có học (train lại mỗi kịch bản)
LEARNED_EXPERIMENTS = ["default", "N4", "N8", *[f"L{L}" for L in L_VALUES], "mu_robust"]
