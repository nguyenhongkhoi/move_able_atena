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
    # F1+F2 (2026-11-07, sau run 035413 quá bảo thủ: 1 Lambda chung -> 144, margin 18.7 dB cả khi mu_a = 0):
    #   cost chỉ báo 1{P_w > p_th}, Lambda riêng cho 4 khoảng mu_a, margin tới 30 dB (diag: mu_a 0.1 cần ~20 dB),
    #   margin ban đầu 15 dB (bias 0).
    # F3 (2026-11-07, sau run 132252: margin 14 dB cả khi mu_a = 0, viol 24–64% @30 dBm, Lambda chưa hội tụ):
    #   mu_a train lấy từ LƯỚI đánh giá {0, 0.05, ..., 0.35}; Lambda riêng cho từng ô (mu_a × p_max)
    #   = 8 × 4 = 32 nhân tử; (F3 dùng margin đầu ~22.5 dB, F4 thay bằng lịch theo mu_a); eval lúc train ở 30 dBm với mu_a {0, .1, .2, .35}, best_model
    #   chỉ được chọn khi viol <= 1% ở MỌI điểm.
    "mu_robust": {"overrides": {
        "csi.mu_a_train_range": [0.0, 0.35],
        "csi.mu_a_train_values": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
        "cmdp.cost_type": "indicator",
        "cmdp.lambda_bins_mu_a": [0.0, 0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325, 0.375],
        "cmdp.lambda_bins_p_max_dBm": [-100.0, 10.0, 20.0, 25.0, 100.0],
        "beamforming.margin_max_dB": 30.0,
        # F4 (v8): bỏ margin đầu 22.5 dB của F3 (run 214939: margin ~20 dB cả khi mu_a = 0, R_bar 0.86);
        # nay dùng nhánh margin riêng + lịch khởi tạo theo mu_a (network.margin_head, default.yaml).
        # margin_max 30 dB -> với b_m = -2.0, w_m = 8.2: ~0.2 / 4.8 / 20 / 28.6 dB @mu_a 0 / .05 / .1 / .15
        "network.margin_bias_init": -2.0,
        "eval.eval_p_max_during_train_dBm": [30],
        "eval.eval_mu_a_during_train": [0.0, 0.10, 0.20, 0.35],
        "eval.viol_aggregate": "max"},
        "final_sweeps": ["mu_a"]},
    # Sanity check tái tạo Mao (chỉ BSUM-PDA / FPA-PDA): K=2, N=4, A=3λ, CSI hoàn hảo, không giới hạn di chuyển
    "mao_repro": {"overrides": {
        "system.K": 2, "system.N": 4, "system.region_A": 3.0, "system.delta_max": 10.0,
        "system.varsigma_m": 0.0, "csi.nu": 0.0, "csi.delta0": 0.0, "time.N_s": 1, "time.T_b": 1,
        "time.keep_positions": False, "power.p_max_eval_dBm": [-5, 0, 5, 10, 15, 20, 25, 30]},
        "final_sweeps": ["p_max"]},
}

# MONET (2026-11-30, kế hoạch mục 5): active warden (đứng yên, chỉ jam pha training — chốt 2026-12-01)
# + sai số AoD ước lượng; N = 6, K = 3, L0 = 1 (N >= K + 3 L0), L_k = 4, eps_a = 0.02 rad, nu0^2 = 0.01,
# delta0 = 0.1, mu_mult = 100. Action 3N + 1 (bỏ margin: chi theo Prop. 2.2 bảo đảm covert theo cấu trúc).
# Sweep: H4 p_max, H1/H2 eps_a, H5 P_J (H6 v_w đã bỏ).
MONET_OVERRIDES = {
    "monet.enabled": True,
    "system.K": 3, "system.L_users": 4, "system.L_warden": 1,
    "csi.mu_a": 0.0,
    "env.interface_overrides.use_margin": False,
    "power.p_max_eval_dBm": [-5, 0, 5, 10, 15, 20, 25, 30],
    "eval.eval_p_max_during_train_dBm": [0, 10, 20, 30],
}
EXPERIMENTS["monet"] = {"overrides": dict(MONET_OVERRIDES), "final_sweeps": ["p_max", "eps_a", "P_J"]}
# chỉ sweep p_max (nhanh, dùng cho train agent / thử nhanh baseline)
EXPERIMENTS["monet_pmax"] = {"overrides": dict(MONET_OVERRIDES), "final_sweeps": ["p_max"]}
MONET_FD_SWEEPS = ["p_max", "N", "eps_a", "P_J"]
MONET_FD_CONTROL = {**MONET_OVERRIDES, "monet.obs_use_pilot_aod": True, "eval.validation_seed_base": 200000}
EXPERIMENTS["monet_fd"] = {
    "overrides": {**MONET_FD_CONTROL, "monet.data_jamming": True,
                  "runtime.results_root": "results_monet_fd"},
    "final_sweeps": MONET_FD_SWEEPS,
}
EXPERIMENTS["monet_fd_pilot_control"] = {
    "overrides": {**MONET_FD_CONTROL, "monet.data_jamming": False,
                  "runtime.results_root": "results_monet_fd_pilot_control"},
    "final_sweeps": MONET_FD_SWEEPS,
}
# cấu hình bản hội nghị (K = 4, L0 = 4: vùng bị chặn công suất của Prop. 2.5) — 1 điểm đối chiếu trong B1
EXPERIMENTS["monet_conf"] = {"overrides": {**MONET_OVERRIDES, "system.K": 4, "system.L_warden": 4},
                             "final_sweeps": ["p_max"]}

# Kịch bản cho thuật toán có học (train lại mỗi kịch bản)
LEARNED_EXPERIMENTS = ["default", "N4", "N8", *[f"L{L}" for L in L_VALUES], "mu_robust"]
