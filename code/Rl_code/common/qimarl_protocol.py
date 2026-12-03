"""Các điều kiện đánh giá đã định trước cho bảng MONET kiểu QIMARL."""
from __future__ import annotations

VALIDATION_SEED = 200000
TEST_SEED = 760000
TEST_EPISODES = 200

BASE_CONDITION = {
    "monet.P_J_dBm": 20.0,
    "monet.eps_a_max": 0.02,
    "monet.c_a": 0.02,
    "monet.data_fading_corr": 1.0,
}

CONDITIONS = {
    "nominal": {},
    "unseen_pj": {"monet.P_J_dBm": 35.0},
    # AP dùng đúng bán kính lớn hơn từ eps_a_max và c_a khi lập quan sát và ràng buộc robust.
    "unseen_aod": {"monet.eps_a_max": 0.05, "monet.c_a": 0.10},
    "fast_jam": {"monet.data_fading_corr": 0.8},
}


def configure_test(cfg: dict) -> None:
    """Áp giao thức test tách riêng, dùng sau khi chọn checkpoint trên validation."""
    from .config_manager import set_by_dotted

    if (cfg.get("experiment") != "monet_fd" or not cfg["monet"].get("data_jamming")
            or cfg["system"]["K"] != 3 or cfg["system"]["N"] not in (6, 8)):
        raise ValueError("QIMARL test cần monet_fd, K=3 và N=6 hoặc N=8")
    for key, value in BASE_CONDITION.items():
        set_by_dotted(cfg, key, value)
    cfg["power"]["summary_p_max_dBm"] = 30
    cfg["sweeps"]["eval_p_max_dBm"] = 30
    cfg["eval"].update(qimarl_split="test", validation_seed_base=VALIDATION_SEED, eval_seed_base=TEST_SEED,
                       eval_batch=50, n_eval_ep_final=TEST_EPISODES, channel_sampling="cpu",
                       final_sweeps=["qimarl_conditions"], rate_metric="covert", timing_warmup_ep=0)
