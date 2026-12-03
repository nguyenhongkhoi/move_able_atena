"""Chọn kiến trúc actor / critic theo `network.type` — kế hoạch MONET mục 3–4 (2026-11-30).

    mlp          : MLP actor_hidden / critic_hidden (bản hội nghị, 256×256)            [mặc định]
    vqc          : actor VQC + critic VQC (PPO lượng tử hoàn toàn, đề xuất chính)
    hybrid       : actor VQC + critic MLP (kiểu Hoang et al.)
    mlp_matched  : MLP cùng độ sâu với actor_hidden / critic_hidden, độ rộng chọn để số tham số
                   ≈ bản VQC cùng cấu hình network.vqc (baseline "MLP cùng số tham số")
    fourier      : actor và critic cổ điển với đặc trưng lượng giác lấy cảm hứng từ VQC
    fourier_mlp  : actor Fourier + critic MLP
    amplitude_mlp: actor VQC mã hóa biên độ + critic MLP
    mlp_matched_amp: actor MLP ghép tham số với amplitude_mlp, critic MLP giữ cấu hình
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .amplitude import AmplitudeFeatures
from .motion import AntennaMotionMean
from .fourier import FourierFeatures, FourierValueNet
from .mlp import GaussianActor, ValueNet, mlp
from .vqc import QuantumGaussianActor, QuantumValueNet, vqc_cfg

NET_TYPES = ("mlp", "vqc", "hybrid", "mlp_matched", "fourier", "fourier_mlp", "amplitude_mlp", "mlp_matched_amp",
             "antenna_motion")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _mlp_params(d: int, h: int, depth: int, out: int, extra: int) -> int:
    return d * h + h + (h * h + h) * (depth - 1) + h * out + out + extra


def matched_width(d: int, depth: int, out: int, target: int, extra: int = 0) -> int:
    """Độ rộng h (mọi lớp ẩn bằng nhau) cho số tham số MLP gần target nhất."""
    depth = max(int(depth), 1)
    best, best_err, h = 1, None, 1
    while True:
        p = _mlp_params(d, h, depth, out, extra)
        err = abs(p - target)
        if best_err is None or err < best_err:
            best, best_err = h, err
        if p > target:
            return best
        h += 1


def net_type(n_cfg: dict) -> str:
    t = str(n_cfg.get("type", "mlp"))
    if t not in NET_TYPES:
        raise ValueError(f"network.type phải thuộc {NET_TYPES}, nhận {t}")
    return t


def build_actor(obs_dim: int, act_dim: int, n_cfg: dict, margin_head: dict | None = None,
                cond_idx: tuple[int, int] | None = None) -> nn.Module:
    t = net_type(n_cfg)
    if t == "antenna_motion":
        n, k, paths = n_cfg["motion_shape"]
        if act_dim != 2 * n or margin_head:
            raise ValueError("The antenna motion actor needs exactly two actions per antenna")
        mean = AntennaMotionMean(obs_dim, n, k, paths, int(n_cfg["motion_width"]),
                                 pairwise=bool(n_cfg.get("motion_pairwise", False)))
        return GaussianActor(obs_dim, act_dim, [], log_std_init=n_cfg["log_std_init"], mean_network=mean)
    if t in ("vqc", "hybrid"):
        if margin_head:
            raise ValueError("network.margin_head chưa hỗ trợ actor VQC -> đặt margin_head.enabled=false")
        return QuantumGaussianActor(obs_dim, act_dim, vqc_cfg(n_cfg), n_cfg["log_std_init"])
    if t in ("fourier", "fourier_mlp", "amplitude_mlp"):
        if margin_head:
            raise ValueError(f"{t}: đặt network.margin_head.enabled=false")
        if t == "amplitude_mlp":
            amplitude = n_cfg.get("amplitude") or {}
            features = AmplitudeFeatures(obs_dim, int(amplitude.get("n_qubits", 4)),
                                         int(amplitude.get("n_layers", 2)),
                                         readout=amplitude.get("readout", "zz_ring"),
                                         local_block=amplitude.get("local_block", True))
        else:
            features = FourierFeatures(obs_dim, vqc_cfg(n_cfg))
        readout = mlp(features.out_dim, [], act_dim, out_gain=0.01)
        return GaussianActor(obs_dim, act_dim, [], log_std_init=n_cfg["log_std_init"],
                             mean_network=nn.Sequential(features, readout[0]))
    hidden = list(n_cfg["actor_hidden"])
    if t == "mlp_matched":
        if margin_head:
            raise ValueError("mlp_matched: đặt network.margin_head.enabled=false (so sánh cùng kiến trúc VQC)")
        target = n_params(QuantumGaussianActor(obs_dim, act_dim, vqc_cfg(n_cfg), n_cfg["log_std_init"]))
        h = matched_width(obs_dim, len(hidden), act_dim, target, extra=act_dim)   # extra = log_std
        hidden = [h] * len(hidden)
    elif t == "mlp_matched_amp":
        if margin_head:
            raise ValueError("mlp_matched_amp cần tắt margin head để ghép với amplitude_mlp")
        # Đếm chính từ actor tham chiếu, giữ nguyên chuỗi RNG khởi tạo cho MLP.
        with torch.random.fork_rng(devices=[]):
            ref = build_actor(obs_dim, act_dim, {**n_cfg, "type": "amplitude_mlp"})
        h = matched_width(obs_dim, len(hidden), act_dim, n_params(ref), extra=act_dim)
        hidden = [h] * len(hidden)
    return GaussianActor(obs_dim, act_dim, hidden, n_cfg["activation"], n_cfg["log_std_init"],
                         n_cfg.get("ortho_init", True), margin_head=margin_head, cond_idx=cond_idx)


def build_critic(obs_dim: int, n_cfg: dict) -> nn.Module:
    t = net_type(n_cfg)
    if t == "vqc":
        return QuantumValueNet(obs_dim, vqc_cfg(n_cfg))
    if t == "fourier":
        return FourierValueNet(obs_dim, vqc_cfg(n_cfg))
    hidden = list(n_cfg["critic_hidden"])
    if t == "mlp_matched":
        target = n_params(QuantumValueNet(obs_dim, vqc_cfg(n_cfg)))
        hidden = [matched_width(obs_dim, len(hidden), 1, target)] * len(hidden)
    return ValueNet(obs_dim, hidden, n_cfg["activation"], n_cfg.get("ortho_init", True))
