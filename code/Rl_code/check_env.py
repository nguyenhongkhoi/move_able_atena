"""Kiểm tra nhanh môi trường bằng policy ngẫu nhiên (chạy trên MÁY CHẠY, gửi output về).

    python code/Rl_code/check_env.py --config code/Rl_code/configs/default.yaml --device auto

In ra: thiết bị, kích thước obs/action, thống kê reward / sum rate / chi / vi phạm / DEP,
thời gian mỗi bước cho từng interface (MA + FPA). Không ghi file nào.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import torch  # noqa: E402

from common.config_manager import load_config, set_by_dotted  # noqa: E402
from common.console import setup_utf8_stdout  # noqa: E402
from common.seed import resolve_device, set_global_seed  # noqa: E402
from envs import CovertMAEnv  # noqa: E402


def run(cfg: dict, label: str, device, n_envs: int, n_ep: int, p_dbm: float | None) -> None:
    env = CovertMAEnv(cfg, n_envs=n_envs, device=device, seed=0)
    stats = {k: [] for k in ("reward", "R_sum", "chi", "viol", "cost", "eta", "rep", "dep")}
    t0 = time.perf_counter()
    n_steps = 0
    for ep in range(n_ep):
        env.reset(seed=1000 + ep, p_max_dBm=p_dbm)
        done = False
        while not done:
            a = 2 * torch.rand(env.B, env.act_dim, device=env.device) - 1
            _, r, c, done, info = env.step(a)
            n_steps += 1
            stats["reward"].append(r.mean().item())
            stats["R_sum"].append(info["R_sum"].mean().item())
            stats["chi"].append(info["chi"].mean().item())
            stats["viol"].append(info["viol"].float().mean().item())
            stats["cost"].append(c.mean().item())
            stats["eta"].append(info["eta_mov"].mean().item())
            stats["rep"].append(info["rep_frac"].mean().item())
            v = info["dep"][info["dep_valid"]]
            if v.numel():
                stats["dep"].append(v.min().item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    m = {k: (sum(v) / len(v) if v else float("nan")) for k, v in stats.items()}
    print(f"[{label:<22}] obs={env.obs_dim:4d} act={env.act_dim:3d} | reward={m['reward']:.3f} "
          f"R_sum={m['R_sum']:.3f} chi={m['chi']:.4f} viol={m['viol']:.4f} cost={m['cost']:.2e} "
          f"eta={m['eta']:.3f} rep={m['rep']:.3f} DEPmin={min(stats['dep']) if stats['dep'] else float('nan'):.4f} "
          f"| {1000 * dt / max(1, n_steps):.2f} ms/bước (B={n_envs})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="code/Rl_code/configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n_envs", type=int, default=128)
    ap.add_argument("--n_ep", type=int, default=2)
    ap.add_argument("--p_max_dBm", type=float, default=30.0)
    args = ap.parse_args()
    setup_utf8_stdout()
    set_global_seed(0)
    device = resolve_device(args.device)
    print(f"torch {torch.__version__} | device = {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    base = load_config(args.config)
    cases = [
        ("proposed / MA", {"env.interface": "proposed", "env.antenna_mode": "ma"}),
        ("proposed / FPA", {"env.interface": "proposed", "env.antenna_mode": "fpa"}),
        ("hung / MA", {"env.interface": "hung", "env.antenna_mode": "ma"}),
        ("hung / FPA", {"env.interface": "hung", "env.antenna_mode": "fpa"}),
        ("proposed / MA mu=0.35", {"env.interface": "proposed", "csi.mu_a": 0.35}),
        ("proposed / MA worst-dg0", {"env.interface": "proposed", "csi.warden_err_mode": "worst"}),
    ]
    for label, over in cases:
        cfg = load_config(args.config)
        for k, v in over.items():
            set_by_dotted(cfg, k, v)
        run(cfg, label, device, args.n_envs, args.n_ep, args.p_max_dBm)
    _ = base


if __name__ == "__main__":
    main()
