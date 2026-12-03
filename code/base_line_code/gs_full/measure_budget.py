"""Quét ngân sách vòng trong GS-Full trên validation MONET FD, chỉ đánh giá CPU."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _paths
import torch

from common.config_manager import apply_experiment, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger
from common.qimarl_protocol import VALIDATION_SEED
from evaluation import evaluate_point
from gs_full.policy import GSFullPolicy


def main() -> None:
    setup_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("rate", "timing"), required=True)
    parser.add_argument("--smoke", action="store_true", help="Kiểm tra (10,8) trên hai tập ngắn")
    args = parser.parse_args()
    out = args.out.resolve()
    path = out / f"{args.phase}.csv"
    if path.exists():
        parser.error(f"Kết quả đã tồn tại tại {path}")

    timing = args.phase == "timing"
    threads = 1 if timing else 4
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    episodes = 2 if args.smoke else (10 if timing else 200)
    batch = 1 if timing else min(50, episodes)
    warmup = 1 if timing else 0
    cfg = apply_experiment(load_config(_paths.CONFIG_DIR / "gs_full.yaml"), "monet_fd")
    cfg["system"].update(N=6, K=3)
    cfg["monet"]["P_J_dBm"] = 20
    cfg["eval"].update(channel_sampling="cpu", eval_batch=batch, timing_warmup_ep=warmup,
                       profile_stages=timing)
    budgets = [(10, 8)] if args.smoke else list(product((10, 3, 1), (8, 3, 1)))
    if args.smoke:
        cfg["time"].update(N_s=6, T_b=3)
    keys = ("inference_time_ms", "pga_target_time_ms", "wmmse_time_ms", "chi_time_ms",
            "policy_time_ms") if timing else ("R_bar", "R_bar_raw", "viol_rate", "data_inr_true_mean")
    logger = CSVLogger(path)
    for idx, (pga, wmmse) in enumerate(budgets, 1):
        cfg["env"]["pga_target_iters"] = pga
        cfg["beamforming"]["wmmse_iters"] = wmmse
        safe_print(f"[{args.phase} {idx}/{len(budgets)}] START PGA={pga} WMMSE={wmmse}")
        m = evaluate_point(cfg, GSFullPolicy(cfg, device), 30, 0.0, episodes, device,
                           seed_base=VALIDATION_SEED, timing=timing)
        row = dict(run_id=out.name, phase=args.phase, smoke=args.smoke, experiment="monet_fd",
                   N=6, K=3, p_max_dBm=30, P_J_dBm=20, pga_target_iters=pga, wmmse_iters=wmmse,
                   eval_seed_base=VALIDATION_SEED, channel_sampling="cpu", eval_batch=batch,
                   n_episodes=m["n_episodes"], warmup_episodes=warmup, slots_per_episode=cfg["time"]["N_s"],
                   cpu_threads=threads)
        logger.write({**row, **{key: m[key] for key in keys}, "eval_time_s": m["eval_time_s"]})
        result = " ".join(f"{key}={m[key]:.6f}" for key in keys)
        safe_print(f"[{args.phase} {idx}/{len(budgets)}] DONE PGA={pga} WMMSE={wmmse} {result}")


if __name__ == "__main__":
    main()
