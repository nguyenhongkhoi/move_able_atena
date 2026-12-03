"""Evaluate full trajectories using fresh-beam and fixed-beam movement directions."""
from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time

import torch

from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger, write_csv
from common.paths import BASELINE_DIR, resolve_path
from common.run_manager import RunDir
from common.seed import resolve_device
from evaluate_motion_pilot import FixedBeamDirection, FreshBeamDirection, HoldMotion
from evaluation import evaluate_point

sys.path.append(str(BASELINE_DIR))
from gs_full.policy import GSFullPolicy  # noqa: E402


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_fresh_motion_rollout.yaml", experiment="monet_fd")
    args = parser.parse_args()
    if args.resume:
        parser.error("Full trajectory evaluation requires a new run directory")
    results = load_config(args.config)["runtime"]["results_root"]
    args.overrides.insert(0, f"runtime.results_root={results}")
    cfg = config_from_args(args)
    ev = cfg["eval"]
    if (cfg["experiment"] != "monet_fd" or not cfg["monet"]["data_jamming"]
            or ev["channel_sampling"] != "cpu" or ev["qimarl_split"] != "validation"
            or cfg["time"]["keep_positions"]):
        parser.error("Use the paired full-duplex validation bank and reset positions each episode")
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), index)
    checkpoint = resolve_path(cfg["env"]["frozen_beamformer_checkpoint"]).resolve(strict=True)
    pga = copy.deepcopy(cfg)
    pga["env"].update(obs_target=True, move_deadzone=0.1,
                      interface_overrides={"bf_mode": "learned", "use_mu_action": False, "use_margin": False})
    gs = copy.deepcopy(pga)
    gs["env"]["interface_overrides"] = {"bf_mode": "wmmse", "use_margin": False}
    steps = cfg["motion_warmup"]["probe_steps"]
    methods = [
        ("fresh_beam_direction", cfg, FreshBeamDirection(steps)),
        ("fixed_beam_direction", cfg, FixedBeamDirection(steps)),
        ("hold_frozen_beam", cfg, HoldMotion()),
        ("pga_frozen_beam", pga, GSFullPolicy(pga, device)),
        ("gs_full", gs, GSFullPolicy(gs, device)),
    ]
    run = RunDir(cfg, str(device))
    run.meta.update(source_run_id=checkpoint.parent.name, frozen_checkpoint=checkpoint.name,
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path}")
    p_max = cfg["power"]["summary_p_max_dBm"]
    mu_a = cfg["csi"]["mu_a"]
    n_episodes = ev["n_eval_ep_final"]
    common = {"run_id": run.run_id, "source_run_id": checkpoint.parent.name,
              "N": cfg["system"]["N"], "K": cfg["system"]["K"], "p_max_dBm": p_max,
              "P_J_dBm": cfg["monet"]["P_J_dBm"], "n_episodes": n_episodes, "eval_batch": ev["eval_batch"],
              "eval_seed_base": ev["eval_seed_base"], "channel_sampling": ev["channel_sampling"],
              "is_smoke_test": cfg["runtime"].get("is_smoke_test", False)}
    metrics = ("R_bar", "R_bar_std", "viol_rate", "chi_mean", "chi_rate_loss", "eta_mov_mean", "rep_frac")
    log = CSVLogger(run / "motion_rollout_rate.csv")
    rows = []
    for name, settings, policy in methods:
        started = time.perf_counter()
        result = evaluate_point(settings, policy, p_max, mu_a, n_episodes, device, timing=False)
        row = {**common, "method": name, **{key: result[key] for key in metrics},
               "rate_eval_seconds": time.perf_counter() - started}
        rows.append(row)
        log.write(row)
        safe_print(f"RATE {name} R_bar={row['R_bar']:.5f} viol={row['viol_rate']:.4%} "
                   f"eta={row['eta_mov_mean']:.5f} seconds={row['rate_eval_seconds']:.1f}")

    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    n_timing = 2 if args.smoke_test else cfg["motion_pilot"]["timing_episodes"]
    for row, (name, settings, policy) in zip(rows, methods):
        timing_cfg = copy.deepcopy(settings)
        timing_cfg["eval"].update(eval_batch=1, profile_ap=True, robust_diagnostics=False,
                                  timing_warmup_ep=cfg["motion_pilot"]["timing_warmup_episodes"])
        timed = evaluate_point(timing_cfg, policy, p_max, mu_a, n_timing, cpu, timing=True)
        row.update(ap_total_ms_slot_batch1=timed["ap_total_ms"], timing_device="cpu", timing_threads=1,
                   timing_episodes=n_timing)
        safe_print(f"TIMING {name} AP ms/slot={timed['ap_total_ms']:.4f}")
    write_csv(run / "motion_rollout_comparison.csv", rows)
    run.finish()
    safe_print(f"COMPARISON output={run / 'motion_rollout_comparison.csv'}")


if __name__ == "__main__":
    main()
