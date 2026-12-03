"""Compare learned antenna motion with PGA on the same beamformer and with GS-Full."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch

from common.config_manager import load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import read_csv, write_csv
from common.paths import BASELINE_DIR
from common.seed import resolve_device
from evaluate import load_policy
from evaluation import evaluate_point

sys.path.append(str(BASELINE_DIR))
from gs_full.policy import GSFullPolicy  # noqa: E402


def main() -> None:
    setup_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    cfg = load_config(run / "config.yaml")
    ev = cfg["eval"]
    if cfg["experiment"] != "monet_fd" or ev.get("qimarl_split") != "validation":
        parser.error("Motion pilot comparison uses MONET full-duplex validation")
    rows = read_csv(run / "summary.csv")
    if len(rows) != 1:
        parser.error("Expected a completed PPO run with one summary row")
    learned = rows[0]
    model = "last.pt" if learned["model_used"] == "last" else learned["model_used"]
    p_max = cfg["power"]["summary_p_max_dBm"]
    mu_a = cfg["csi"]["mu_a"]
    episodes = ev["n_eval_ep_final"]
    if (learned["p_max_dBm"] != p_max or learned["n_episodes"] != episodes
            or learned["eval_seed_base"] != ev["eval_seed_base"] or learned["channel_sampling"] != "cpu"):
        parser.error("PPO summary uses a different validation bank")
    pga = copy.deepcopy(cfg)
    pga["env"].update(obs_target=True, move_deadzone=0.1,
                      interface_overrides={"bf_mode": "learned", "use_mu_action": False, "use_margin": False})
    gs = copy.deepcopy(pga)
    gs["env"]["interface_overrides"] = {"bf_mode": "wmmse", "use_margin": False}
    device = resolve_device(args.device)
    safe_print(f"MOTION_COMPARISON run={run.name} checkpoint={model} episodes={episodes}")
    rates = {"ppo_motion_frozen_beam": learned}
    baselines = {"pga_frozen_beam": pga, "gs_full": gs}
    for name, baseline in baselines.items():
        rates[name] = evaluate_point(baseline, GSFullPolicy(baseline, device), p_max, mu_a, episodes,
                                     device, timing=False)
        safe_print(f"RATE {name} R_bar={rates[name]['R_bar']:.4f} viol={rates[name]['viol_rate']:.4%}")

    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    timing_episodes = 2 if cfg["runtime"].get("is_smoke_test", False) else cfg["motion_pilot"]["timing_episodes"]
    timing_warmup = cfg["motion_pilot"]["timing_warmup_episodes"]
    common = {"run_id": run.name, "model_used": model, "N": cfg["system"]["N"], "K": cfg["system"]["K"],
              "p_max_dBm": p_max, "P_J_dBm": cfg["monet"]["P_J_dBm"], "eval_seed_base": ev["eval_seed_base"],
              "channel_sampling": ev["channel_sampling"], "n_episodes": episodes,
              "timing_device": "cpu", "timing_threads": 1, "timing_episodes": timing_episodes,
              "is_smoke_test": cfg["runtime"].get("is_smoke_test", False)}
    comparison = []
    for name, method_cfg in {"ppo_motion_frozen_beam": cfg, **baselines}.items():
        timing_cfg = copy.deepcopy(method_cfg)
        timing_cfg["eval"].update(eval_batch=1, profile_ap=True, timing_warmup_ep=timing_warmup)
        policy = load_policy(timing_cfg, run, model, cpu) if name == "ppo_motion_frozen_beam" else GSFullPolicy(
            timing_cfg, cpu)
        t = evaluate_point(timing_cfg, policy, p_max, mu_a, timing_episodes, cpu, timing=True)
        rate = rates[name]
        row = {**common, "method": name, "R_bar": rate["R_bar"], "viol_rate": rate["viol_rate"],
               "eta_mov_mean": rate["eta_mov_mean"], "chi_mean": rate["chi_mean"],
               "ap_total_ms_slot_batch1": t["ap_total_ms"], "obs_ms_slot_batch1": t["ap_observation_ms"],
               "policy_ms_slot_batch1": t["policy_time_ms"], "ap_step_ms_slot_batch1": t["ap_step_ms"]}
        comparison.append(row)
        safe_print(f"TIMING {name} AP ms/slot={t['ap_total_ms']:.4f}")
    path = run / "motion_comparison.csv"
    write_csv(path, comparison)
    safe_print(f"COMPARISON output={path}")


if __name__ == "__main__":
    main()
