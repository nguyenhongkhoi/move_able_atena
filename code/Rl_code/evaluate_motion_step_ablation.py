"""Compare two fresh-beam movement rules on the paired MONET validation bank."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import torch

from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import read_csv, write_csv
from common.paths import resolve_path
from common.run_manager import RunDir
from common.seed import resolve_device
from evaluate_motion_pilot import RelativeGradientMotion, TwoVirtualStepsMotion
from evaluation import evaluate_point


VARIANTS = {
    "relative_gradient": RelativeGradientMotion,
    "two_virtual_steps": TwoVirtualStepsMotion,
}
METRICS = ("R_bar", "R_bar_std", "viol_rate", "chi_mean", "chi_rate_loss", "eta_mov_mean", "rep_frac")


def measure_timing(path: Path) -> None:
    path = path.resolve(strict=True)
    output = path / "comparison.csv"
    if output.exists():
        raise FileExistsError(output)
    cfg = load_config(path / "config.yaml")
    row, = read_csv(path / "rate.csv")
    if row["run_id"] != path.name or row["method"] != cfg["motion_step_variant"]:
        raise ValueError("The rate record does not match the run configuration")
    torch.set_num_threads(1)
    cfg["eval"].update(eval_batch=1, profile_ap=True, robust_diagnostics=False,
                       timing_warmup_ep=cfg["motion_pilot"]["timing_warmup_episodes"])
    episodes = cfg["motion_pilot"]["timing_episodes"]
    policy = VARIANTS[row["method"]](cfg["motion_warmup"]["probe_steps"])
    timed = evaluate_point(cfg, policy, row["p_max_dBm"], cfg["csi"]["mu_a"], episodes,
                           torch.device("cpu"), timing=True)
    row.update(ap_total_ms_slot_batch1=timed["ap_total_ms"],
               policy_ms_slot_batch1=timed["policy_time_ms"], ap_step_ms_slot_batch1=timed["ap_step_ms"],
               timing_device="cpu", timing_threads=1, timing_episodes=episodes)
    write_csv(output, [row])
    safe_print(f"TIMING {path.name} AP ms/slot={timed['ap_total_ms']:.4f} output={output}")


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_fresh_motion_rollout.yaml", experiment="monet_fd")
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--variant", choices=VARIANTS)
    stage.add_argument("--timing-run", type=Path)
    args = parser.parse_args()
    if args.timing_run:
        measure_timing(args.timing_run)
        return
    if args.resume:
        parser.error("Evaluation requires a new run directory")
    args.overrides.insert(0, "runtime.results_root=results_monet_motion_step_ablation")
    cfg = config_from_args(args)
    cfg.update(algo=f"fresh_motion_{args.variant}", motion_step_variant=args.variant)
    ev = cfg["eval"]
    if (cfg["experiment"] != "monet_fd" or not cfg["monet"]["data_jamming"]
            or ev["channel_sampling"] != "cpu" or ev["qimarl_split"] != "validation"
            or cfg["time"]["keep_positions"]):
        parser.error("Use the paired full-duplex validation bank with position reset enabled")
    if not cfg["motion_warmup"]["probe_steps"]:
        parser.error("At least one probe step is required")

    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), index)
    checkpoint = resolve_path(cfg["env"]["frozen_beamformer_checkpoint"]).resolve(strict=True)
    run = RunDir(cfg, str(device))
    run.meta.update(source_run_id=checkpoint.parent.name, frozen_checkpoint=checkpoint.name,
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path}")
    policy = VARIANTS[args.variant](cfg["motion_warmup"]["probe_steps"])
    p_max = cfg["power"]["summary_p_max_dBm"]
    episodes = ev["n_eval_ep_final"]
    started = time.perf_counter()
    result = evaluate_point(cfg, policy, p_max, cfg["csi"]["mu_a"], episodes, device, timing=False)
    row = {"run_id": run.run_id, "source_run_id": checkpoint.parent.name, "method": args.variant,
           "N": cfg["system"]["N"], "K": cfg["system"]["K"], "p_max_dBm": p_max,
           "P_J_dBm": cfg["monet"]["P_J_dBm"], "n_episodes": episodes, "eval_batch": ev["eval_batch"],
           "eval_seed_base": ev["eval_seed_base"], "channel_sampling": ev["channel_sampling"],
           "is_smoke_test": cfg["runtime"].get("is_smoke_test", False),
           **{key: result[key] for key in METRICS}, "rate_eval_seconds": time.perf_counter() - started}
    write_csv(run / "rate.csv", [row])
    run.finish()
    safe_print(f"RATE {args.variant} R_bar={row['R_bar']:.5f} viol={row['viol_rate']:.4%} "
               f"eta={row['eta_mov_mean']:.5f} seconds={row['rate_eval_seconds']:.1f}")


if __name__ == "__main__":
    main()
