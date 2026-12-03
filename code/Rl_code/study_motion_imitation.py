"""Controlled MONET antenna-motion imitation ablations on a shared labeled corpus."""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch

from agents import LagPPO
from bc_pretrain import fit, imitation_error, teacher_action
from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger, write_csv
from common.run_manager import RunDir
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from envs.beamforming import sinr
from evaluation import NetPolicy, evaluate_point, run_info
from train import save_ckpt
from warmup_motion import beam_at, movement


VARIANTS = {
    "mean_raw": (False, "raw"),
    "pairwise_raw": (True, "raw"),
    "mean_feasible": (False, "feasible"),
    "mean_rate": (False, "rate"),
    "pairwise_rate": (True, "rate"),
}
METRICS = ("R_bar", "R_bar_raw", "R_bar_std", "viol_rate", "eta_mov_mean", "chi_mean", "rep_frac")


def make_agent(env: CovertMAEnv, cfg: dict, device: torch.device) -> LagPPO:
    return LagPPO(env.obs_dim, env.act_dim, cfg, device, cond_idx=env.obs_cond_idx)


def estimated_rate(env: CovertMAEnv, positions: torch.Tensor) -> torch.Tensor:
    channel, beam = beam_at(env, positions)
    return torch.log2(1.0 + sinr(channel["Hc"], beam)).sum(-1)


def make_labels(env: CovertMAEnv, raw: torch.Tensor) -> dict[str, torch.Tensor]:
    target = env.action_to_controls(raw)["T_raw"]
    feasible, _, _ = movement(env, target)
    displacement = feasible - env.T
    best = estimated_rate(env, env.T)
    best_pos = env.T
    for scale in (0.5, 1.0):
        placed, eta, _ = movement(env, env.T + scale * displacement)
        score = eta * estimated_rate(env, placed)
        better = score > best
        best = torch.where(better, score, best)
        best_pos = torch.where(better[:, None, None], placed, best_pos)
    return {"raw": raw, "feasible": (displacement / env.dmax).flatten(1),
            "rate": ((best_pos - env.T) / env.dmax).flatten(1)}


def collect(env: CovertMAEnv, driver: LagPPO, rollouts: int, student: bool, cfg: dict) -> dict:
    bank = {key: [] for key in ("obs", "raw", "feasible", "rate")}
    for rollout in range(rollouts):
        obs = env.reset(p_max_dBm=cfg["power"]["summary_p_max_dBm"], keep_positions=False)
        for _ in range(env.N_s):
            with torch.no_grad():
                raw = teacher_action(env, cfg["bc"]["teacher_deadzone"])
                labels = make_labels(env, raw)
                bank["obs"].append(obs.cpu())
                for key, value in labels.items():
                    bank[key].append(value.float().cpu())
                action = driver.policy_action(obs) if student else raw
                obs, _, _, _, _ = env.step(action)
        safe_print(f"CORPUS driver={'student' if student else 'teacher'} rollout={rollout + 1}/{rollouts}")
    return {key: torch.cat(values) for key, values in bank.items()}


def build_corpus(cfg: dict, args: argparse.Namespace, device: torch.device) -> None:
    if args.corpus.exists():
        raise FileExistsError(args.corpus)
    env = CovertMAEnv(cfg, n_envs=cfg["env"]["n_envs"], device=device, seed=cfg["seed"], sampling_device="cpu")
    driver = make_agent(env, cfg, device)
    checkpoint = torch.load(args.driver_checkpoint, map_location=device, weights_only=False)
    driver.load_state_dict(checkpoint["agent"], load_opt=False)
    options = cfg["imitation_diagnostics"]
    teacher = collect(env, driver, options["teacher_rollouts"], False, cfg)
    student = collect(env, driver, options["student_rollouts"], True, cfg)
    train = {key: torch.cat((teacher[key], student[key])) for key in teacher}
    holdout_env = CovertMAEnv(cfg, n_envs=min(env.B, 32), device=device, seed=cfg["bc"]["label_holdout_seed"],
                             sampling_device="cpu")
    holdout = collect(holdout_env, driver, 1, False, cfg)
    save_ckpt(args.corpus, train=train, holdout=holdout, driver_run=args.driver_checkpoint.parent.name,
              teacher_samples=len(teacher["obs"]), student_samples=len(student["obs"]))
    safe_print(f"CORPUS_DONE train={len(train['obs'])} holdout={len(holdout['obs'])} file={args.corpus}")


def evaluate(cfg: dict, agent: LagPPO, episodes: int, device: torch.device, timing: bool = False) -> dict:
    return evaluate_point(cfg, NetPolicy(agent.policy_action), cfg["power"]["summary_p_max_dBm"],
                          cfg["csi"]["mu_a"], episodes, device, timing=timing)


def train_variant(cfg: dict, args: argparse.Namespace, device: torch.device) -> None:
    uses_pairs, labels = VARIANTS[args.variant]
    if uses_pairs:
        cfg["network"].update(motion_pairwise=True, motion_width=cfg["imitation_diagnostics"]["pairwise_width"])
    cfg["algo"] = f"motion_imitation_{args.variant}"
    data = torch.load(args.corpus, map_location="cpu", weights_only=True)
    bank, holdout = data["train"], data["holdout"]
    env = CovertMAEnv(cfg, n_envs=1, device=device, seed=cfg["seed"])
    agent = make_agent(env, cfg, device)
    run = RunDir(cfg, str(device))
    run.meta.update(**agent.net_info, obs_dim=env.obs_dim, act_dim=env.act_dim, variant=args.variant,
                    label_kind=labels, corpus=args.corpus.name, driver_run=data["driver_run"],
                    teacher_samples=data["teacher_samples"], student_samples=data["student_samples"],
                    positions_normalized_by_array_size_only=True, pga_inference=False)
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} actor_params={agent.net_info['actor_params']} output={run.path}")
    agent.obs_rms.update(bank["obs"].to(device))
    # Preserve geometry in both actor types. The observation already divides each position by A.
    agent.obs_rms.mean[:2 * env.N] = 0.0
    agent.obs_rms.var[:2 * env.N] = 1.0
    set_global_seed(cfg["seed"] + 1000)
    opt = torch.optim.Adam(agent.actor.mean.parameters(), lr=cfg["bc"]["lr"])
    batch = cfg["bc"]["batch_size"]
    ev = cfg["eval"]
    log = CSVLogger(run / "eval_log.csv")
    epochs_done = 0
    best = float("-inf")
    for epochs in cfg["imitation_diagnostics"]["epoch_milestones"]:
        loss = fit(agent, bank["obs"], bank[labels], epochs - epochs_done, batch, opt, device)
        epochs_done = epochs
        validation = evaluate(cfg, agent, ev["n_eval_ep_during_train"], device)
        errors = {key: imitation_error(agent, holdout["obs"], holdout[key], batch) for key in ("raw", "feasible", "rate")}
        row = {"run_id": run.run_id, "variant": args.variant, "epochs": epochs, "n_samples": len(bank["obs"]),
               "train_mse": loss, **{key: validation[key] for key in METRICS}}
        for key, error in errors.items():
            row.update({f"holdout_rmse_{key}": error["holdout_action_rmse"],
                        f"holdout_zero_rmse_{key}": error["holdout_zero_action_rmse"]})
        log.write(row)
        safe_print(f"VALIDATION {args.variant} epochs={epochs} R_bar={row['R_bar']:.5f} "
                   f"RMSE_{labels}={row[f'holdout_rmse_{labels}']:.5f}")
        if row["R_bar"] > best:
            best = row["R_bar"]
            save_ckpt(run / "best_model.pt", agent=agent.state_dict(), iteration=epochs, metrics=row)
    checkpoint = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
    agent.load_state_dict(checkpoint["agent"], load_opt=False)
    final = evaluate(cfg, agent, ev["n_eval_ep_final"], device)
    row = {**run_info(cfg, run), "method": args.variant, "label_kind": labels,
           "best_epochs": checkpoint["iteration"], "actor_params": agent.net_info["actor_params"],
           "p_max_dBm": cfg["power"]["summary_p_max_dBm"], "P_J_dBm": cfg["monet"]["P_J_dBm"],
           "n_episodes": ev["n_eval_ep_final"], **{key: final[key] for key in METRICS}}
    write_csv(run / "summary.csv", [row])
    run.finish()
    safe_print(f"RATE_DONE {args.variant} R_bar={row['R_bar']:.5f} viol={row['viol_rate']:.4%}")


def measure_cpu(path: Path) -> None:
    output = path / "timing.csv"
    if output.exists():
        raise FileExistsError(output)
    cfg = copy.deepcopy(load_config(path / "config.yaml"))
    opts = cfg["motion_pilot"]
    cfg["eval"].update(eval_batch=1, profile_ap=True, robust_diagnostics=False,
                       timing_warmup_ep=opts["timing_warmup_episodes"])
    episodes = 2 if cfg["runtime"].get("is_smoke_test", False) else opts["timing_episodes"]
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    env = CovertMAEnv(cfg, n_envs=1, device=cpu, seed=cfg["seed"])
    agent = make_agent(env, cfg, cpu)
    ckpt = torch.load(path / "best_model.pt", map_location=cpu, weights_only=False)
    agent.load_state_dict(ckpt["agent"], load_opt=False)
    result = evaluate(cfg, agent, episodes, cpu, timing=True)
    row = {"run_id": path.name, "timing_device": "cpu", "timing_threads": 1, "timing_batch": 1,
           "timing_episodes": episodes,
           **{k: result[k] for k in ("ap_total_ms", "policy_time_ms", "ap_step_ms", "ap_observation_ms")}}
    write_csv(output, [row])
    safe_print(f"TIMING {path.name} ms/slot={result['ap_total_ms']:.5f}")


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_motion_imitation_diagnostics.yaml", experiment="monet_fd")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-corpus", action="store_true")
    mode.add_argument("--variant", choices=VARIANTS)
    mode.add_argument("--timing-run", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--driver-checkpoint", type=Path)
    args = parser.parse_args()
    if args.timing_run:
        measure_cpu(args.timing_run.resolve(strict=True))
        return
    if not args.corpus or args.resume or (args.build_corpus and not args.driver_checkpoint):
        parser.error("Supply a shared corpus and the driver checkpoint when building it")
    cfg = config_from_args(args)
    env, ev = cfg["env"], cfg["eval"]
    if (cfg["experiment"] != "monet_fd" or not cfg["monet"]["data_jamming"]
            or ev["qimarl_split"] != "validation" or ev["channel_sampling"] != "cpu"
            or env["obs_grad"] or env["obs_target"] or cfg["time"]["keep_positions"]
            or env["interface_overrides"]["pos_action"] != "displacement_full"
            or env["motion_step_scale"] != 1.0 or not cfg["ppo"]["obs_norm"]):
        parser.error("Use matched MONET-FD validation and direct motion without PGA observations")
    if args.smoke_test:
        cfg["imitation_diagnostics"].update(teacher_rollouts=1, student_rollouts=1, epoch_milestones=[1])
    set_global_seed(cfg["seed"])
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - cfg["runtime"]["cuda_reserve_mib"] * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(budget / total, index)
    if args.build_corpus:
        build_corpus(cfg, args, device)
    else:
        train_variant(cfg, args, device)


if __name__ == "__main__":
    main()
