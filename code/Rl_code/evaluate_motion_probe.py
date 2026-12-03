"""Diagnose direction versus step selection on paired, fixed channel snapshots."""
from __future__ import annotations

import argparse
import time

import torch

from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import write_csv
from common.run_manager import RunDir
from common.seed import resolve_device
from envs import CovertMAEnv
from envs.beamforming import scale_to_power, sinr
from evaluate_motion_pilot import FixedBeamDirection
from warmup_motion import movement, sum_rate


def scores(env: CovertMAEnv, positions: torch.Tensor, old: torch.Tensor):
    est = env.est_model(positions, normalize_users=True)
    leak_limit = torch.full_like(env.p_max, env.p_th)
    fixed, _ = env.chi_rescale(old, est, leak_limit)
    raw = env.frozen_beamformer(env, est)
    fresh, _ = env.chi_rescale(raw, est, leak_limit)
    return (torch.log2(1.0 + sinr(est["Hc"], fixed)).sum(-1),
            torch.log2(1.0 + sinr(est["Hc"], fresh)).sum(-1), fresh)


@torch.no_grad()
def snapshot(env: CovertMAEnv, steps: list[float]) -> dict[str, torch.Tensor]:
    old_beam = scale_to_power(env.W_prev.detach(), env.p_max)
    with torch.enable_grad():
        positions = env.T.detach().requires_grad_(True)
        old_hold, new_hold, beam_hold = scores(env, positions, old_beam)
        old_grad, = torch.autograd.grad(old_hold.sum(), positions, retain_graph=True)
        new_grad, = torch.autograd.grad(new_hold.sum(), positions)
    truth_hold = sum_rate(env, env.T, beam_hold.detach())
    found = {}
    for name, grad in (("fixed_w_gradient", old_grad), ("fresh_w_gradient", new_grad)):
        direction = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-12)
        candidates = []
        for size in steps:
            after, eta, rep = movement(env, env.T + size * direction)
            old_rate, new_rate, new_beam = scores(env, after, old_beam)
            true_rate = sum_rate(env, after, new_beam)
            penalty = env.rho_rep * rep
            farthest = torch.linalg.vector_norm(after - env.T, dim=-1).amax(-1)
            candidates.append(torch.stack((eta * old_rate - penalty - old_hold.detach(),
                                           eta * new_rate - penalty - new_hold.detach(),
                                           eta * true_rate - penalty - truth_hold, farthest), dim=-1))
        found[name] = torch.stack(candidates, dim=1).cpu()
    return found


def summarize(samples: dict[str, torch.Tensor], steps: list[float], opts: dict, run: RunDir) -> None:
    epsilon = float(opts["gain_epsilon"])
    step_rows = []
    gate_rows = []
    for direction, data in samples.items():
        for index, step in enumerate(steps):
            old, new, actual, move = data[:, index].unbind(dim=-1)
            old_ok = old > epsilon
            new_ok = new > epsilon
            real_ok = actual > epsilon
            step_rows.append({"run_id": run.run_id, "direction": direction, "step_lambda": step,
                              "snapshots": old.numel(), "fixed_pred_gain": old.mean().item(),
                              "fresh_pred_gain": new.mean().item(), "actual_gain": actual.mean().item(),
                              "fixed_accept_rate": old_ok.double().mean().item(),
                              "fresh_accept_rate": new_ok.double().mean().item(),
                              "actual_positive_rate": real_ok.double().mean().item(),
                              "fixed_misses_actual_rate": ((~old_ok) & real_ok).double().mean().item(),
                              "fresh_misses_actual_rate": ((~new_ok) & real_ok).double().mean().item(),
                              "max_displacement_mean": move.mean().item()})
        for label, sizes in (("small", opts["small_steps"]), ("original", opts["original_steps"])):
            values = data[:, [steps.index(float(step)) for step in sizes]]
            for gate, axis in (("fixed_w", 0), ("fresh_w", 1), ("simulation_upper_reference", 2)):
                best, index = values[..., axis].max(dim=1)
                accepted = best > epsilon
                chosen = values[torch.arange(len(values)), index]
                actual = torch.where(accepted, chosen[:, 2], 0.0)
                movement = torch.where(accepted, chosen[:, 3], 0.0)
                gate_rows.append({"run_id": run.run_id, "direction": direction, "steps": label, "gate": gate,
                                  "snapshots": len(values), "accept_rate": accepted.double().mean().item(),
                                  "actual_gain": actual.mean().item(),
                                  "actual_negative_rate": (actual < -epsilon).double().mean().item(),
                                  "max_displacement_mean": movement.mean().item()})
                safe_print(f"GATE direction={direction} steps={label} gate={gate} "
                           f"accept={accepted.double().mean().item():.2%} gain={actual.mean().item():+.5f}")
    write_csv(run / "step_comparison.csv", step_rows)
    write_csv(run / "gate_comparison.csv", gate_rows)


@torch.no_grad()
def collect(cfg: dict, device: torch.device, run: RunDir) -> int:
    opts = cfg["motion_probe"]
    env = CovertMAEnv(cfg, n_envs=int(opts["episodes"]), device=device, seed=0, sampling_device="cpu")
    env.skip_obs_features = True
    start = time.perf_counter()
    obs = env.reset(seed=cfg["eval"]["eval_seed_base"], p_max_dBm=cfg["power"]["summary_p_max_dBm"],
                    mu_a=cfg["csi"]["mu_a"], keep_positions=False)
    policy = FixedBeamDirection(opts["original_steps"])
    probes = set(torch.linspace(1, env.N_s - 1, int(opts["slots_per_episode"])).round().int().tolist())
    steps = [float(step) for step in opts["small_steps"] + opts["original_steps"]]
    samples: dict[str, list[torch.Tensor]] = {}
    for slot in range(env.N_s):
        if slot in probes:
            for name, scores_for_direction in snapshot(env, steps).items():
                samples.setdefault(name, []).append(scores_for_direction)
            safe_print(f"SNAPSHOT slot={slot} episodes={env.B} elapsed_s={time.perf_counter() - start:.1f}")
        obs, _, _, _, _ = env.step_controls(**policy.act(env, obs))
    summarize({k: torch.cat(v, dim=0) for k, v in samples.items()}, steps, opts, run)
    return env.B * len(probes)


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_motion_probe.yaml", experiment="monet_fd")
    args = parser.parse_args()
    if args.resume:
        parser.error("Motion probes use a new evaluation directory")
    root = load_config(args.config)["runtime"]["results_root"]
    args.overrides.insert(0, f"runtime.results_root={root}")
    cfg = config_from_args(args)
    opts = cfg["motion_probe"]
    if args.smoke_test:
        opts.update(episodes=2, slots_per_episode=2)
    if (not cfg["monet"]["data_jamming"] or not cfg["env"].get("frozen_beamformer_checkpoint")
            or cfg["eval"]["qimarl_split"] != "validation"):
        parser.error("Expected MONET validation with pilot/data jamming and a frozen beamformer")
    device = resolve_device(cfg["runtime"]["device"])
    run = RunDir(cfg, str(device))
    safe_print(f"RUN_ID={run.run_id} output={run.path}")
    count = collect(cfg, device, run)
    run.finish(snapshots=count)
    safe_print(f"PROBE_COMPLETE snapshots={count} output={run.path}")


if __name__ == "__main__":
    main()
