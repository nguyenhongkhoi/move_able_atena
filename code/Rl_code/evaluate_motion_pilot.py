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
from envs.beamforming import scale_to_power, sinr
from evaluate import load_policy
from evaluation import evaluate_point
from warmup_motion import beam_at, movement

sys.path.append(str(BASELINE_DIR))
from gs_full.policy import GSFullPolicy  # noqa: E402


class HoldMotion:
    needs_obs = False

    def act(self, _env, _obs) -> dict:
        return {"T_raw": None}


class FixedBeamDirection:
    needs_obs = False
    use_previous_beam = True
    shared_gradient_scale = False

    def __init__(self, sizes: list[float]) -> None:
        self.sizes = sizes

    def score(self, env, positions, reference):
        est = env.est_model(positions, normalize_users=True)
        W, _ = env.chi_rescale(reference, est, torch.full_like(env.p_max, env.p_th))
        return torch.log2(1.0 + sinr(est["Hc"], W)).sum(-1)

    def direction_at(self, env, center, reference):
        with torch.enable_grad():
            positions = center.detach().requires_grad_(True)
            score = self.score(env, positions, reference)
            grad, = torch.autograd.grad(score.sum(), positions)
        direction = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        scale = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        if self.shared_gradient_scale:
            scale = scale.amax(dim=-2, keepdim=True)
        return direction / scale.clamp_min(1e-12), score.detach()

    def trials(self, env, center, direction, reference):
        for size in self.sizes:
            target = center + min(float(size), env.dmax) * direction
            placed, eta, rep = movement(env, target)
            yield target, placed, eta * self.score(env, placed, reference) - env.rho_rep * rep

    def candidates(self, env, direction, reference):
        yield from self.trials(env, env.T, direction, reference)

    def act(self, env, _obs) -> dict:
        if self.use_previous_beam and env.t == 0:
            return {"T_raw": None}
        reference = scale_to_power(env.W_prev.detach(), env.p_max) if self.use_previous_beam else None
        direction, hold = self.direction_at(env, env.T, reference)
        best_score, best_target = hold.detach(), env.T
        for target, _, estimate in self.candidates(env, direction, reference):
            better = estimate > best_score
            best_score = torch.where(better, estimate, best_score)
            best_target = torch.where(better[:, None, None], target, best_target)
        return {"T_raw": best_target}


class FreshBeamDirection(FixedBeamDirection):
    use_previous_beam = False

    def score(self, env, positions, _reference):
        est, W = beam_at(env, positions)
        return torch.log2(1.0 + sinr(est["Hc"], W)).sum(-1)


class RelativeGradientMotion(FreshBeamDirection):
    shared_gradient_scale = True


class TwoVirtualStepsMotion(FreshBeamDirection):
    def candidates(self, env, direction, reference):
        first_steps = self.trials(env, env.T, direction, reference)
        first_target, waypoint, waypoint_score = next(first_steps)
        yield first_target, waypoint, waypoint_score
        for target, placed, estimate in first_steps:
            better = estimate > waypoint_score
            waypoint = torch.where(better[:, None, None], placed, waypoint)
            waypoint_score = torch.where(better, estimate, waypoint_score)
            yield target, placed, estimate

        # The waypoint is virtual. The final repair and movement cost still use env.T.
        direction, _ = self.direction_at(env, waypoint, reference)
        yield from self.trials(env, waypoint, direction, reference)


def main() -> None:
    setup_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup-checkpoint", type=Path)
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
    if args.warmup_checkpoint:
        args.warmup_checkpoint = args.warmup_checkpoint.resolve(strict=True)
        baselines = {"warmup_motion_frozen_beam": cfg, "fixed_beam_direction": cfg,
                     "hold_frozen_beam": cfg, **baselines}

    def policy_for(name: str, settings: dict, target: torch.device):
        if name == "ppo_motion_frozen_beam":
            return load_policy(settings, run, model, target)
        if name == "warmup_motion_frozen_beam":
            return load_policy(settings, args.warmup_checkpoint.parent, args.warmup_checkpoint.name, target)
        if name == "fixed_beam_direction":
            return FixedBeamDirection(cfg["motion_warmup"]["probe_steps"])
        if name == "hold_frozen_beam":
            return HoldMotion()
        return GSFullPolicy(settings, target)

    for name, baseline in baselines.items():
        rates[name] = evaluate_point(baseline, policy_for(name, baseline, device), p_max, mu_a, episodes,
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
    rows = {name: {**common, "method": name, "R_bar": rate["R_bar"], "viol_rate": rate["viol_rate"],
                   "eta_mov_mean": rate["eta_mov_mean"], "chi_mean": rate["chi_mean"]}
            for name, rate in rates.items()}
    if args.warmup_checkpoint:
        rows["warmup_motion_frozen_beam"]["model_used"] = args.warmup_checkpoint.name
        selected = torch.load(run / model, map_location="cpu", weights_only=False)
        rows["ppo_motion_frozen_beam"]["selected_iteration"] = selected["iteration"]
    write_csv(run / "motion_rate_comparison.csv", list(rows.values()))
    for name, method_cfg in {"ppo_motion_frozen_beam": cfg, **baselines}.items():
        timing_cfg = copy.deepcopy(method_cfg)
        timing_cfg["eval"].update(eval_batch=1, profile_ap=True, timing_warmup_ep=timing_warmup)
        policy = policy_for(name, timing_cfg, cpu)
        t = evaluate_point(timing_cfg, policy, p_max, mu_a, timing_episodes, cpu, timing=True)
        rows[name].update(ap_total_ms_slot_batch1=t["ap_total_ms"], obs_ms_slot_batch1=t["ap_observation_ms"],
                          policy_ms_slot_batch1=t["policy_time_ms"], ap_step_ms_slot_batch1=t["ap_step_ms"])
        safe_print(f"TIMING {name} AP ms/slot={t['ap_total_ms']:.4f}")
    path = run / "motion_comparison.csv"
    write_csv(path, list(rows.values()))
    safe_print(f"COMPARISON output={path}")


if __name__ == "__main__":
    main()
