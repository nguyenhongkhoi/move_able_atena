"""Rank structured antenna moves and test joint motion/beam adaptation in MONET-FD."""
from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F

from agents.normalizer import RunningMeanStd
from beamforming_pilot import update_beamformer
from common.config_manager import add_common_args, config_from_args
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger, write_csv
from common.run_manager import RunDir
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from envs.beamforming import sinr
from evaluation import evaluate_point, run_info
from evaluate_motion_pilot import FreshBeamDirection
from train import save_ckpt
from warmup_motion import beam_at, movement


VARIANTS = ("rank_frozen", "rank_joint", "hold_adapt", "estimated_menu")
METRICS = ("R_bar", "R_bar_std", "R_bar_raw", "viol_rate", "chi_mean", "eta_mov_mean", "rep_frac", "chi_rate_loss")


class MotionCandidates(FreshBeamDirection):
    def __init__(self) -> None:
        super().__init__([0.02, 0.05, 0.10])

    def position_gradient(self, env: CovertMAEnv) -> torch.Tensor:
        with torch.enable_grad():
            positions = env.T.detach().requires_grad_(True)
            (grad,) = torch.autograd.grad(self.score(env, positions, None).sum(), positions)
        return torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)

    def propose(self, env: CovertMAEnv, gradient: torch.Tensor | None = None) -> list[torch.Tensor]:
        grad = self.position_gradient(env) if gradient is None else gradient
        magnitude = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
        unit = grad / magnitude.clamp_min(1e-12)
        relative = grad / magnitude.amax(dim=1, keepdim=True).clamp_min(1e-12)
        indices = magnitude.squeeze(-1).topk(max(1, env.N // 2), dim=1).indices
        sparse = torch.zeros_like(magnitude).scatter_(1, indices[..., None], 1.0) * unit
        perp = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
        steps = [size * unit for size in self.sizes]
        steps += [0.08 * relative, 0.06 * sparse, 0.12 * sparse,
                  0.04 * (unit + perp) / 2 ** 0.5, 0.04 * (unit - perp) / 2 ** 0.5]
        return [env.T, *(env.T + step for step in steps)]


class CandidateRanker(nn.Module):
    def __init__(self, obs_dim: int, antennas: int, width: int, device: torch.device) -> None:
        super().__init__()
        self.normalizer = RunningMeanStd(obs_dim, device)
        self.net = nn.Sequential(nn.Linear(obs_dim + 2 * antennas, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        features = self.normalizer.normalize(obs)[:, None].expand(-1, deltas.shape[1], -1)
        scores = self.net(torch.cat((features, deltas.flatten(2).float()), dim=-1)).squeeze(-1)
        return scores - scores[:, :1]


def pick(targets: list[torch.Tensor], index: torch.Tensor) -> torch.Tensor:
    stacked = torch.stack(targets, dim=1)
    return stacked[torch.arange(index.numel(), device=index.device), index]


class MotionPolicy:
    def __init__(self, variant: str, beam, menu: MotionCandidates, ranker: CandidateRanker | None) -> None:
        self.variant, self.beam, self.menu, self.ranker = variant, beam, menu, ranker
        self.needs_obs = ranker is not None

    def begin_point(self, env, _point) -> None:
        env.frozen_beamformer = self.beam

    def act(self, env, obs) -> dict:
        if self.variant == "hold_adapt":
            return {"T_raw": None}
        targets = self.menu.propose(env)
        if self.ranker is not None:
            deltas = (torch.stack(targets, dim=1) - env.T[:, None]) / env.dmax
            scores = self.ranker(obs, deltas)
        else:
            scores = [self.menu.score(env, env.T, None)]
            for raw in targets[1:]:
                placed, eta, rep = movement(env, raw)
                scores.append(eta * self.menu.score(env, placed, None) - env.rho_rep * rep)
            scores = torch.stack(scores, dim=1)
        return {"T_raw": pick(targets, scores.argmax(dim=1))}


def true_covert_rate(env: CovertMAEnv, positions: torch.Tensor) -> torch.Tensor:
    est, W = beam_at(env, positions)
    gamma, leakage, _, _ = env._true_slot_sinr_and_leakage(positions, W, est)
    rate = torch.log2(1.0 + gamma).sum(-1)
    return torch.where(leakage <= env.p_th * (1 + 1e-9), rate, 0.0)


@torch.no_grad()
def candidate_targets(env: CovertMAEnv, raw: list[torch.Tensor], weight: float) -> torch.Tensor:
    positions, scores = [env.T], [true_covert_rate(env, env.T)]
    for target in raw[1:]:
        placed, eta, rep = movement(env, target)
        positions.append(placed)
        scores.append(eta * true_covert_rate(env, placed) - env.rho_rep * rep)
    current = torch.stack(scores, dim=1)
    # Look ahead one slot at the proposed position without altering the live rollout or its RNG.
    if weight and env.t + 1 < env.N_s:
        slot = env.t
        try:
            env.t += 1
            future = torch.stack([true_covert_rate(env, pos) for pos in positions], dim=1)
        finally:
            env.t = slot
        current = (current + weight * future) / (1.0 + weight)
    return (current - current[:, :1]).float()


def ranked_action(env, obs, policy: MotionPolicy, optimizer, opts: dict):
    with torch.no_grad():
        raw = policy.menu.propose(env)
        deltas = (torch.stack(raw, dim=1) - env.T[:, None]) / env.dmax
        relative = candidate_targets(env, raw, opts["future_weight"])
        policy.ranker.normalizer.update(obs)
    fitted = policy.ranker(obs, deltas)
    errors = F.smooth_l1_loss(fitted[:, 1:], relative[:, 1:], reduction="none")
    weights = 1.0 + 2.0 * (relative[:, 1:] > 0.0)
    loss = (weights * errors).sum() / weights.sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.ranker.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        predicted = fitted.argmax(dim=1)
        best = relative.argmax(dim=1)
        random_index = torch.randint(len(raw), (env.B,), device=env.device)
        coin = torch.rand(env.B, device=env.device)
        chosen = torch.where(coin < opts["best_candidate_drive"], best, predicted)
        chosen = torch.where(coin >= 1.0 - opts["random_drive"], random_index, chosen)
        target = pick(raw, chosen)
        actual = relative.gather(1, predicted[:, None]).squeeze(1)
        oracle = relative.gather(1, best[:, None]).squeeze(1)
        stats = torch.stack((loss.detach(), actual.mean(), oracle.mean(), (oracle > 0).float().mean(),
                             (predicted == 0).float().mean()))
    return target, stats


def evaluate(cfg, policy, episodes: int, device: torch.device) -> dict:
    return evaluate_point(cfg, policy, cfg["power"]["summary_p_max_dBm"], cfg["csi"]["mu_a"],
                          episodes, device, timing=False)


def run_study(cfg: dict, variant: str, device: torch.device, smoke: bool) -> None:
    opts = cfg["motion_rank"]
    batch, rounds = (4, 2) if smoke else (opts["train_batch"], opts["rounds"])
    frozen_rounds = 0 if smoke else opts["frozen_rounds"]
    env = CovertMAEnv(cfg, n_envs=batch, device=device, seed=cfg["seed"], sampling_device="cpu")
    beam = env.frozen_beamformer
    do_beam = variant in ("rank_joint", "hold_adapt")
    if do_beam:
        beam.requires_grad_(True)
    beam_opt = torch.optim.AdamW(beam.parameters(), lr=opts["beam_lr"]) if do_beam else None
    ranker = None
    if variant in ("rank_frozen", "rank_joint"):
        ranker = CandidateRanker(env.obs_dim, env.N, opts["rank_width"], device).to(device)
    rank_opt = torch.optim.AdamW(ranker.parameters(), lr=opts["rank_lr"]) if ranker is not None else None
    policy = MotionPolicy(variant, beam, MotionCandidates(), ranker)
    env.skip_obs_features = not policy.needs_obs
    run = RunDir(cfg, str(device))
    run.meta.update(variant=variant, rank_params=sum(p.numel() for p in ranker.parameters()) if ranker else 0,
                    beam_params=sum(p.numel() for p in beam.parameters()), pga_inference=False)
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path}")
    ev = cfg["eval"]
    log = CSVLogger(run / "eval_log.csv")
    train_log = CSVLogger(run / "train_log.csv")
    best = None
    start = time.perf_counter()
    beam_steps = 0
    if variant != "estimated_menu":
        for round_id in range(rounds + 1):
            if round_id:
                obs = env.reset(seed=10000 + cfg["seed"] * rounds + round_id,
                                p_max_dBm=cfg["power"]["summary_p_max_dBm"])
                total = torch.zeros(5, device=device)
                for slot in range(env.N_s):
                    raw = None
                    if ranker is not None:
                        raw, stats = ranked_action(env, obs, policy, rank_opt, opts)
                        total += stats
                    if do_beam and round_id > frozen_rounds and slot % opts["beam_update_every"] == 0:
                        with torch.no_grad():
                            placed = env.T if raw is None else movement(env, raw)[0]
                            est = env.est_model(placed, normalize_users=True, aod_weight=env.aod_penalty_weight)
                            channels = env.truth(placed)["Hc"]
                            noise = env.user_noise(oracle=True)
                        update_beamformer(beam, beam_opt, env, est, channels, noise, opts["beam_leakage_penalty"])
                        beam_steps += 1
                    with torch.no_grad():
                        obs, _, _, _, _ = env.step_controls(T_raw=raw)
                loss, selected, ceiling, helpful, hold = (total / env.N_s).tolist()
                train_log.write({"round": round_id, "train_slots": round_id * batch * env.N_s,
                                 "beam_updates": beam_steps, "rank_loss": loss, "ranked_gain": selected,
                                 "menu_best_gain": ceiling, "menu_positive_frac": helpful, "ranked_hold_frac": hold})
            validation = evaluate(cfg, policy, ev["n_eval_ep_during_train"], device)
            rate, viol = validation["R_bar"], validation["viol_rate"]
            row = {"run_id": run.run_id, "round": round_id, "beam_updates": beam_steps,
                   **{key: validation[key] for key in METRICS}}
            log.write(row)
            safe_print(f"VALIDATION {variant} round={round_id} R_bar={rate:.5f} viol={viol:.4%} beam_updates={beam_steps}")
            # Prefer feasible checkpoints, then the highest paired validation rate.
            key = (viol <= ev.get("best_requires_viol_le", 0.01), rate)
            if best is None or key > best:
                best = key
                save_ckpt(run / "best_model.pt", beamformer=beam.state_dict(), round=round_id, beam_updates=beam_steps,
                          projection_ridge=beam.projection_ridge, residual_scale=beam.residual_scale,
                          ranker=ranker.state_dict() if ranker is not None else None,
                          obs_rms=ranker.normalizer.state_dict() if ranker is not None else None)
        save_ckpt(run / "last_model.pt", beamformer=beam.state_dict(), round=rounds, beam_updates=beam_steps,
                  projection_ridge=beam.projection_ridge, residual_scale=beam.residual_scale,
                  ranker=ranker.state_dict() if ranker is not None else None,
                  obs_rms=ranker.normalizer.state_dict() if ranker is not None else None)
        selected = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
        beam.load_state_dict(selected["beamformer"])
        if ranker is not None:
            ranker.load_state_dict(selected["ranker"])
            ranker.normalizer.load_state_dict(selected["obs_rms"])
        selected_round = selected["round"]
        selected_beam_steps = selected["beam_updates"]
    else:
        selected_round = selected_beam_steps = 0
    beam.requires_grad_(False)
    final = evaluate(cfg, policy, ev["n_eval_ep_final"], device)
    row = {**run_info(cfg, run), "method": variant, "selected_round": selected_round,
           "selected_beam_updates": selected_beam_steps, "beam_updates_total": beam_steps,
           "p_max_dBm": cfg["power"]["summary_p_max_dBm"], "P_J_dBm": cfg["monet"]["P_J_dBm"],
           "n_episodes": ev["n_eval_ep_final"], **{key: final[key] for key in METRICS},
           "seconds": time.perf_counter() - start}
    write_csv(run / "summary.csv", [row])
    run.finish()
    safe_print(f"FINAL {variant} R_bar={row['R_bar']:.5f} viol={row['viol_rate']:.4%}")


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_motion_ranked_joint.yaml", experiment="monet_fd")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    args = parser.parse_args()
    if args.resume:
        parser.error("Start a new pilot run")
    cfg = config_from_args(args)
    ev, env = cfg["eval"], cfg["env"]
    if (cfg["experiment"] != "monet_fd" or not cfg["monet"]["data_jamming"]
            or ev["qimarl_split"] != "validation" or ev["channel_sampling"] != "cpu"
            or env["obs_grad"] or env["obs_target"] or cfg["time"]["keep_positions"]):
        parser.error("Use the paired MONET-FD validation protocol without PGA features")
    cfg["algo"] = f"motion_{args.variant}"
    set_global_seed(cfg["seed"])
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - cfg["runtime"]["cuda_reserve_mib"] * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(budget / total, index)
    run_study(cfg, args.variant, device, args.smoke_test)


if __name__ == "__main__":
    main()
