"""Compare the 72-action bank and frozen policies from the same MONET states."""

import argparse
import copy
import hashlib
from pathlib import Path
from statistics import fmean

import torch

from common.logger import write_csv
from evaluate_virtual_aod import make_environment, paired_row
from networks.direct_motion import ACTION_DIM, DirectMotionPolicy, motion_context, movement_target
from networks.fourier_cache_motion import FourierCachePolicy
from study_fourier_physics_features import make_ranker, rank_action


@torch.no_grad()
def rollout(env, target, follower, horizon):
    # Trajectories use the same pre-generated channels and interference.
    branch = copy.copy(env)
    obs, _, _, _, info = branch.step_controls(T_raw=target)
    first = info["R_sum_covert"]
    total = first.clone()
    for _ in range(1, horizon):
        obs, _, _, _, info = branch.step_controls(T_raw=follower.act(branch, obs))
        total += info["R_sum_covert"]
    return torch.stack((first, total / horizon), dim=-1)


@torch.no_grad()
def evaluate_state(env, obs, policies, physics, ranker, horizon):
    geometry, direction, relative = motion_context(env)
    choices = {method: policy.actor(policy.normalizer.normalize(obs), geometry).argmax(dim=1)
               for method, policy in policies.items()}
    follower = policies["direct_mlp"]
    bank = torch.stack([
        rollout(env, movement_target(env, torch.full_like(choices["direct_mlp"], index), direction, relative),
                follower, horizon)
        for index in range(ACTION_DIM)
    ], dim=1)
    physics_target, _ = rank_action(env, physics, obs, ranker, "physics")
    fourier = rollout(env, physics_target, follower, horizon)
    if not (bank.isfinite().all() and fourier.isfinite().all()):
        raise RuntimeError(f"Nonfinite rates at slot {env.t}")
    oracle, best = bank.max(dim=1)
    row = torch.arange(env.B, device=env.device)
    chosen = {method: bank[row, ids] for method, ids in choices.items()}
    hold = bank[:, 0]
    follow_target = movement_target(env, choices["direct_mlp"], direction, relative)
    return oracle, best, chosen, choices, hold, fourier, follow_target


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["mu"], row["horizon"]), []).append(row)
    summaries, pairs = [], []
    for (mu, horizon), group in groups.items():
        keys = ("oracle", "fourier", "hold", "direct_mlp", "direct_vqc", "oracle_minus_fourier",
                "direct_mlp_regret", "direct_vqc_regret", "oracle_within_005")
        episodes = {}
        for row in group:
            episodes.setdefault((row["seed"], row["instance"]), []).append(row)
        summaries.append(dict(mu=mu, horizon=horizon, states=len(group), episodes=len(episodes),
                              **{key: fmean(row[key] for row in group) for key in keys}))
        # Average sampled states within each episode before paired resampling.
        history = {(method, mu): {episode: fmean(row[method] for row in samples)
                                  for episode, samples in episodes.items()}
                   for method in ("oracle", "fourier", "direct_mlp", "direct_vqc")}
        for target, reference in (("oracle", "fourier"), ("oracle", "direct_mlp"), ("oracle", "direct_vqc")):
            pairs.append(dict(horizon=horizon, **paired_row(history, target, mu, reference, mu)))
    return summaries, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--rankers", required=True, type=Path)
    parser.add_argument("--direct-mlp-checkpoint", required=True, type=Path)
    parser.add_argument("--direct-vqc-checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mu", nargs="+", type=float, default=(0., .05))
    parser.add_argument("--slots", nargs="+", type=int, default=(0, 15, 45, 90))
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed-base", type=int, default=200000)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if (min(args.threads, args.batch, args.episodes) < 1 or args.horizon < 2
            or args.episodes % args.batch or not all(0. <= mu <= .35 for mu in args.mu)):
        parser.error("Use valid virtual AoDs, positive settings, horizon >= 2, and complete batches")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    saved = torch.load(args.rankers, map_location="cpu", weights_only=True)
    ranker = make_ranker(saved["input_dim"]).eval()
    ranker.load_state_dict(saved["models"]["physics"])

    rows = []
    for mu in sorted(set(args.mu)):
        env, cfg = make_environment(args, "physics", mu, device)
        if not all(0 <= slot <= env.N_s - args.horizon for slot in args.slots):
            parser.error("Sampled slots must leave enough time for the requested horizon")
        beamformer = Path(cfg["env"]["frozen_beamformer_checkpoint"])
        sha = hashlib.sha256(beamformer.read_bytes()).hexdigest()
        policies = {method: DirectMotionPolicy(env, getattr(args, f"{method}_checkpoint"), method, args.train_seed, sha)
                    for method in ("direct_mlp", "direct_vqc")}
        physics = FourierCachePolicy(env, args.checkpoint_dir)
        print(f"AUDIT_START mu={mu:g} seed_base={args.seed_base} episodes={args.episodes} horizon={args.horizon}",
              flush=True)
        for batch in range(args.episodes // args.batch):
            seed = args.seed_base + batch
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
            for slot in range(max(args.slots) + 1):
                if slot not in args.slots:
                    target = policies["direct_mlp"].act(env, obs)
                else:
                    oracle, best, chosen, choices, hold, fourier, target = evaluate_state(
                        env, obs, policies, physics, ranker, args.horizon)
                    for column, horizon in enumerate((1, args.horizon)):
                        for instance in range(env.B):
                            v = oracle[instance, column].item()
                            ref = fourier[instance, column].item()
                            mlp = chosen["direct_mlp"][instance, column].item()
                            vqc = chosen["direct_vqc"][instance, column].item()
                            rows.append(dict(mu=mu, horizon=horizon, seed=seed, instance=instance, slot=slot,
                                             oracle=v, fourier=ref, hold=hold[instance, column].item(),
                                             direct_mlp=mlp, direct_vqc=vqc, oracle_minus_fourier=v-ref,
                                             direct_mlp_regret=v-mlp, direct_vqc_regret=v-vqc,
                                             oracle_within_005=int(v >= ref - .05),
                                             oracle_choice=best[instance, column].item(),
                                             mlp_choice=choices["direct_mlp"][instance].item(),
                                             vqc_choice=choices["direct_vqc"][instance].item()))
                    print(f"AUDIT_STATE mu={mu:g} batch={batch + 1}/{args.episodes // args.batch} slot={slot}",
                          flush=True)
                obs, _, _, _, _ = env.step_controls(T_raw=target)
            write_csv(args.out / "states.csv", rows)
            summaries, pairs = summarize(rows)
            write_csv(args.out / "summary.csv", summaries)
            write_csv(args.out / "paired.csv", pairs)
    print("AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
