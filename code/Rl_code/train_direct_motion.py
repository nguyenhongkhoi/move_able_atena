"""Train a categorical PPO movement actor with a shared frozen MONET beamformer."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from agents.gae import compute_gae
from agents.normalizer import RunningMeanStd
from common.logger import write_csv
from common.seed import resolve_device, set_global_seed
from evaluate_virtual_aod import make_environment
from networks.direct_motion import (
    ACTION_DIM, METHODS, MovementActor, MovementCritic, check_environment, greedy_target,
    motion_context, movement_target,
)


AOD_GRID = (0., .05, .10, .15, .20)
REWARD_SCALE = 10.
PPO_CLIP = .2


@torch.no_grad()
def collect(env, obs, steps, actor, critic, normalizer, strata):
    raw, observations, geometry, actions, log_probs, rewards, values, dones = ([] for _ in range(8))
    for _ in range(steps):
        features, direction, relative = motion_context(env)
        normalized = normalizer.normalize(obs)
        dist = Categorical(logits=actor(normalized, features))
        choice = dist.sample()
        raw.append(obs)
        observations.append(normalized)
        geometry.append(features)
        actions.append(choice)
        log_probs.append(dist.log_prob(choice))
        values.append(critic(normalized, features))
        target = movement_target(env, choice, direction, relative)
        obs, _, _, done, info = env.step_controls(T_raw=target)
        rewards.append(info["R_sum_covert"].float())
        dones.append(torch.full_like(rewards[-1], float(done)))

    last_value = torch.zeros_like(values[-1])
    if not done:
        features, _, _ = motion_context(env)
        last_value = critic(normalizer.normalize(obs), features)
    reward = torch.stack(rewards)
    advantage, returns = compute_gae(reward / REWARD_SCALE, torch.stack(values), last_value,
                                     torch.stack(dones), gamma=.99, lam=.95)
    advantage = advantage.reshape(steps, strata, -1)
    advantage = ((advantage - advantage.mean(dim=(0, 2), keepdim=True))
                 / advantage.std(dim=(0, 2), unbiased=False, keepdim=True).clamp_min(1e-6))
    fields = (torch.cat(observations), torch.cat(geometry), torch.cat(actions), torch.cat(log_probs),
              advantage.flatten(), returns.flatten())
    return fields, torch.cat(raw), reward.reshape(steps, strata, -1).mean(dim=(0, 2)).tolist()


def optimize(args, batch, actor, critic, optimizer):
    obs, geometry, action, old_logp, advantage, returns = batch
    stats = []
    epochs_done = 0
    for _ in range(args.epochs):
        permutation = torch.randperm(len(obs), device=obs.device)
        for idx in permutation.split(args.minibatch):
            dist = Categorical(logits=actor(obs[idx], geometry[idx]))
            log_ratio = dist.log_prob(action[idx]) - old_logp[idx]
            ratio = log_ratio.exp()
            policy_loss = -torch.minimum(ratio * advantage[idx],
                                         ratio.clamp(1. - PPO_CLIP, 1. + PPO_CLIP) * advantage[idx]).mean()
            value_loss = F.mse_loss(critic(obs[idx], geometry[idx]), returns[idx])
            entropy = dist.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            (policy_loss + .5 * value_loss - .01 * entropy).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            approx_kl = ((ratio - 1.) - log_ratio).mean().detach()
            stats.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach(), approx_kl)))
        epochs_done += 1
        if args.target_kl is not None:
            with torch.no_grad():
                new_logp = Categorical(logits=actor(obs, geometry)).log_prob(action)
                log_ratio = new_logp - old_logp
                rollout_kl = (log_ratio.expm1() - log_ratio).mean().item()
            if rollout_kl > args.target_kl:
                break
    return torch.stack(stats).mean(dim=0).tolist(), epochs_done


@torch.no_grad()
def validate(args, env, actor, normalizer, update):
    rows = []
    for mu in args.validation_mu:
        env.mon_cfg["virtual_aod_mu"] = mu
        totals = env.T.new_zeros(4)
        for index in range(args.val_episodes // args.batch):
            obs = env.reset(seed=args.validation_seed_base + index, p_max_dBm=30., mu_a=0., keep_positions=False)
            for _ in range(args.val_slots or env.N_s):
                target = greedy_target(actor, normalizer, env, obs)
                obs, _, _, _, info = env.step_controls(T_raw=target)
                totals += torch.stack((info["R_sum_covert"], info["viol"].double(),
                                       info["eta_mov"], info["chi"])).sum(dim=1)
        if not totals.isfinite().all():
            raise RuntimeError(f"Nonfinite validation metrics at update {update}, mu={mu}")
        rate, viol, eta, chi = (totals / (args.val_episodes * (args.val_slots or env.N_s))).tolist()
        rows.append(dict(update=update, mu=mu, episodes=args.val_episodes, seed_base=args.validation_seed_base,
                         mean_covert_sum_rate=rate, viol_rate=viol, eta_mov_mean=eta, chi_mean=chi))
    return rows


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--train-seed-base", type=int, default=300000)
    parser.add_argument("--validation-seed-base", type=int, default=200000)
    parser.add_argument("--train-mu", type=float, nargs="+", default=AOD_GRID)
    parser.add_argument("--validation-mu", type=float, nargs="+", default=AOD_GRID)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--val-episodes", type=int, default=200)
    parser.add_argument("--validate-every", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mix-aod", action="store_true", help="Include equal numbers of all train AoDs in each rollout")
    parser.add_argument("--target-kl", type=float, help="Stop PPO epochs once the rollout KL exceeds this value")
    parser.add_argument("--train-slots", type=int)
    parser.add_argument("--val-slots", type=int)
    args = parser.parse_args()
    if min(args.updates, args.batch, args.val_episodes, args.validate_every, args.epochs, args.minibatch) < 1:
        parser.error("PPO and validation sizes must be positive")
    if (args.val_episodes % args.batch or not 0. < args.lr
            or not all(0. <= mu <= .35 for mu in (*args.train_mu, *args.validation_mu))):
        parser.error("Validation episodes must be divisible by batch, lr > 0 and mu in [0, .35]")
    if args.mix_aod and (len(set(args.train_mu)) != len(args.train_mu) or args.batch % len(args.train_mu)):
        parser.error("Mixed AoD requires distinct train levels and a batch divisible by their count")
    if args.target_kl is not None and not 0. < args.target_kl < float("inf"):
        parser.error("Target KL must be finite and positive")
    train_seeds = range(args.train_seed_base, args.train_seed_base + args.updates)
    validation_seeds = range(args.validation_seed_base, args.validation_seed_base + args.val_episodes // args.batch)
    if max(train_seeds.start, validation_seeds.start) < min(train_seeds.stop, validation_seeds.stop):
        parser.error("Training and validation seed ranges overlap")

    device = resolve_device(args.device)
    set_global_seed(args.train_seed)
    env, cfg = make_environment(args, args.method, args.train_mu[0], device)
    check_environment(env)
    beamformer = Path(cfg["env"]["frozen_beamformer_checkpoint"])
    beamformer_sha256 = hashlib.sha256(beamformer.read_bytes()).hexdigest()
    for slots in (args.train_slots, args.val_slots):
        if slots is not None and not 1 <= slots <= env.N_s:
            parser.error("Slot limits must be within the episode")
    critic = MovementCritic(env.obs_dim).to(device)
    actor = MovementActor(env.obs_dim, args.method).to(device)
    normalizer = RunningMeanStd(env.obs_dim, device)
    optimizer = torch.optim.Adam((*actor.parameters(), *critic.parameters()), lr=args.lr)
    set_global_seed(args.train_seed)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), actor_params=parameter_count(actor), head_params=parameter_count(actor.head),
                critic_params=parameter_count(critic), act_dim=ACTION_DIM, obs_dim=env.obs_dim,
                reward_scale=REWARD_SCALE, channel_sampling="cpu", beamformer_sha256=beamformer_sha256,
                N=env.N, K=env.K,
                p_max_dBm=30, P_J_dBm=20, training_slots=args.train_slots or env.N_s,
                validation_slots=args.val_slots or env.N_s)
    (args.out / "meta.json").write_text(json.dumps(meta, default=str, indent=2) + "\n", encoding="utf-8")
    print(f"META {args.method} act_dim={ACTION_DIM} actor={meta['actor_params']} critic={meta['critic_params']}",
          flush=True)

    train_log, train_by_aod, eval_log = [], [], []
    best_key = None
    conditions = list(args.train_mu)
    per_episode_mu = None
    if args.mix_aod:
        per_episode_mu = torch.tensor(conditions, device=env.sampling_device, dtype=torch.float64)
        per_episode_mu = per_episode_mu.repeat_interleave(args.batch // len(conditions))
    schedule = random.Random(args.train_seed)
    for update, seed in enumerate(train_seeds, 1):
        if args.mix_aod:
            active_conditions = conditions
        else:
            offset = (update - 1) % len(conditions)
            if offset == 0:
                schedule.shuffle(conditions)
            active_conditions = [conditions[offset]]
            env.mon_cfg["virtual_aod_mu"] = active_conditions[0]
        obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False, virtual_aod_mu=per_episode_mu)
        if update == 1:
            normalizer.update(obs)
        data, raw, rates = collect(env, obs, args.train_slots or env.N_s, actor, critic, normalizer,
                                   len(active_conditions))
        (policy_loss, value_loss, entropy, approx_kl), epochs_done = optimize(args, data, actor, critic, optimizer)
        rate = sum(rates) / len(rates)
        mu = "mixed" if args.mix_aod else active_conditions[0]
        train_log.append(dict(update=update, seed=seed, mu=mu, mean_covert_sum_rate=rate, policy_loss=policy_loss,
                              value_loss=value_loss, entropy=entropy, approx_kl=approx_kl, epochs_done=epochs_done))
        write_csv(args.out / "train_log.csv", train_log)
        if args.mix_aod:
            train_by_aod.extend(dict(update=update, seed=seed, mu=level, episodes=args.batch // len(active_conditions),
                                     mean_covert_sum_rate=level_rate)
                                for level, level_rate in zip(active_conditions, rates))
            write_csv(args.out / "train_by_aod.csv", train_by_aod)
        print(f"UPDATE {update}/{args.updates} mu={mu} rate={rate:.5f} ppo_epochs={epochs_done}", flush=True)
        if update % args.validate_every == 0 or update == args.updates:
            actor.eval()
            rows = validate(args, env, actor, normalizer, update)
            actor.train()
            eval_log.extend(rows)
            write_csv(args.out / "eval_log.csv", eval_log)
            score = sum(row["mean_covert_sum_rate"] for row in rows) / len(rows)
            violations = max(row["viol_rate"] for row in rows)
            key = (violations == 0., score if violations == 0. else -violations, score)
            state = dict(method=args.method, train_seed=args.train_seed, observation_dim=env.obs_dim,
                         beamformer_sha256=beamformer_sha256,
                         actor=actor.state_dict(), critic=critic.state_dict(), obs_rms=normalizer.state_dict(),
                         update=update, validation=rows)
            torch.save(state, args.out / "last.pt")
            if best_key is None or key > best_key:
                best_key = key
                torch.save(state, args.out / "best.pt")
                (args.out / "best.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            print(f"VALIDATION {update} rate={score:.5f} max_viol={violations:.6f}", flush=True)
        normalizer.update(raw)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
