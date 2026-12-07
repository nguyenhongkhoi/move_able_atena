"""Train a solver-free SAC policy for MONET with the shared covert projection."""

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from agents.normalizer import RunningMeanStd
from common.config_manager import save_yaml
from common.logger import CSVLogger
from common.paths import BASELINE_DIR
from common.seed import resolve_device, set_global_seed
from evaluate_virtual_aod import make_environment
from networks.mlp import QNet, mlp

sys.path.insert(0, str(BASELINE_DIR))
from hung_td3.td3 import ReplayBuffer


class SACActor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = mlp(obs_dim, [256, 256], 2 * act_dim, act="relu")

    def forward(self, obs, *, sample=False):
        mean, log_std = self.actor(obs).chunk(2, dim=-1)
        if not sample:
            return mean.tanh()
        log_std = log_std.clamp(-5., 2.)
        noise = torch.randn_like(mean)
        raw = mean + noise * log_std.exp()
        log_prob = -.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        correction = 2 * (math.log(2.) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (log_prob - correction).sum(-1)


class SACPolicy:
    def __init__(self, env):
        self.actor = SACActor(env.obs_dim, env.act_dim).to(env.device)
        self.obs_rms = RunningMeanStd(env.obs_dim, env.device)

    @torch.no_grad()
    def act(self, env, obs):
        return self.actor(self.obs_rms.normalize(obs))


def load_sac_policy(checkpoint, env, seed):
    saved = torch.load(checkpoint, map_location=env.device, weights_only=True)
    if (saved["seed"], saved["N"], saved["K"]) != (seed, env.N, env.K):
        raise ValueError("SAC checkpoint seed or dimensions differ from the evaluation")
    policy = SACPolicy(env)
    policy.actor.load_state_dict(saved["actor"])
    policy.obs_rms.load_state_dict(saved["obs_rms"])
    policy.actor.eval().requires_grad_(False)
    return policy


class SACTrainer:
    def __init__(self, env):
        self.policy = SACPolicy(env)
        self.q = nn.ModuleList(QNet(env.obs_dim, env.act_dim, [256, 256], "relu")
                               for _ in range(2)).to(env.device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(.2), device=env.device))
        self.actor_opt = torch.optim.Adam(self.policy.actor.parameters(), lr=3e-4)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=3e-4)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.entropy_target = -env.act_dim

    def update(self, batch):
        norm = self.policy.obs_rms.normalize
        obs, next_obs = norm(batch["o"]), norm(batch["o2"])
        actor = self.policy.actor
        with torch.no_grad():
            next_action, next_logp = actor(next_obs, sample=True)
            q1, q2 = (q(next_obs, next_action) for q in self.target)
            alpha = self.log_alpha.exp()
            target = batch["r"] + .99 * (1 - batch["d"]) * (torch.minimum(q1, q2) - alpha * next_logp)
        critic_loss = sum(F.mse_loss(q(obs, batch["a"]), target) for q in self.q)
        self.q_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.q_opt.step()

        action, logp = actor(obs, sample=True)
        self.q.requires_grad_(False)
        q1, q2 = (q(obs, action) for q in self.q)
        actor_loss = (alpha * logp - torch.minimum(q1, q2)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self.q.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.entropy_target)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for target_parameter, parameter in zip(self.target.parameters(), self.q.parameters()):
                target_parameter.lerp_(parameter, .005)
        return critic_loss.detach(), actor_loss.detach()


@torch.no_grad()
def validation(policy, env, args):
    measures = torch.zeros(2, device=env.device, dtype=torch.float64)
    for offset in range(args.validation_batches):
        obs = env.reset(seed=args.validation_seed_base + offset, p_max_dBm=30., mu_a=0., keep_positions=False)
        for _ in range(args.slots):
            obs, _, _, _, info = env.step(policy.act(env, obs))
            measures += torch.stack((info["R_sum_covert"].mean(), info["viol"].double().mean()))
    return (measures / (args.validation_batches * args.slots)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-seed", required=True, type=int)
    parser.add_argument("--antennas", default=6, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", default=60, type=int)
    parser.add_argument("--slots", default=150, type=int)
    parser.add_argument("--rounds", default=50, type=int)
    parser.add_argument("--validation-batches", default=1, type=int)
    parser.add_argument("--validation-every", default=5, type=int)
    parser.add_argument("--validation-seed-base", default=610000, type=int)
    parser.add_argument("--warmup", default=12000, type=int)
    parser.add_argument("--updates-per-slot", default=4, type=int)
    args = parser.parse_args()
    if min(args.batch, args.slots, args.rounds, args.validation_batches,
           args.validation_every, args.updates_per_slot) < 1 or args.slots > 150:
        parser.error("Episode length and batch, training, and validation budgets must be positive and valid")
    device = resolve_device(args.device)
    set_global_seed(args.train_seed)
    env, cfg = make_environment(args, "sac_mlp", .05, device)
    val_args = copy.copy(args)
    val_args.batch = min(20, args.batch)
    val_env, _ = make_environment(val_args, "sac_mlp", .05, device)
    trainer = SACTrainer(env)
    replay = ReplayBuffer(env.obs_dim, env.act_dim, 300_000, store_device=device)
    cfg["sac"] = {key: value for key, value in vars(args).items() if key != "out"}
    cfg["seed"] = args.train_seed
    args.out.mkdir(parents=True, exist_ok=False)
    save_yaml(cfg, args.out / "config.yaml")
    train_log = CSVLogger(args.out / "train_log.csv")
    val_log = CSVLogger(args.out / "validation.csv")
    save_yaml(dict(obs_dim=env.obs_dim, act_dim=env.act_dim,
                   actor_params=sum(p.numel() for p in trainer.policy.actor.parameters()),
                   critic_params=sum(p.numel() for p in trainer.q.parameters())), args.out / "meta.yaml")
    best = (-math.inf, -math.inf)
    steps = 0
    start = time.perf_counter()
    for iteration in range(1, args.rounds + 1):
        obs = env.reset(seed=700000 + 1000 * args.train_seed + iteration,
                        p_max_dBm=30., mu_a=0., keep_positions=False)
        rate_sum = torch.zeros((), device=device)
        losses = []
        for slot in range(args.slots):
            with torch.no_grad():
                trainer.policy.obs_rms.update(obs)
                if steps < args.warmup:
                    action = 2 * torch.rand((env.B, env.act_dim), device=device) - 1
                else:
                    action, _ = trainer.policy.actor(trainer.policy.obs_rms.normalize(obs), sample=True)
                next_obs, _, _, done, info = env.step(action)
                reward = info["R_sum_covert"].float()
                terminal = torch.full_like(reward, float(done or slot + 1 == args.slots))
                replay.add(obs, action, reward, next_obs, terminal)
                rate_sum += reward.mean()
            steps += env.B
            if steps >= args.warmup and len(replay) >= 256:
                for _ in range(args.updates_per_slot):
                    losses.append(torch.stack(trainer.update(replay.sample(256, device))))
            obs = next_obs
        q_loss, actor_loss = torch.stack(losses).mean(0).tolist() if losses else (0., 0.)
        mean_rate = rate_sum.item() / args.slots
        if not all(map(math.isfinite, (mean_rate, q_loss, actor_loss))):
            raise RuntimeError("SAC training produced nonfinite metrics")
        elapsed = time.perf_counter() - start
        train_log.write(dict(iteration=iteration, env_steps=steps, elapsed_s=elapsed, rate=mean_rate,
                             critic_loss=q_loss, actor_loss=actor_loss, alpha=trainer.log_alpha.exp().item()))
        print(f"SAC round={iteration}/{args.rounds} steps={steps} rate={mean_rate:.5f} elapsed={elapsed:.1f}s", flush=True)
        if iteration % args.validation_every == 0 or iteration == args.rounds:
            rate, viol = validation(trainer.policy, val_env, args)
            if not all(map(math.isfinite, (rate, viol))):
                raise RuntimeError("SAC validation produced nonfinite metrics")
            quality = (float(viol <= 1e-6), rate)
            selected = quality > best
            if selected:
                best = quality
                torch.save(dict(actor=trainer.policy.actor.state_dict(), obs_rms=trainer.policy.obs_rms.state_dict(),
                                N=env.N, K=env.K, seed=args.train_seed, iteration=iteration),
                           args.out / "best_model.pt")
            val_log.write(dict(iteration=iteration, seed_base=args.validation_seed_base,
                               rate=rate, viol_rate=viol, selected=selected))
            print(f"SAC validation round={iteration} rate={rate:.5f} viol={viol:.5%}", flush=True)


if __name__ == "__main__":
    main()
