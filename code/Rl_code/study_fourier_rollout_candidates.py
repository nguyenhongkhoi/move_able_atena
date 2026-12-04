"""Audit candidate geometry and learn filtered moves with actual rollout labels."""

import argparse
import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import CSVLogger, write_csv
from study_fourier_motion_tuning import REFERENCE
from study_fourier_position_map import MapStudy, MappedMotion
from study_motion_mask_proposers import CONDITIONS, ProposedMotion
from study_motion_ranked_joint import movement, pick
from study_ranked_beam_width import BeamWidth


VARIANTS = ("oracle_inventory", "rollout_proposer")
HORIZON = 3
DISCOUNT = .9
MIN_GAIN = .10
LOCAL_RATE_GUARD = .20
CHECKS = 2
CANDIDATES = ("original", "hold", "shorter", "longer", "turn_left", "turn_right",
              "strong_pair", "opposite_left", "opposite_right")


def geometry(env, original, gradient):
    """Produce raw layouts, each in the same frame as the Fourier incumbent."""
    delta = original - env.T
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    local = torch.where(delta.norm(dim=-1, keepdim=True) > 1e-8, delta, .07 * direction)
    across = torch.stack((-local[..., 1], local[..., 0]), dim=-1)
    parity = (1 - 2 * (torch.arange(env.N, device=env.device) % 2))[None, :, None]
    leading = gradient.norm(dim=-1).topk(2, dim=1).indices
    active = env.T.new_zeros((env.B, env.N)).scatter_(1, leading, 1.)[..., None]
    return [
        original, env.T, env.T + .60 * local, env.T + 1.55 * local,
        env.T + .85 * local + .60 * across, env.T + .85 * local - .60 * across,
        env.T + .12 * active * direction,
        env.T + local + .60 * parity * across, env.T + local - .60 * parity * across,
    ]


@torch.no_grad()
def evaluate_branches(env, targets, continuation, verify=False):
    """Score one alternative action, then let Fourier continue from that state."""
    initial = (env.t, env.T, env.cqi, env.W_prev)
    if verify:
        rng_state = env.gen.get_state().clone()
    horizon = min(HORIZON, env.N_s - env.t)
    first, returns = [], []
    for target in targets:
        branch = copy.copy(env)
        obs, _, _, _, info = branch.step_controls(T_raw=target)
        first.append(info["R_sum_covert"])
        total = first[-1].clone()
        for offset in range(1, horizon):
            control = continuation.act(branch, obs)
            obs, _, _, _, info = branch.step_controls(**control)
            total += (DISCOUNT ** offset) * info["R_sum_covert"]
        returns.append(total / sum(DISCOUNT ** t for t in range(horizon)))
    if verify:
        assert env.t == initial[0] and env.T is initial[1] and env.cqi is initial[2] and env.W_prev is initial[3]
        torch.testing.assert_close(env.gen.get_state(), rng_state)
    return torch.stack(first, dim=1), torch.stack(returns, dim=1)


class RolloutAdvantage(nn.Module):
    def __init__(self, antennas):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(72 + 5 * antennas, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features).squeeze(-1)


class RolloutMotion(MappedMotion):
    checks = CHECKS
    minimum_gain = MIN_GAIN
    rate_guard = LOCAL_RATE_GUARD

    def __init__(self, base, proposer, env, model):
        super().__init__(base, proposer, env, "cache_exact")
        self.model = model

    def candidates(self, env, original, gradient):
        return geometry(env, original, gradient)

    def features(self, env, obs, gradient, targets):
        directions = F.normalize(gradient, dim=-1, eps=1e-12)
        inputs = torch.cat((self.base.ranker.normalizer.normalize(obs),
                            directions.flatten(1).float()), dim=1)
        angles = torch.pi * self.proposer.encoder(inputs).tanh()
        context = torch.cat((angles, angles.sin(), angles.cos(),
                             gradient.norm(dim=-1).float().log1p()), dim=1)
        deltas = ((torch.stack(targets, dim=1) - env.T[:, None]) / env.dmax).flatten(2).float()
        n = len(targets) - 1
        return torch.cat((context[:, None].expand(-1, n, -1),
                          deltas[:, :1].expand(-1, n, -1), deltas[:, 1:]), dim=-1)

    def select(self, env, original, baseline_score, targets, features):
        advantages = self.model(features)
        values, indexes = advantages.topk(self.checks, dim=1)
        # A candidate must pass the learned advantage and the current CSI guard.
        # Use the original action whenever all checked candidates fail.
        selected = original
        best_advantage = values.new_full((env.B,), self.minimum_gain)
        eligible_slots = torch.zeros(env.B, device=env.device, dtype=torch.bool)
        original_position = movement(env, original)[0]
        for i in range(self.checks):
            eligible = values[:, i] > best_advantage
            if not bool(eligible.any()):
                break
            raw = pick(targets[1:], indexes[:, i])
            raw = torch.where(eligible[:, None, None], raw, original)
            physical = movement(env, raw)[0]
            eligible &= (physical - original_position).abs().amax(dim=(-2, -1)) > 1e-6
            if not bool(eligible.any()):
                continue
            score, _ = self.score(env, raw, extra=True)
            change = eligible & (score >= baseline_score - self.rate_guard)
            selected = torch.where(change[:, None, None], raw, selected)
            best_advantage = torch.where(change, values[:, i], best_advantage)
            eligible_slots |= eligible
        self.extra_slots += eligible_slots.sum()
        self.changed += (best_advantage > self.minimum_gain).sum()
        return selected

    def act(self, env, obs):
        gradient, original, score, _ = self.baseline(env, obs)
        targets = self.candidates(env, original, gradient)
        features = self.features(env, obs, gradient, targets)
        return {"T_raw": self.select(env, original, score, targets, features)}


class RolloutStudy(MapStudy):
    def __init__(self, args):
        super().__init__(args)
        torch.manual_seed(0)
        self.model = RolloutAdvantage(self.cfg["system"]["N"]).to(self.device)

    def setup(self, method, condition, batch):
        if method != "rollout_proposer":
            return super().setup(method, condition, batch)
        env, base = BeamWidth.setup(self, "rank256+base", condition, batch)
        policy = RolloutMotion(base, self.proposer, env, self.model)
        self.active_policy = policy
        return env, policy

    def label_slot(self, slot, seed, training):
        return slot % (10 if training else 15) == seed % (2 if self.args.smoke else 5)

    def collect_states(self, condition, seed_range, *, training, round_id=0):
        batch = 2 if self.args.smoke else (24 if training else self.batch)
        env, policy = self.setup("rollout_proposer", condition, batch)
        continuation = ProposedMotion(policy.base, self.proposer)
        for seed in seed_range:
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for slot in range(4 if self.args.smoke else env.N_s):
                with torch.no_grad():
                    gradient, original, score, _ = policy.baseline(env, obs)
                    targets = policy.candidates(env, original, gradient)
                    features = policy.features(env, obs, gradient, targets) if training else None
                    target = original if not training or round_id == 0 else policy.select(
                        env, original, score, targets, features)
                    if self.label_slot(slot, seed, training):
                        first, returns = evaluate_branches(env, targets, continuation, verify=self.args.smoke)
                        yield seed, slot, features, first, returns
                    obs, _, _, _, _ = env.step_controls(T_raw=target)
            print("COLLECT_DONE", condition, round_id, seed, flush=True)

    def audit(self):
        report = []
        trace = CSVLogger(self.out / "oracle_states.csv")
        for condition in CONDITIONS:
            one_step, horizon = [], []
            seeds = range(200000, 200001 if self.args.smoke else 200004)
            for seed, slot, _, first, returns in self.collect_states(condition, seeds, training=False):
                immediate_delta = first - first[:, :1]
                rollout_delta = returns - returns[:, :1]
                one_step.append(immediate_delta)
                horizon.append(rollout_delta)
                best = rollout_delta.argmax(dim=1)
                values = rollout_delta.gather(1, best[:, None])[:, 0].tolist()
                for i, (index, value) in enumerate(zip(best.tolist(), values)):
                    trace.write(dict(condition=condition, seed=seed, slot=slot, instance=i,
                                     best_candidate=CANDIDATES[index], gain=value))
            immediate, future = torch.cat(one_step), torch.cat(horizon)
            for index, name in enumerate((*CANDIDATES, "oracle_best")):
                now = immediate[:, index] if index < len(CANDIDATES) else immediate.amax(dim=1)
                later = future[:, index] if index < len(CANDIDATES) else future.amax(dim=1)
                report.append(dict(condition=condition, candidate=name, states=len(now),
                                   mean_slot_gain=now.mean().item(), mean_rollout_gain=later.mean().item(),
                                   win_fraction=(later > MIN_GAIN).double().mean().item()))
            print("ORACLE_DONE", condition, len(future), future.amax(dim=1).mean().item(), flush=True)
        write_csv(self.out / "oracle_inventory.csv", report)

    def fit(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001)
        logger = CSVLogger(self.out / "train.csv")
        for round_id in range(2):
            self.model.eval()
            start = 226000 + round_id * 10
            seeds = range(start, start + (1 if self.args.smoke else 2))
            rows = list(self.collect_states("nominal", seeds, training=True, round_id=round_id))
            features = torch.cat([features.flatten(0, 1) for _, _, features, _, _ in rows])
            gains = torch.cat([(returns[:, 1:] - returns[:, :1]).flatten() for _, _, _, _, returns in rows]).float()
            self.model.train()
            for epoch in range(1 if self.args.smoke else 12):
                losses = []
                for i in torch.randperm(len(features), device=self.device).split(256):
                    predicted = self.model(features[i])
                    loss = F.smooth_l1_loss(predicted, gains[i], beta=.2)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite rollout advantage loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.detach())
                logger.write(dict(round=round_id + 1, epoch=epoch + 1,
                                  examples=len(features), loss=torch.stack(losses).mean().item()))
            torch.save(self.model.state_dict(), self.out / f"rollout_round{round_id + 1}.pt")
            print("FIT_DONE", round_id, len(features), flush=True)
        self.model.requires_grad_(False).eval()

    def run(self):
        if self.args.checkpoint:
            torch.set_num_threads(1)
            self.model.load_state_dict(torch.load(self.args.checkpoint, map_location=self.device, weights_only=True))
            self.model.eval()
            for method in (REFERENCE, "cache_exact", "rollout_proposer", "gs_full"):
                self.sample(method)
            self.check_exact("nominal")
        elif self.args.variant == "oracle_inventory":
            self.audit()
        else:
            self.fit()
            for condition in CONDITIONS:
                self.sample("rollout_proposer", condition)
                if not self.args.smoke:
                    self.comparison("rollout_proposer", condition, self.args.previous, REFERENCE)
                    if condition == "nominal":
                        self.comparison("rollout_proposer", condition, self.args.baseline, "gs_full")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "baseline", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=VARIANTS)
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.timing = args.checkpoint is not None
    args.task = "latency" if args.timing else "rollout_candidates"
    args.terminal = None
    RolloutStudy(args).run()
