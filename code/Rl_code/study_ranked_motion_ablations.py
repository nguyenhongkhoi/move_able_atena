"""Paired MONET validation of reranking, rollout labels, short PGA and beam controls."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_ranked_motion import Audit
from common.logger import write_csv
from envs.gradient import est_rate_and_grad
from envs.positions import clip_displacement, project_box
from study_motion_ranked_joint import (CandidateRanker, MotionPolicy, candidate_targets, movement, pick,
                                       true_covert_rate)

TASKS = ("rerank", "horizon", "pga", "beam", "timing", "capacity", "capacity_timing")
NOMINAL_BASELINES = ("rank_frozen+base", "estimated_menu+base", "gs_full")
RERANKERS = ("top1+base", "top2+base", "gated+base")
PGA_METHODS = ("pga2+base", "pga3+base")


def short_pga(env, steps):
    """Return destinations from iteration two onward without an extra final gradient."""
    origin = env.T
    position = origin
    destinations = []
    for index in range(steps):
        _, gradient = est_rate_and_grad(env, position)
        direction = F.normalize(gradient, dim=-1, eps=1e-12)
        position = project_box(position + env.pga_step * direction, env.A)
        position = project_box(clip_displacement(position, origin, env.dmax), env.A)
        if index:
            destinations.append(position)
    return destinations


class RerankingPolicy(MotionPolicy):
    def __init__(self, method, original):
        super().__init__(original.variant, original.beam, original.menu, original.ranker)
        self.method = method

    def act(self, env, obs):
        targets = self.menu.propose(env)
        deltas = (torch.stack(targets, dim=1) - env.T[:, None]) / env.dmax
        ranks = self.ranker(obs, deltas)
        learned = ranks.argmax(dim=1)
        n_keep = 1 if self.method == "top1" else 2
        moves = ranks[:, 1:].topk(n_keep, dim=1).indices + 1
        if self.method == "gated":
            best = ranks.gather(1, moves[:, :1]).squeeze(1)
            close = (best.abs() <= .12) | ((best - ranks.gather(1, moves[:, 1:2]).squeeze(1)) <= .06)
            if not close.any():
                return {"T_raw": pick(targets, learned)}
        shortlist = [env.T] + [pick(targets, indices) for indices in moves.unbind(1)]
        if self.method in ("pga2", "pga3"):
            shortlist.append(short_pga(env, 2 if self.method == "pga2" else 3)[-1])
        scores = [self.menu.score(env, env.T, None)]
        for target in shortlist[1:]:
            placed, eta, repair = movement(env, target)
            scores.append(eta * self.menu.score(env, placed, None) - env.rho_rep * repair)
        chosen = pick(shortlist, torch.stack(scores, dim=1).argmax(1))
        if self.method == "gated":
            chosen = torch.where(close[:, None, None], chosen, pick(targets, learned))
        return {"T_raw": chosen}


@torch.no_grad()
def rollout_gains(env, raw_candidates, continuation, horizon):
    """Branch at the same channel, slot and positions, then use one fixed continuation."""
    if not 1 <= horizon <= env.N_s - env.t:
        raise ValueError("Candidate rollout extends beyond episode")
    original = env.t, env.T, env.W_prev, env.cqi
    # step_controls only reassigns these live fields. Its exogenous realizations are read-only.
    scores = []
    try:
        for first in raw_candidates:
            env.t, env.T, env.W_prev, env.cqi = original
            target = first
            returns = []
            for offset in range(horizon):
                next_obs, _, _, _, info = env.step_controls(T_raw=target)
                returns.append(info["R_sum_covert"] - env.rho_rep * info["rep_frac"])
                if offset + 1 < horizon:
                    target = continuation.act(env, next_obs)["T_raw"]
            per_slot = torch.stack(returns, dim=1)
            scores.append(per_slot)
    finally:
        env.t, env.T, env.W_prev, env.cqi = original
    rewards = torch.stack(scores, dim=1)
    return rewards - rewards[:, :1]


def discounted(gains, slots):
    sequence = gains[:, :, :slots]
    weights = .5 ** torch.arange(slots, dtype=sequence.dtype, device=sequence.device)
    return (sequence * weights).sum(dim=2) / weights.sum()


@torch.no_grad()
def widen_ranker(original, env, width):
    """Preserve the initial scores and leave the added units trainable."""
    narrow_width = original.net[0].out_features
    ranker = CandidateRanker(env.obs_dim, env.N, width, env.device).to(env.device)
    ranker.normalizer.load_state_dict(original.normalizer.state_dict())
    ranker.net[0].weight[:narrow_width].copy_(original.net[0].weight)
    ranker.net[0].bias[:narrow_width].copy_(original.net[0].bias)
    ranker.net[2].weight[:narrow_width].zero_()
    ranker.net[2].weight[:narrow_width, :narrow_width].copy_(original.net[2].weight)
    ranker.net[2].bias[:narrow_width].copy_(original.net[2].bias)
    ranker.net[4].weight[:, :narrow_width].copy_(original.net[4].weight)
    ranker.net[4].bias.copy_(original.net[4].bias)
    return ranker


class Ablation(Audit):
    def __init__(self, args):
        super().__init__(args)
        self.group = args.group
        self.local_models = {}
        self.diagnostic_rows = []

    def setup(self, method, condition, batch):
        actor, _, beam = method.partition("+")
        if actor in self.local_models or actor in ("top1", "top2", "gated", "pga2", "pga3"):
            env, policy = super().setup("rank_frozen+" + beam, condition, batch)
            if actor in self.local_models:
                policy.ranker = self.local_models[actor]
                return env, policy
            return env, RerankingPolicy(actor, policy)
        return super().setup(method, condition, batch)

    def validate(self, methods, conditions, diagnostic=False):
        for condition in conditions:
            for name in methods:
                self.sample(name, condition, diagnostic)
                if name != "rank_frozen+base" and (condition, "rank_frozen+base") in self.results:
                    self.contrast(condition, name, "rank_frozen+base")
        if self.diagnostic_rows:
            write_csv(self.out / "same_state.csv", self.diagnostic_rows)

    def snapshot(self, env, obs, driver, seed, t, log):
        if t % 30 or env.N_s - t < 5 or (not self.args.smoke and seed >= 200002):
            return
        if self.group == "beam":
            original = env.frozen_beamformer
            try:
                base = true_covert_rate(env, env.T)
                env.frozen_beamformer = self.adapted_beam
                adapted = true_covert_rate(env, env.T)
            finally:
                env.frozen_beamformer = original
            self.diagnostic_rows.append(dict(driver=driver, batch_seed=seed, slot=t, base=base.mean().item(),
                adapted=adapted.mean().item(), delta=(adapted-base).mean().item()))
            return
        policy = self.snapshot_policy
        raw = policy.menu.propose(env)
        if self.group == "pga":
            targets = candidate_targets(env, raw + short_pga(env, 3), 0.)
            base = targets[:, :len(raw)].amax(dim=1)
            row = dict(batch_seed=seed, slot=t, best_base=base.mean().item())
            for offset, label in enumerate(("pga2", "pga3")):
                gain = targets[:, len(raw) + offset]
                delta = torch.maximum(gain, base) - base
                row[label + "_improvement"] = delta.mean().item()
                row[label + "_win_frac"] = (delta > 0).float().mean().item()
            self.diagnostic_rows.append(row)
            return
        gains = rollout_gains(env, raw, policy, 5)
        deltas = (torch.stack(raw, dim=1) - env.T[:, None]) / env.dmax
        for model, ranker in {"original": policy.ranker, **self.local_models}.items():
            index = ranker(obs, deltas).argmax(dim=1)
            for slots in (1, 2, 3, 5):
                values = discounted(gains, slots)
                got = values.gather(1, index[:, None]).squeeze(1)
                self.diagnostic_rows.append(dict(batch_seed=seed, slot=t, model=model,
                    horizon=slots, mean_gain=got.mean().item(),
                    best=values.max(1).values.mean().item(),
                    regret=(values.max(1).values - got).mean().item()))

    @torch.no_grad()
    def training_data(self, policy, env):
        samples = []
        # Separate realizations from validation and the independent test bank.
        for seed in range(221000, 221001 if self.args.smoke else 221006):
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for t in range(5 if self.args.smoke else env.N_s):
                if t % 15 == 0 and env.N_s - t >= 5:
                    raw = policy.menu.propose(env)
                    deltas = (torch.stack(raw, dim=1) - env.T[:, None]) / env.dmax
                    samples.append((obs.clone(), deltas, rollout_gains(env, raw, policy, 5)))
                obs, _, _, _, _ = env.step_controls(**policy.act(env, obs))
            print("TRAIN_SNAPSHOTS", seed, len(samples), flush=True)
        return [torch.cat(tensors) for tensors in zip(*samples)]

    def fit_horizons(self):
        env, policy = self.setup("rank_frozen+base", "nominal", 4 if self.args.smoke else 50)
        observations, deltas, gains = self.training_data(policy, env)
        for slots in (2, 3, 5):
            labels = discounted(gains, slots).float()[:, 1:]
            self.fit_ranker(f"h{slots}", copy.deepcopy(policy.ranker), observations, deltas, labels, slots)
        self.snapshot_policy = policy
        self.sample("rank_frozen+base", diagnostic=True)
        if self.diagnostic_rows:
            write_csv(self.out / "same_state.csv", self.diagnostic_rows)
        self.validate((*NOMINAL_BASELINES, "h2+base", "h3+base", "h5+base"), ("nominal", "unseen_aod"))

    def fit_ranker(self, name, model, observations, deltas, labels, slots):
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.cfg["motion_rank"]["rank_lr"])
        generator = torch.Generator(device=self.device).manual_seed(0)
        epochs = 1 if self.args.smoke else 12
        for _ in range(epochs):
            order = torch.randperm(len(labels), device=self.device, generator=generator)
            for indices in order.split(128):
                predicted = model(observations[indices], deltas[indices])[:, 1:]
                target = labels[indices]
                weights = 1. + 2. * (target > 0)
                loss = (weights * F.smooth_l1_loss(predicted, target, reduction="none")).sum() / weights.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        self.local_models[name] = model
        print("FIT_DONE", name, "epochs", epochs, "training_examples", len(labels),
              "parameters", sum(p.numel() for p in model.parameters()), flush=True)
        torch.save(dict(ranker=model.state_dict(), obs_rms=model.normalizer.state_dict(),
                        width=model.net[0].out_features, horizon=slots, training_examples=len(labels)),
                   self.out / f"{name}.pt")

    def run_capacity(self):
        env, policy = self.setup("rank_frozen+base", "nominal", 4 if self.args.smoke else 50)
        observations, deltas, gains = self.training_data(policy, env)
        torch.manual_seed(0)
        wide = widen_ranker(policy.ranker, env, 256)
        with torch.no_grad():
            torch.testing.assert_close(wide(observations, deltas), policy.ranker(observations, deltas),
                                       atol=2e-6, rtol=1e-5)
        labels = discounted(gains, 3).float()[:, 1:]
        self.fit_ranker("w128", copy.deepcopy(policy.ranker), observations, deltas, labels, 3)
        self.fit_ranker("w256", wide, observations, deltas, labels, 3)
        self.snapshot_policy = policy
        self.sample("rank_frozen+base", diagnostic=True)
        write_csv(self.out / "same_state.csv", self.diagnostic_rows)
        self.validate(("rank_frozen+base", "w128+base", "w256+base"), ("nominal", "unseen_aod"))
        for condition in ("nominal", "unseen_aod"):
            self.contrast(condition, "w256+base", "w128+base")

    def time_capacity(self):
        torch.set_num_threads(1)
        env, _ = self.setup("rank_frozen+base", "nominal", 1)
        for name in ("w128", "w256"):
            state = torch.load(self.args.models / f"{name}.pt", map_location=self.device, weights_only=True)
            model = CandidateRanker(env.obs_dim, env.N, state["width"], self.device).to(self.device)
            model.load_state_dict(state["ranker"])
            model.normalizer.load_state_dict(state["obs_rms"])
            self.local_models[name] = model
        self.validate(("w128+base", "w256+base"), ("nominal",))

    def run(self):
        if self.group == "capacity":
            self.run_capacity()
        elif self.group == "capacity_timing":
            self.time_capacity()
        elif self.group == "horizon":
            self.fit_horizons()
        elif self.group == "rerank":
            self.validate((*NOMINAL_BASELINES, *RERANKERS), ("nominal", "unseen_aod"))
        elif self.group == "pga":
            self.snapshot_policy = self.setup("rank_frozen+base", "nominal", 1)[1]
            self.sample("rank_frozen+base", diagnostic=True)
            self.validate((*NOMINAL_BASELINES, "top2+base", *PGA_METHODS), ("nominal", "unseen_aod"))
        elif self.group == "beam":
            self.adapted_beam = self.setup("hold+rank_joint", "nominal", 1)[0].frozen_beamformer
            for condition in ("nominal", "unseen_aod"):
                for actor in ("rank_frozen", "top2", "pga3"):
                    frozen, adapted = actor + "+base", actor + "+rank_joint"
                    self.sample(frozen, condition, diagnostic=condition == "nominal")
                    self.sample(adapted, condition)
                    self.contrast(condition, adapted, frozen)
            write_csv(self.out / "fixed_position_replay.csv", self.diagnostic_rows)
        else:
            torch.set_num_threads(1)
            self.validate((*NOMINAL_BASELINES, *RERANKERS, *PGA_METHODS), ("nominal",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--terminal", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=TASKS, required=True)
    parser.add_argument("--source-prefix", default="")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "latency" if args.group in ("timing", "capacity_timing") else args.group
    if args.group == "beam" and args.terminal is None:
        parser.error("Beam ablation requires the terminal adapted checkpoint")
    if args.group in ("capacity", "capacity_timing") and args.source_prefix:
        parser.error("Capacity screening uses the N=6 checkpoints")
    if args.group == "capacity_timing" and args.models is None:
        parser.error("Capacity timing requires the fitted checkpoints")
    Ablation(args).run()
