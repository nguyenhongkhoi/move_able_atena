"""Tune selector ranking, thresholds and pilot-block intervention timing."""

import argparse
import copy
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import CSVLogger, read_csv, write_csv
from study_fourier_motion_tuning import REFERENCE
from study_fourier_rollout_candidates import (
    CHECKS, LOCAL_RATE_GUARD, MIN_GAIN, RolloutMotion, RolloutStudy, evaluate_branches,
)
from study_motion_mask_proposers import CONDITIONS, ProposedMotion
from study_motion_ranked_joint import movement
from study_ranked_beam_width import BeamWidth


VARIANTS = ("pairwise_rank", "calibrated_guard", "early_risk")
EARLY_SLOTS = 5
RISK_FACTOR = 1.5


class OutcomeModel(nn.Module):
    def __init__(self, antennas):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(73 + 5 * antennas, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        chances = self.network(features).softmax(dim=-1)
        return chances[..., 2] - RISK_FACTOR * chances[..., 0]


def ranking_loss(predicted, gains):
    """Relative ordering within one state, including the original action at zero."""
    reference = torch.zeros_like(predicted[:, :1])
    truth = torch.cat((reference, gains), dim=1)
    scores = torch.cat((reference, predicted), dim=1)
    gap = truth[:, :, None] - truth[:, None]
    difference = scores[:, :, None] - scores[:, None]
    weight = (gap.abs() / .25).clamp_max(1.)
    loss = F.softplus(-gap.sign() * difference / .25) * weight
    return loss.sum() / weight.sum().clamp_min(1.) + .5 * F.smooth_l1_loss(predicted, gains, beta=.2)


class SelectorMotion(RolloutMotion):
    def __init__(self, base, proposer, env, model, method, settings):
        super().__init__(base, proposer, env, model)
        self.method = method
        self.checks = int(settings["checks"])
        self.minimum_gain = float(settings["minimum_gain"])
        self.rate_guard = float(settings["rate_guard"])
        self.slots_after_pilot = int(settings["slots_after_pilot"])

    def active(self, env):
        return env.t % env.T_b < self.slots_after_pilot

    def features(self, env, obs, gradient, targets):
        data = super().features(env, obs, gradient, targets)
        if self.method == "early_risk":
            age = data.new_full((*data.shape[:2], 1), (env.t % env.T_b) / env.T_b)
            return torch.cat((data, age), dim=-1)
        return data

    def select(self, env, original, baseline_score, targets, features):
        if not self.active(env):
            return original
        return super().select(env, original, baseline_score, targets, features)

    def act(self, env, obs):
        if not self.active(env):
            return {"T_raw": self.baseline(env, obs)[1]}
        return super().act(env, obs)


class SelectorStudy(RolloutStudy):
    def __init__(self, args):
        super().__init__(args)
        self.models = self.build_models()
        self.settings = {name: dict(checks=CHECKS, minimum_gain=MIN_GAIN, rate_guard=LOCAL_RATE_GUARD,
                                    slots_after_pilot=self.cfg["time"]["T_b"]) for name in self.models}
        if "early_risk" in self.settings:
            self.settings["early_risk"].update(minimum_gain=.15, rate_guard=.30, slots_after_pilot=EARLY_SLOTS)
        if args.variant:
            self.model = self.models[args.variant]

    def build_models(self):
        models = {name: copy.deepcopy(self.model) for name in VARIANTS[:2]}
        models["early_risk"] = OutcomeModel(self.cfg["system"]["N"]).to(self.device)
        return models

    def build_policy(self, base, env, method):
        return SelectorMotion(base, self.proposer, env, self.models[method], method, self.settings[method])

    def setup(self, method, condition, batch):
        if method == "rollout_proposer":
            method = self.args.variant
        if method not in self.models:
            return super().setup(method, condition, batch)
        env, base = BeamWidth.setup(self, "rank256+base", condition, batch)
        policy = self.build_policy(base, env, method)
        self.active_policy = policy
        return env, policy

    def label_slot(self, slot, seed, training):
        return slot == 0 if self.args.smoke else (slot + seed) % 11 == 0

    def fit_selector(self, variant):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001)
        logger = CSVLogger(self.out / "train.csv")
        for round_id in range(2):
            self.model.eval()
            start = 226000 + round_id * 10
            seeds = range(start, start + (1 if self.args.smoke else 2))
            rows = list(self.collect_states("nominal", seeds, training=True, round_id=round_id))
            features = torch.cat([features for _, _, features, _, _ in rows])
            gains = torch.cat([(returns[:, 1:] - returns[:, :1]).float() for _, _, _, _, returns in rows])
            self.model.train()
            for epoch in range(1 if self.args.smoke else 12):
                losses = []
                for i in torch.randperm(len(features), device=self.device).split(96):
                    if variant == "early_risk":
                        labels = 1 + (gains[i] > MIN_GAIN).long() - (gains[i] < -MIN_GAIN).long()
                        logits = self.model.network(features[i])
                        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                    else:
                        loss = ranking_loss(self.model(features[i]), gains[i])
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite selector loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.detach())
                logger.write(dict(round=round_id + 1, epoch=epoch + 1,
                                  states=len(features), loss=torch.stack(losses).mean().item()))
            print("FIT_DONE", variant, round_id, len(features), flush=True)
        self.model.eval().requires_grad_(False)
        torch.save(self.model.state_dict(), self.out / "selector.pt")

    @torch.no_grad()
    def score_bank(self, method, condition, seeds, batch):
        """Common Fourier states, with true rollout gains reserved for offline comparison."""
        env, policy = self.setup(method, condition, batch)
        continuation = ProposedMotion(policy.base, self.proposer)
        rows = []
        for seed in seeds:
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for slot in range(4 if self.args.smoke else env.N_s):
                gradient, original, baseline, _ = policy.baseline(env, obs)
                if self.label_slot(slot, seed, training=False):
                    targets = policy.candidates(env, original, gradient)
                    predictor = policy.model(policy.features(env, obs, gradient, targets))
                    _, returns = evaluate_branches(env, targets, continuation, verify=self.args.smoke)
                    actual = (returns[:, 1:] - returns[:, :1]).float()
                    origin, _, _ = movement(env, original)
                    estimates = []
                    for target in targets[1:]:
                        placed, eta, repair = movement(env, target)
                        score = eta * policy.menu.score(env, placed, None) - env.rho_rep * repair
                        same = (placed - origin).abs().amax(dim=(-2, -1)) <= 1e-6
                        estimates.append((score - baseline).masked_fill(same, -torch.inf))
                    age = torch.full((env.B,), slot % env.T_b, device=env.device)
                    rows.append((predictor, torch.stack(estimates, dim=1), actual, age))
                obs, _, _, _, _ = env.step_controls(T_raw=original)
            print("BANK_SEED_DONE", method, condition, seed, flush=True)
        return tuple(torch.cat(items) for items in zip(*rows))

    def screen(self, bank, settings, check_guard=False):
        predicted, estimates, actual, age = bank
        values, indexes = predicted.topk(settings["checks"], dim=1)
        truth = actual.gather(1, indexes)
        observed = estimates.gather(1, indexes)
        useful = truth > MIN_GAIN
        active = age[:, None] < settings["slots_after_pilot"]
        allowed = active & (values > settings["minimum_gain"]) & (observed >= -settings["rate_guard"])
        changed = allowed.any(dim=1)
        first = allowed.long().argmax(dim=1)
        delta = torch.where(changed, truth.gather(1, first[:, None])[:, 0], 0.)
        result = dict(states=len(age), changed=changed.sum().item(),
                      useful_chosen=(delta > MIN_GAIN).sum().item(),
                      harmful_chosen=(delta < -MIN_GAIN).sum().item(), gain=delta.mean().item())
        if check_guard:
            result.update(useful_present=(actual > MIN_GAIN).any(dim=1).sum().item(),
                          useful_in_top_k=useful.any(dim=1).sum().item(),
                          useful_past_threshold=(useful & active & (
                              values > settings["minimum_gain"])).any(dim=1).sum().item(),
                          useful_past_guard=(useful & allowed).any(dim=1).sum().item())
        return result

    def calibrate(self):
        method = "calibrated_guard"
        self.model.load_state_dict(torch.load(self.args.diagnostic_checkpoint, map_location=self.device,
                                               weights_only=True))
        self.model.eval().requires_grad_(False)
        seeds = range(234000, 234001 if self.args.smoke else 234003)
        bank = self.score_bank(method, "nominal", seeds, 2 if self.args.smoke else 24)
        configs = [dict(self.settings[method], checks=k, minimum_gain=threshold, rate_guard=guard)
                   for k, threshold, guard in product((2, 3), (.00, .05, .10, .15), (.10, .20, .35, .50))]
        configs.append(dict(self.settings[method], slots_after_pilot=0))
        rows = [dict(settings, **self.screen(bank, settings)) for settings in configs]
        index = max(range(len(rows)), key=lambda i: (rows[i]["gain"], -rows[i]["harmful_chosen"],
                                                     -rows[i]["changed"], -rows[i]["checks"]))
        self.settings[method] = configs[index]
        for i, row in enumerate(rows):
            row["selected"] = i == index
        write_csv(self.out / "calibration_grid.csv", rows)
        torch.save(self.model.state_dict(), self.out / "selector.pt")
        print("CALIBRATION_DONE", rows[index], flush=True)

    def run(self):
        if self.args.checkpoints:
            torch.set_num_threads(1)
            for name, model in self.models.items():
                path = self.args.checkpoints / name
                model.load_state_dict(torch.load(path / "selector.pt", map_location=self.device, weights_only=True))
                model.eval()
                self.settings[name] = read_csv(path / "settings.csv")[0]
            for method in ("cache_exact", *self.models, "gs_full"):
                self.sample(method)
            return
        method = self.args.variant
        if method == "calibrated_guard":
            self.calibrate()
        else:
            self.fit_selector(method)
        write_csv(self.out / "settings.csv", [self.settings[method]])
        diagnostics = []
        for condition in CONDITIONS:
            self.sample(method, condition)
            if not self.args.smoke:
                self.comparison(method, condition, self.args.previous, REFERENCE)
                if condition == "nominal":
                    self.comparison(method, condition, self.args.baseline, "gs_full")
            bank = self.score_bank(method, condition, range(200000, 200001), self.batch)
            diagnostics.append(dict(method=method, condition=condition,
                                    **self.screen(bank, self.settings[method], check_guard=True)))
        write_csv(self.out / "selector_diagnostics.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "baseline", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=VARIANTS)
    mode.add_argument("--checkpoints", type=Path)
    parser.add_argument("--diagnostic-checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.variant == "calibrated_guard" and not args.diagnostic_checkpoint:
        parser.error("--diagnostic-checkpoint is required for threshold calibration")
    args.timing = args.checkpoints is not None
    args.task = "latency" if args.timing else "selector_tuning"
    args.terminal = None
    SelectorStudy(args).run()
