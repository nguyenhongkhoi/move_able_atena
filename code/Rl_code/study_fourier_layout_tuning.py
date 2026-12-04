"""Locate selection losses and test antenna-wise changes to the Fourier layout."""

import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from common.logger import write_csv
from study_fourier_motion_tuning import REFERENCE
from study_fourier_rollout_candidates import (
    CHECKS, LOCAL_RATE_GUARD, MIN_GAIN, RolloutMotion, RolloutStudy, evaluate_branches,
)
from study_motion_mask_proposers import CONDITIONS, ProposedMotion
from study_motion_ranked_joint import movement, pick
from study_ranked_beam_width import BeamWidth


TRAINED = ("scale_active", "local_pair")
VARIANTS = ("gate_diagnosis", *TRAINED)
TOLERANCE = 1e-8


def keep_other_antennas(env, original, anchor, raw, changing):
    """Give repair full control while refusing changes outside the specified subset."""
    position, _, _ = movement(env, raw)
    moved = (position - anchor).abs().amax(dim=-1) > TOLERANCE
    allowed = ~(moved & ~changing).any(dim=1)
    return torch.where(allowed[:, None, None], raw, original)


def scale_active(env, original):
    placed, _, _ = movement(env, original)
    delta = placed - env.T
    active = delta.abs().amax(dim=-1) > TOLERANCE
    return [original, *(keep_other_antennas(env, original, env.T, env.T + alpha * delta, active)
                        for alpha in (.50, .75))]


def local_pair(env, original, gradient):
    anchor, _, _ = movement(env, original)
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    tangent = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    strength = gradient.norm(dim=-1)
    pair = strength.topk(2, dim=1).indices
    first = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, pair[:, :1], True)
    second = torch.zeros_like(first).scatter_(1, pair[:, 1:], True)
    only_first = first[..., None] * tangent
    two_opposed = (first.float() - second.float())[..., None] * tangent
    return [original, *(
        keep_other_antennas(env, original, anchor, anchor + sign * move, mask)
        for move, mask in ((.035 * only_first, first), (.035 * two_opposed, first | second),
                           (.035 * first[..., None] * direction, first))
        for sign in (1., -1.)
    )]


class AntennaMotion(RolloutMotion):
    def __init__(self, base, proposer, env, model, variant):
        super().__init__(base, proposer, env, model)
        self.geometry = scale_active if variant == "scale_active" else local_pair

    def candidates(self, env, original, gradient):
        if self.geometry is scale_active:
            return scale_active(env, original)
        return local_pair(env, original, gradient)


class LayoutStudy(RolloutStudy):
    def __init__(self, args):
        super().__init__(args)
        self.models = {name: copy.deepcopy(self.model) for name in TRAINED}
        if args.variant in TRAINED:
            self.model = self.models[args.variant]

    def setup(self, method, condition, batch):
        if method == "rollout_proposer" and self.args.variant in TRAINED:
            method = self.args.variant
        if method not in TRAINED:
            return super().setup(method, condition, batch)
        env, base = BeamWidth.setup(self, "rank256+base", condition, batch)
        policy = AntennaMotion(base, self.proposer, env, self.models[method], method)
        self.active_policy = policy
        return env, policy

    @torch.no_grad()
    def funnel_slot(self, env, policy, targets, features, score, continuation):
        first, returns = evaluate_branches(env, targets, continuation, verify=self.args.smoke)
        gains = (returns[:, 1:] - returns[:, :1]).float()
        useful = gains > MIN_GAIN
        ranked, indexes = self.model(features).topk(CHECKS, dim=1)
        good_top = useful.gather(1, indexes)
        pointed = [movement(env, raw) for raw in targets]
        position = torch.stack([p for p, _, _ in pointed[1:]], dim=1)
        different = (position - pointed[0][0][:, None]).abs().amax(dim=(-2, -1)) > 1e-6
        estimated = torch.stack([
            eta * policy.menu.score(env, pos, None) - env.rho_rep * repair
            for pos, eta, repair in pointed[1:]
        ], dim=1)
        pass_predicted = ranked > MIN_GAIN
        pass_distinct = pass_predicted & different.gather(1, indexes)
        pass_guard = pass_distinct & (estimated.gather(1, indexes) >= score[:, None] - LOCAL_RATE_GUARD)
        chosen_top = pass_guard.long().argmax(dim=1)
        changed = pass_guard.any(dim=1)
        candidate = indexes.gather(1, chosen_top[:, None])[:, 0]
        chosen = torch.where(changed, candidate + 1, 0)
        selected = pick(targets, chosen)
        raw = policy.select(env, targets[0], score, targets, features)
        if self.args.smoke:
            torch.testing.assert_close(raw, selected)
        chosen_gain = torch.where(changed, gains.gather(1, candidate[:, None])[:, 0], 0.)
        chosen_first = first.gather(1, chosen[:, None])[:, 0] - first[:, 0]
        counts = {
            "states": env.B,
            "useful_present": useful.any(dim=1).sum().item(),
            "useful_in_top_two": good_top.any(dim=1).sum().item(),
            "useful_after_prediction_threshold": (good_top & pass_predicted).any(dim=1).sum().item(),
            "useful_after_projection": (good_top & pass_distinct).any(dim=1).sum().item(),
            "useful_after_rate_guard": (good_top & pass_guard).any(dim=1).sum().item(),
            "switched": changed.sum().item(),
            "useful_chosen": (chosen_gain > MIN_GAIN).sum().item(),
            "harmful_chosen": (chosen_gain < -MIN_GAIN).sum().item(),
            "oracle_gain_sum": gains.amax(dim=1).clamp_min(0).sum().item(),
            "chosen_gain_sum": chosen_gain.sum().item(),
            "chosen_first_gain_sum": chosen_first.sum().item(),
        }
        return raw, counts

    @torch.no_grad()
    def diagnose(self):
        self.model.load_state_dict(torch.load(self.args.diagnostic_checkpoint, map_location=self.device,
                                               weights_only=True))
        self.model.eval().requires_grad_(False)
        rows = []
        for condition in CONDITIONS:
            env, policy = self.setup("rollout_proposer", condition, self.batch)
            continuation = ProposedMotion(policy.base, self.proposer)
            for seed in range(200000, 200001 if self.args.smoke else 200004):
                obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
                for slot in range(4 if self.args.smoke else env.N_s):
                    gradient, original, score, _ = policy.baseline(env, obs)
                    targets = policy.candidates(env, original, gradient)
                    features = policy.features(env, obs, gradient, targets)
                    if self.args.smoke or (slot + seed) % 11 == 0:
                        raw, counts = self.funnel_slot(env, policy, targets, features, score, continuation)
                        rows.append(dict(condition=condition, seed=seed, slot=slot, block_age=slot % env.T_b,
                                         **counts))
                    else:
                        raw = policy.select(env, original, score, targets, features)
                    obs, _, _, _, _ = env.step_controls(T_raw=raw)
                print("DIAGNOSIS_SEED_DONE", condition, seed, flush=True)
        write_csv(self.out / "selection_funnel_slots.csv", rows)
        grouped = []
        for condition in CONDITIONS:
            for age, bounds in (("all", (0, 30)), ("early", (0, 5)), ("middle", (5, 20)),
                                ("late", (20, 30))):
                group = [r for r in rows if r["condition"] == condition and bounds[0] <= r["block_age"] < bounds[1]]
                if not group:
                    continue
                totals = {key: sum(r[key] for r in group) for key in group[0]
                          if key not in ("condition", "seed", "slot", "block_age")}
                n = totals["states"]
                grouped.append(dict(condition=condition, age=age, **totals,
                                    mean_oracle_gain=totals["oracle_gain_sum"]/n,
                                    mean_chosen_gain=totals["chosen_gain_sum"]/n))
        write_csv(self.out / "selection_funnel.csv", grouped)

    def run(self):
        if self.args.checkpoints:
            torch.set_num_threads(1)
            for name, model in self.models.items():
                path = self.args.checkpoints / name / "rollout_round2.pt"
                model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
                model.eval()
            for name in ("cache_exact", *TRAINED, "gs_full"):
                self.sample(name)
            return
        method = self.args.variant
        if method == "gate_diagnosis":
            self.diagnose()
            return
        self.fit()
        for condition in CONDITIONS:
            self.sample(method, condition)
            if not self.args.smoke:
                self.comparison(method, condition, self.args.previous, REFERENCE)
                if condition == "nominal":
                    self.comparison(method, condition, self.args.baseline, "gs_full")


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
    if args.variant == "gate_diagnosis" and not args.diagnostic_checkpoint:
        parser.error("--diagnostic-checkpoint is required for gate diagnosis")
    args.timing = args.checkpoints is not None
    args.task = "latency" if args.timing else "layout_tuning"
    args.terminal = None
    LayoutStudy(args).run()
