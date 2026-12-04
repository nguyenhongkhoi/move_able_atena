"""Reuse estimated scores for repeated, feasible antenna layouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common.logger import CSVLogger, read_csv
from study_fourier_motion_tuning import MotionTuning, REFERENCE
from study_motion_mask_proposers import CONDITIONS, ProposedMotion
from study_motion_ranked_joint import movement, pick
from study_ranked_beam_width import BeamWidth


VARIANTS = ("cache_exact", "cache_explore", "cache_revisit")
CHANGE_MARGIN = .05


class PositionMap:
    def __init__(self):
        self.context = None
        self.slot = -1
        self.size = 0
        self.positions = self.rates = self.valid = None

    def begin_slot(self, env):
        # These are all fixed within one pilot block for the estimated-score path,
        # except the gain uncertainty when its age coefficient is nonzero.
        age = env.t if env.monet and env.mon_cfg["xi_g"] != 0 else None
        context = (env.block_idx, id(env.geo), id(env.blocks), id(env.mon), id(env.p_max), env.p_th, age)
        if self.context != context or env.t <= self.slot:
            self.size = 0
            self.context = context
        self.slot = env.t
        if self.positions is None:
            capacity = 6 * env.T_b
            self.positions = env.T.new_zeros((env.B, capacity, env.N, 2))
            self.rates = env.T.new_zeros((env.B, capacity))
            self.valid = torch.zeros_like(self.rates, dtype=torch.bool)

    def lookup(self, positions):
        if not self.size:
            return self.valid[:, 0] & False, self.rates[:, 0]
        equal = (positions[:, None] == self.positions[:, :self.size]).all(dim=-1).all(dim=-1)
        matches = equal & self.valid[:, :self.size]
        rate = torch.where(matches, self.rates[:, :self.size], 0.).amax(dim=1)
        return matches.any(dim=1), rate

    def add(self, positions, rates, missing):
        if self.size >= self.rates.shape[1]:
            return
        self.positions[:, self.size] = positions
        self.rates[:, self.size] = rates
        self.valid[:, self.size] = missing
        self.size += 1

    def reachable(self, env):
        positions = self.positions[:, :self.size]
        distance = torch.linalg.vector_norm(positions - env.T[:, None], dim=-1).amax(dim=-1)
        eligible = self.valid[:, :self.size] & (distance <= env.dmax) & (distance > 1e-8)
        efficiency = 1. - env.varsigma_m * distance / env.dmax
        value = (self.rates[:, :self.size] * efficiency).masked_fill(~eligible, -torch.inf)
        best, index = value.max(dim=1)
        rows = torch.arange(env.B, device=env.device)
        raw = torch.where(best.isfinite()[:, None, None], positions[rows, index], env.T)
        placed, eta, repair = movement(env, raw)
        unchanged = (placed == raw).all(dim=-1).all(dim=-1)
        score = eta * self.rates[rows, index] - env.rho_rep * repair
        return raw, score.masked_fill(~(unchanged & best.isfinite()), -torch.inf)


class MappedMotion(ProposedMotion):
    def __init__(self, base, proposer, env, variant):
        super().__init__(base, proposer)
        self.variant = variant
        self.map = PositionMap()
        self.requests, self.calls, self.extra_calls, self.slots = 0, 0, 0, 0
        self.hits = torch.zeros((), dtype=torch.long, device=env.device)
        self.extra_slots = torch.zeros_like(self.hits)
        self.changed = torch.zeros_like(self.hits)

    def score(self, env, raw, *, extra=False):
        placed, eta, repair = movement(env, raw)
        hits, cached = self.map.lookup(placed)
        if not bool(hits.all()):
            if extra:
                self.extra_calls += env.B
            else:
                self.calls += env.B
            rate = self.menu.score(env, placed, None)
            self.map.add(placed, rate, ~hits)
            cached = torch.where(hits, cached, rate)
        return eta * cached - env.rho_rep * repair, hits

    def explore(self, env, original, gradient, hits):
        if not bool(hits.any()):
            return original, env.T.new_full((env.B,), -torch.inf)
        direction = F.normalize(gradient, dim=-1, eps=1e-12)
        side = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        leading = gradient.norm(dim=-1).topk(2, dim=1).indices
        active = torch.zeros(env.B, env.N, device=env.device, dtype=env.T.dtype)
        active.scatter_(1, leading, 1.)
        sign = 1. if env.t % 2 == 0 else -1.
        relative = original - env.T
        extra = env.T + 1.35 * relative + .05 * active[..., None] * sign * side
        raw = torch.where(hits[:, None, None], extra, original)
        score, _ = self.score(env, raw, extra=True)
        return raw, score.masked_fill(~hits, -torch.inf)

    def baseline(self, env, obs):
        gradient, _, _, _, shortlist = self.build_shortlist(env, obs)
        self.map.begin_slot(env)
        results = [self.score(env, raw) for raw in shortlist]
        scores = torch.stack([score for score, _ in results], dim=1)
        hits = torch.stack([hit for _, hit in results], dim=1)
        scores[:, 0] += .05
        best, index = scores.max(dim=1)
        original = pick(shortlist, index)
        self.requests += env.B * len(shortlist)
        self.hits += hits.sum()
        self.slots += env.B
        return gradient, original, best, hits

    def act(self, env, obs):
        gradient, original, best, hits = self.baseline(env, obs)
        if self.variant == "cache_exact":
            return {"T_raw": original}
        if self.variant == "cache_explore":
            raw, score = self.explore(env, original, gradient, hits.any(dim=1))
        else:
            raw, score = self.map.reachable(env)
        change = score > best + CHANGE_MARGIN
        self.extra_slots += score.isfinite().sum()
        self.changed += change.sum()
        target = torch.where(change[:, None, None], raw, original)
        return {"T_raw": target}

    def stats(self):
        return dict(slots=self.slots, original_score_requests=self.requests,
                    exact_hits=int(self.hits.item()), original_score_evals=self.calls,
                    extra_score_evals=self.extra_calls, extra_slots=int(self.extra_slots.item()),
                    changed_slots=int(self.changed.item()))


class MapStudy(MotionTuning):
    def setup(self, method, condition, batch):
        if method in (REFERENCE, "gs_full"):
            return super().setup(method, condition, batch)
        env, base = BeamWidth.setup(self, "rank256+base", condition, batch)
        policy = MappedMotion(base, self.proposer, env, method)
        self.active_policy = policy
        return env, policy

    def sample(self, method, condition="nominal"):
        self.active_policy = None
        super().sample(method, condition)
        if self.active_policy:
            CSVLogger(self.out / "position_map_stats.csv").write(dict(
                method=method, condition=condition, **self.active_policy.stats(),
            ))

    def check_exact(self, condition):
        expected = self.results[condition, REFERENCE]
        actual = self.results[condition, "cache_exact"]
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-7)
        actual_rows = read_csv(self.out / "episodes_{0}_cache_exact.csv".format(condition))
        source = self.out if self.args.smoke or self.args.timing else self.args.previous
        expected_rows = read_csv(source / f"episodes_{condition}_{REFERENCE}.csv")
        for metric in ("hold_frac", "mean_dist", "p95_dist", "viol"):
            np.testing.assert_allclose([r[metric] for r in actual_rows], [r[metric] for r in expected_rows],
                                       rtol=0., atol=1e-7)
        print("PARITY_PASS", condition, len(actual), flush=True)

    def run(self):
        if self.args.timing:
            torch.set_num_threads(1)
            for name in (REFERENCE, *VARIANTS, "gs_full"):
                self.sample(name)
            self.check_exact("nominal")
            return
        method = self.args.variant
        for condition in CONDITIONS:
            if self.args.smoke and method == "cache_exact":
                self.sample(REFERENCE, condition)
            self.sample(method, condition)
            if not self.args.smoke:
                self.comparison(method, condition, self.args.previous, REFERENCE)
                if condition == "nominal":
                    self.comparison(method, condition, self.args.baseline, "gs_full")
            if method == "cache_exact":
                self.check_exact(condition)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "baseline", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=VARIANTS)
    mode.add_argument("--timing", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "latency" if args.timing else "position_map"
    args.terminal = None
    MapStudy(args).run()
