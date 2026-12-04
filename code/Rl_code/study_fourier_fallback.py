"""Test bounded changes to the original Fourier motion policy."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import CSVLogger, write_csv
from study_fourier_motion_tuning import MotionTuning, REFERENCE
from study_motion_mask_proposers import CONDITIONS, ProposedMotion
from study_motion_ranked_joint import movement, pick, true_covert_rate
from study_ranked_beam_width import BeamWidth


VARIANTS = ("lookahead_gate", "curvature_gate")
GATE_MARGIN = .15
HORIZON = 3
DISCOUNT = .8


class AdvantageGate(nn.Module):
    def __init__(self, observation_dim, antennas):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim + 4 * antennas + 4, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1)


class GatedFourier(ProposedMotion):
    def __init__(self, base, proposer, gate, variant):
        super().__init__(base, proposer)
        self.gate, self.variant = gate, variant

    def offers(self, env, obs):
        _, _, _, _, shortlist, estimated, choice = self.decision(env, obs)
        original = pick(shortlist, choice)
        if self.variant == "curvature_gate" and env.t % env.T_b >= 5:
            return [original], None

        best_score = estimated.gather(1, choice[:, None])
        hold_score = self.menu.score(env, env.T, None)[:, None]
        if self.variant == "lookahead_gate":
            alternatives = estimated.scatter(1, choice[:, None], -torch.inf).topk(2, dim=1).indices
            candidates = [pick(shortlist, idx) for idx in alternatives.unbind(1)]
            scores = estimated.gather(1, alternatives)
        else:
            waypoint, _, _ = movement(env, .5 * (env.T + original))
            with torch.enable_grad():
                probe = waypoint.detach().requires_grad_(True)
                (gradient,) = torch.autograd.grad(self.menu.score(env, probe, None).sum(), probe)
            direction = F.normalize(torch.nan_to_num(gradient), dim=-1, eps=1e-12)
            curved = waypoint + .05 * direction
            placed, eta, repair = movement(env, curved)
            candidates = [curved]
            scores = (eta * self.menu.score(env, placed, None) - env.rho_rep * repair)[:, None]
        targets = [env.T, *candidates]
        original_position, original_eta, original_repair = movement(env, original)
        primary_delta = (original_position - env.T).flatten(1) / env.dmax
        context = self.base.ranker.normalizer.normalize(obs)
        features = []
        for target, score in zip(targets, torch.cat((hold_score, scores), dim=1).unbind(1)):
            position, eta, repair = movement(env, target)
            delta = (position - env.T).flatten(1) / env.dmax
            indicators = torch.stack((score - best_score[:, 0], eta - original_eta,
                                      repair - original_repair, eta), dim=1)
            features.append(torch.cat((context, primary_delta, delta, indicators), dim=1).float())
        return [original, *targets], torch.stack(features, dim=1)

    def choose(self, env, candidates, features):
        if features is None:
            return torch.zeros(env.B, device=env.device, dtype=torch.long)
        scores = self.gate(features) - GATE_MARGIN
        values = torch.cat((scores.new_zeros((env.B, 1)), scores), dim=1)
        return values.argmax(dim=1)

    def decide(self, env, obs):
        candidates, features = self.offers(env, obs)
        choice = self.choose(env, candidates, features)
        raw = torch.stack(candidates, dim=1)
        return raw, choice, torch.ones(raw.shape[:2], device=env.device, dtype=torch.bool)

    def act(self, env, obs):
        candidates, features = self.offers(env, obs)
        return {"T_raw": pick(candidates, self.choose(env, candidates, features))}


@torch.no_grad()
def return_deltas(env, candidates):
    movements = [movement(env, target) for target in candidates]
    original_slot = env.t
    steps = min(HORIZON, env.N_s - original_slot, env.T_b - original_slot % env.T_b)
    rewards = []
    try:
        for offset in range(steps):
            env.t = original_slot + offset
            values = [true_covert_rate(env, pos) for pos, _, _ in movements]
            if offset == 0:
                values = [eta * rate - env.rho_rep * repair
                          for rate, (_, eta, repair) in zip(values, movements)]
            rewards.append((DISCOUNT ** offset) * torch.stack(values, dim=1))
    finally:
        env.t = original_slot
    total = sum(rewards) / sum(DISCOUNT ** i for i in range(steps))
    return (total[:, 1:] - total[:, :1]).float()


class FallbackStudy(MotionTuning):
    def __init__(self, args):
        super().__init__(args)
        env, _ = BeamWidth.setup(self, "rank256+base", "nominal", 1)
        torch.manual_seed(0)
        self.gates = {mode: AdvantageGate(env.obs_dim, env.N).to(self.device) for mode in VARIANTS}

    def setup(self, method, condition, batch):
        if method in (REFERENCE, "gs_full"):
            return super().setup(method, condition, batch)
        env, base = BeamWidth.setup(self, "rank256+base", condition, batch)
        return env, GatedFourier(base, self.proposer, self.gates[method], method)

    @torch.no_grad()
    def collect(self, method, round_id):
        env, policy = self.setup(method, "nominal", 2 if self.args.smoke else 24)
        samples, labels = [], []
        start = 225000 + 10 * round_id
        for seed in range(start, start + (1 if self.args.smoke else 2)):
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for slot in range(4 if self.args.smoke else env.N_s):
                candidates, features = policy.offers(env, obs)
                if features is not None and (self.args.smoke or slot % 3 == seed % 3):
                    samples.append(features.flatten(0, 1))
                    labels.append(return_deltas(env, candidates).flatten())
                index = policy.choose(env, candidates, features)
                obs, _, _, _, _ = env.step_controls(T_raw=pick(candidates, index))
            print("DATA_DONE", method, round_id, seed, flush=True)
        return torch.cat(samples), torch.cat(labels)

    def fit_gate(self, method):
        model = self.gates[method]
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        logger = CSVLogger(self.out / "train.csv")
        for round_id in range(2):
            model.eval()
            features, labels = self.collect(method, round_id)
            model.train()
            for epoch in range(1 if self.args.smoke else 12):
                for indices in torch.randperm(len(features), device=self.device).split(128):
                    loss = F.smooth_l1_loss(model(features[indices]), labels[indices], beta=.2)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite advantage gate loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                logger.write(dict(round=round_id + 1, epoch=epoch + 1, examples=len(features), loss=loss.item()))
            torch.save(model.state_dict(), self.out / f"gate_round{round_id + 1}.pt")
            print("FIT_DONE", method, round_id, len(features), flush=True)
        model.requires_grad_(False).eval()

    def run(self):
        if self.args.task == "latency":
            torch.set_num_threads(1)
            for method, model in self.gates.items():
                path = self.args.checkpoints / method / "gate_round2.pt"
                model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
                model.eval()
            for method in (REFERENCE, *VARIANTS, "gs_full"):
                self.sample(method)
            return
        method = self.args.variant
        self.fit_gate(method)
        write_csv(self.out / "model.csv", [dict(method=method, seed=0, horizon=HORIZON, margin=GATE_MARGIN,
            gate_params=sum(p.numel() for p in self.gates[method].parameters()))])
        for condition in CONDITIONS:
            self.sample(method, condition)
            if not self.args.smoke:
                self.comparison(method, condition, self.args.previous, REFERENCE)
                if condition == "nominal":
                    self.comparison(method, condition, self.args.baseline, "gs_full")
        self.audit_positions(method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "baseline", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.variant is None) == (args.checkpoints is None):
        parser.error("Pass exactly one of --variant and --checkpoints")
    args.task = "latency" if args.checkpoints else "fourier_fallback"
    args.terminal = None
    FallbackStudy(args).run()
