"""Tune the Fourier position policy with the beamformer held fixed."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common.logger import CSVLogger, read_csv, write_csv
from envs.gradient import pga_target
from study_motion_mask_proposers import CONDITIONS, MaskProposer, ProposedMotion, mask_bank
from study_motion_ranked_joint import candidate_targets, movement, pick
from study_ranked_beam_width import BeamWidth


REFERENCE = "fourier+base"
METHODS = ("fixed_candidates", "learned_steps")
SHORTLIST = 5
LEARNED_MOVES = 3
DISTINCT_TOLERANCE = 1e-6


class ContinuousSteps(nn.Module):
    def __init__(self, proposer, n_antennas):
        super().__init__()
        self.encoder = copy.deepcopy(proposer.encoder)
        self.n_antennas = n_antennas
        self.head = nn.Sequential(
            nn.Linear(72 + n_antennas, 128), nn.SiLU(),
            nn.Linear(128, LEARNED_MOVES * n_antennas * 2),
        )

    def forward(self, inputs, gradient):
        angles = torch.pi * self.encoder(inputs).tanh()
        magnitude = torch.linalg.vector_norm(gradient, dim=-1).float().log1p()
        features = torch.cat((angles, angles.sin(), angles.cos(), magnitude), dim=-1)
        return self.head(features).tanh().reshape(-1, LEARNED_MOVES, self.n_antennas, 2)


def direction_basis(gradient):
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    default = torch.zeros_like(direction)
    default[..., 0] = 1
    direction = torch.where(direction.abs().sum(dim=-1, keepdim=True) > 0, direction, default)
    perpendicular = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    return direction, perpendicular


class TunedMotion(ProposedMotion):
    def __init__(self, base, proposer, continuous=None):
        super().__init__(base, proposer)
        self.continuous = continuous

    def proposals(self, env, obs):
        gradient = self.menu.position_gradient(env)
        targets, inputs = mask_bank(env, self.base, obs, gradient)
        directions, perpendicular = direction_basis(gradient)
        existing = self.menu.propose(env, gradient)
        deltas = (torch.stack(existing, dim=1) - env.T[:, None]) / env.dmax
        initial = pick(existing, self.base.ranker(obs, deltas).argmax(dim=1))
        batch = torch.arange(env.B, device=env.device)
        masks = self.proposer(inputs)[:, 1:].topk(self.shortlist_size, dim=1).indices + 1
        mirrored = []
        for mask in masks.unbind(1):
            raw = targets[batch, mask]
            displacement = raw - env.T
            forward = (displacement * directions).sum(dim=-1, keepdim=True) * directions
            mirrored.extend((raw, env.T + 2 * forward - displacement))
        learned = []
        if self.continuous is not None:
            offsets = self.continuous(inputs, gradient).to(env.T.dtype)
            delta = offsets[..., :1] * directions[:, None] + offsets[..., 1:] * perpendicular[:, None]
            learned = list((env.T[:, None] + env.dmax * delta).unbind(1))
        return inputs, gradient, initial, mirrored, learned

    def shortlist(self, env, candidates):
        # Reserve index zero for holding. Compare feasible positions after repair.
        raw = env.T[:, None].repeat(1, SHORTLIST, 1, 1)
        placed = raw.clone()
        eta = env.T.new_ones((env.B, SHORTLIST))
        repair = env.T.new_zeros((env.B, SHORTLIST))
        count = torch.ones(env.B, device=env.device, dtype=torch.long)
        indexes = torch.arange(SHORTLIST, device=env.device)
        for candidate in candidates:
            position, efficiency, repair_cost = movement(env, candidate)
            same = (placed - position[:, None]).abs().amax(dim=(-2, -1)) <= DISTINCT_TOLERANCE
            new = ~(same & (indexes < count[:, None])).any(dim=1) & (count < SHORTLIST)
            rows = new.nonzero(as_tuple=True)[0]
            columns = count[rows]
            raw[rows, columns] = candidate[rows]
            placed[rows, columns] = position[rows]
            eta[rows, columns] = efficiency[rows]
            repair[rows, columns] = repair_cost[rows]
            count += new.long()
            if (count == SHORTLIST).all():
                break
        return raw, placed, eta, repair, indexes < count[:, None]

    def decide(self, env, obs):
        _, _, initial, mirrored, learned = self.proposals(env, obs)
        raw, positions, eta, repair, valid = self.shortlist(env, [initial, *learned, *mirrored])
        rates = torch.stack([self.menu.score(env, position, None) for position in positions.unbind(1)], dim=1)
        scores = (eta * rates - env.rho_rep * repair).masked_fill(~valid, -torch.inf)
        return raw, scores.argmax(dim=1), valid

    def act(self, env, obs):
        raw, choice, _ = self.decide(env, obs)
        return {"T_raw": pick(list(raw.unbind(1)), choice)}


class MotionTuning(BeamWidth):
    def __init__(self, args):
        super().__init__(args)
        snapshot = torch.load(args.previous / "fourier.pt", map_location=self.device, weights_only=True)
        self.proposer = MaskProposer("fourier", snapshot["input_dim"]).to(self.device)
        self.proposer.load_state_dict(snapshot["model"])
        self.proposer.requires_grad_(False).eval()
        self.continuous = None

    def setup(self, method, condition, batch):
        if method == "gs_full":
            return super().setup(method, condition, batch)
        env, base = super().setup("rank256+base", condition, batch)
        if method == REFERENCE:
            return env, ProposedMotion(base, self.proposer)
        model = self.continuous if method == "learned_steps" else None
        return env, TunedMotion(base, self.proposer, model)

    @torch.no_grad()
    def training_batch(self, round_id):
        mode = "fixed_candidates" if not round_id else "learned_steps"
        env, policy = self.setup(mode, "nominal", 2 if self.args.smoke else 32)
        batches = []
        first_seed = 224000 + round_id * 10
        seed_count = 1 if self.args.smoke else 3
        for seed in range(first_seed, first_seed + seed_count):
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for slot in range(4 if self.args.smoke else env.N_s):
                if slot % 5 == (0 if self.args.smoke else seed % 5):
                    inputs, gradient, initial, mirrored, learned = policy.proposals(env, obs)
                    candidates = [env.T, initial, *mirrored, *learned]
                    candidates.extend(env.T + scale * (initial - env.T) for scale in (0.5, 1.5))
                    gains = candidate_targets(env, candidates, .5)
                    positions = torch.stack([env.T, *[movement(env, target)[0] for target in candidates[1:]]], dim=1)
                    selected = []
                    idx = torch.arange(env.B, device=env.device)
                    for _ in range(LEARNED_MOVES):
                        chosen = gains.argmax(dim=1)
                        position = positions[idx, chosen]
                        selected.append(position)
                        same = (positions - position[:, None]).abs().amax(dim=(-2, -1)) <= DISTINCT_TOLERANCE
                        gains = gains.masked_fill(same, -torch.inf)
                        gains[:, 0] = 0
                    displacement = (torch.stack(selected, dim=1) - env.T[:, None]) / env.dmax
                    directions, tangents = direction_basis(gradient)
                    target = torch.stack(((displacement * directions[:, None]).sum(dim=-1),
                                          (displacement * tangents[:, None]).sum(dim=-1)), dim=-1)
                    batches.append((inputs, gradient, target.float()))
                obs, _, _, _, _ = env.step_controls(**policy.act(env, obs))
            print("DATA_DONE", round_id, seed, flush=True)
        return tuple(torch.cat(items) for items in zip(*batches))

    def fit(self):
        torch.manual_seed(0)
        self.continuous = ContinuousSteps(self.proposer, self.cfg["system"]["N"]).to(self.device)
        self.continuous.requires_grad_(True)
        opt = torch.optim.AdamW(self.continuous.parameters(), lr=.001)
        log = CSVLogger(self.out / "train.csv")
        for round_id in range(2):
            self.continuous.eval()
            inputs, gradient, target = self.training_batch(round_id)
            self.continuous.train()
            for epoch in range(1 if self.args.smoke else 16):
                losses = []
                for indexes in torch.randperm(len(inputs), device=self.device).split(128):
                    pred = self.continuous(inputs[indexes], gradient[indexes])
                    loss = F.smooth_l1_loss(pred, target[indexes], beta=.1)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite motion training loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.continuous.parameters(), 1.)
                    opt.step()
                    losses.append(loss.detach())
                log.write(dict(round=round_id, epoch=epoch + 1, examples=len(inputs),
                               loss=torch.stack(losses).mean().item()))
            torch.save(self.continuous.state_dict(), self.out / f"learned_round{round_id + 1}.pt")
            print("FIT_DONE", round_id, len(inputs), flush=True)
        self.continuous.requires_grad_(False).eval()

    @torch.no_grad()
    def audit_positions(self, method):
        env, policy = self.setup(method, "nominal", self.batch)
        obs = env.reset(seed=200000, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
        output = CSVLogger(self.out / "position_audit.csv")
        for slot in range(4 if self.args.smoke else env.N_s):
            raw, choice, valid = policy.decide(env, obs)
            if slot % 15 == 0:
                pga = pga_target(env, env.T, env.pga_iters, env.pga_step)["T_target"]
                pga = env.T + torch.where((pga - env.T).norm(dim=-1, keepdim=True) >= .1 * env.dmax,
                                          pga - env.T, 0.)
                gains = candidate_targets(env, [*raw.unbind(1), pga], .5)
                options = gains[:, :-1].masked_fill(~valid, -torch.inf)
                selected = options.gather(1, choice[:, None]).squeeze(1)
                for index, (chosen, best, target, count) in enumerate(zip(
                    selected.tolist(), options.amax(dim=1).tolist(), gains[:, -1].tolist(),
                    valid.sum(dim=1).tolist(),
                )):
                    output.write(dict(seed=200000, slot=slot, instance=index,
                                      chosen_gain=chosen, best_gain=best, pga_gain=target, n_unique=count))
            obs, _, _, _, _ = env.step_controls(T_raw=pick(list(raw.unbind(1)), choice))

    def comparison(self, method, condition, directory, reference):
        rows = read_csv(directory / f"episodes_{condition}_{reference}.csv")
        expected = [(seed, i) for seed in range(200000, 200004) for i in range(50)]
        if [(row["seed"], row["instance"]) for row in rows] != expected:
            raise ValueError(f"{reference} does not match the paired validation bank")
        self.results[condition, reference] = np.array([row["rate"] for row in rows])
        self.contrast(condition, method, reference)

    def run(self):
        if self.args.task == "latency":
            torch.set_num_threads(1)
            self.continuous = ContinuousSteps(self.proposer, self.cfg["system"]["N"]).to(self.device)
            self.continuous.load_state_dict(torch.load(self.args.learned, weights_only=True, map_location=self.device))
            self.continuous.eval()
            for method in (REFERENCE, *METHODS, "gs_full"):
                self.sample(method)
            return
        method = self.args.variant
        if method == "learned_steps":
            self.fit()
        write_csv(self.out / "model.csv", [dict(method=method, seed=0, shortlist=SHORTLIST,
            proposer_params=sum(p.numel() for p in self.proposer.parameters()),
            continuous_params=sum(p.numel() for p in self.continuous.parameters()) if self.continuous else 0)])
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
    parser.add_argument("--variant", choices=METHODS)
    parser.add_argument("--learned", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.variant is None) == (args.learned is None):
        parser.error("Pass exactly one of --variant and --learned")
    args.task = "latency" if args.learned else "fourier_motion_tuning"
    args.terminal = None
    MotionTuning(args).run()
