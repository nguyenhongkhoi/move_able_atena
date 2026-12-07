"""Frozen Fourier antenna policy with per-pilot-block score reuse."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from agents.normalizer import RunningMeanStd
from envs.beamforming import sinr
from envs.positions import move_and_repair


def movement(env, raw):
    placed, repair = move_and_repair(env.T, raw, env.A, env.d_min, env.dmax, env.I_rep)
    displacement = torch.linalg.vector_norm(placed - env.T, dim=-1).amax(-1)
    return placed, 1.0 - env.varsigma_m * displacement / env.dmax, repair


def pick(targets, index):
    stacked = torch.stack(targets, dim=1)
    return stacked[torch.arange(index.numel(), device=index.device), index]


class CandidateRanker(nn.Module):
    def __init__(self, observation_dim, antennas, width, device):
        super().__init__()
        self.normalizer = RunningMeanStd(observation_dim, device)
        self.net = nn.Sequential(nn.Linear(observation_dim + 2 * antennas, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, obs, deltas):
        features = self.normalizer.normalize(obs)[:, None].expand(-1, deltas.shape[1], -1)
        scores = self.net(torch.cat((features, deltas.flatten(2).float()), dim=-1)).squeeze(-1)
        return scores - scores[:, :1]


class FourierMaskRanker(nn.Module):
    def __init__(self, input_dim, antennas=6):
        super().__init__()
        self.encoder = nn.Linear(input_dim, 24)
        self.head = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 1 << antennas))

    def context_features(self, inputs):
        angles = torch.pi * self.encoder(inputs).tanh()
        return torch.cat((angles, angles.sin(), angles.cos()), dim=1)

    def forward(self, inputs):
        return self.head(self.context_features(inputs))


class PositionScoreCache:
    def __init__(self, env):
        self.context = None
        self.slot = -1
        self.size = 0
        self.positions = env.T.new_zeros((env.B, 6 * env.T_b, env.N, 2))
        self.rates = env.T.new_zeros(self.positions.shape[:2])
        self.valid = torch.zeros_like(self.rates, dtype=torch.bool)

    def begin_slot(self, env):
        age = env.t if env.mon_cfg["xi_g"] != 0 else None
        context = (env.block_idx, id(env.geo), id(env.blocks), id(env.mon), id(env.p_max), env.p_th, age)
        if self.context != context or env.t <= self.slot:
            self.size = 0
            self.context = context
        self.slot = env.t

    def lookup(self, positions):
        if not self.size:
            return torch.zeros_like(self.valid[:, 0]), self.rates[:, 0]
        equal = (positions[:, None] == self.positions[:, :self.size]).all(dim=-1).all(dim=-1)
        matches = equal & self.valid[:, :self.size]
        rate = torch.where(matches, self.rates[:, :self.size], 0.).amax(dim=1)
        return matches.any(dim=1), rate

    def push(self, positions, rates, missing):
        if self.size < self.rates.shape[1]:
            self.positions[:, self.size] = positions
            self.rates[:, self.size] = rates
            self.valid[:, self.size] = missing
            self.size += 1


class FourierCachePolicy:
    def __init__(self, env, checkpoint_dir: Path, *, proposer=None, use_mask_shortlist: bool = True):
        if not 3 <= env.N <= 8 or env.K != 3 or not env.monet or env.frozen_beamformer is None:
            raise ValueError("Fourier cache policy requires MONET, K=3, N in [3,8], and a frozen beamformer")
        rank = torch.load(checkpoint_dir / "w256.pt", map_location="cpu", weights_only=True)
        self.ranker = CandidateRanker(env.obs_dim, env.N, rank["width"], env.device).to(env.device)
        self.ranker.load_state_dict(rank["ranker"])
        self.ranker.normalizer.load_state_dict(rank["obs_rms"])
        if proposer is None:
            masks = torch.load(checkpoint_dir / "fourier.pt", map_location="cpu", weights_only=True)
            proposer = FourierMaskRanker(masks["input_dim"], env.N)
            proposer.load_state_dict(masks["model"])
        self.proposer = proposer.to(env.device)
        self.use_mask_shortlist = use_mask_shortlist
        for model in (self.ranker, self.proposer):
            model.requires_grad_(False).eval()
        self.map = None
        self.requests = self.evaluations = 0
        self.hits = torch.zeros((), device=env.device, dtype=torch.long)

    def rate(self, env, positions):
        est = env.est_model(positions, normalize_users=True)
        beam = env.frozen_beamformer(env, est)
        beam, _ = env.chi_rescale(beam, est, torch.full_like(env.p_max, env.p_th))
        return torch.log2(1.0 + sinr(est["Hc"], beam)).sum(-1)

    def gradient(self, env):
        with torch.enable_grad():
            positions = env.T.detach().requires_grad_(True)
            (gradient,) = torch.autograd.grad(self.rate(env, positions).sum(), positions)
        return torch.nan_to_num(gradient, nan=0., posinf=0., neginf=0.)

    @staticmethod
    def base_targets(env, gradient):
        magnitude = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
        unit = gradient / magnitude.clamp_min(1e-12)
        relative = gradient / magnitude.amax(dim=1, keepdim=True).clamp_min(1e-12)
        indices = magnitude.squeeze(-1).topk(max(1, env.N // 2), dim=1).indices
        sparse = torch.zeros_like(magnitude).scatter_(1, indices[..., None], 1.) * unit
        perpendicular = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
        steps = [size * unit for size in (.02, .05, .10)]
        steps += [.08 * relative, .06 * sparse, .12 * sparse,
                  .04 * (unit + perpendicular) / 2 ** .5, .04 * (unit - perpendicular) / 2 ** .5]
        return [env.T, *(env.T + step for step in steps)]

    @staticmethod
    def mask_targets(env, gradient):
        direction = F.normalize(gradient, dim=-1, eps=1e-12)
        tangent = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        ids = torch.arange(1 << env.N, device=env.device)
        antennas = torch.arange(env.N, device=env.device)
        active = ((ids[:, None] >> antennas) & 1).bool()
        parity = ((ids[:, None] + antennas) % 2) * 2 - 1
        step = .08 * (direction[:, None] + .55 * parity[None, :, :, None] * tangent[:, None])
        return env.T[:, None] + step * active[None, :, :, None], direction

    def shortlist(self, env, obs, gradient):
        existing = self.base_targets(env, gradient)
        deltas = (torch.stack(existing, dim=1) - env.T[:, None]) / env.dmax
        initial = pick(existing, self.ranker(obs, deltas).argmax(dim=1))
        if not self.use_mask_shortlist:
            return [initial]
        targets, direction = self.mask_targets(env, gradient)
        inputs = torch.cat((self.ranker.normalizer.normalize(obs), direction.flatten(1).float()), dim=1)
        masks = self.proposer(inputs)[:, 1:].topk(4, dim=1).indices + 1
        rows = torch.arange(env.B, device=env.device)
        return [initial, *(targets[rows, mask] for mask in masks.unbind(1))]

    @torch.no_grad()
    def decide(self, env, obs):
        gradient = self.gradient(env)
        shortlist = self.shortlist(env, obs, gradient)
        if self.map is None:
            self.map = PositionScoreCache(env)
        self.map.begin_slot(env)
        scores = []
        for raw in shortlist:
            placed, eta, repair = movement(env, raw)
            hit, cached = self.map.lookup(placed)
            if not bool(hit.all()):
                rate = self.rate(env, placed)
                self.map.push(placed, rate, ~hit)
                cached = torch.where(hit, cached, rate)
                self.evaluations += env.B
            self.hits += hit.sum()
            scores.append(eta * cached - env.rho_rep * repair)
        self.requests += env.B * len(shortlist)
        scores = torch.stack(scores, dim=1)
        scores[:, 0] += .05
        return gradient, shortlist, scores, scores.argmax(dim=1)

    def act(self, env, obs):
        _, shortlist, _, choice = self.decide(env, obs)
        return {"T_raw": pick(shortlist, choice)}
