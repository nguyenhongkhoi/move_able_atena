"""Compare classical Fourier and simulated VQC proposals for coordinated antenna motion."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import write_csv
from study_motion_ranked_joint import candidate_targets, movement, pick
from study_ranked_beam_width import BeamWidth

KINDS = ("fourier", "vqc")
CONDITIONS = ("nominal", "unseen_aod")


class MaskProposer(nn.Module):
    def __init__(self, kind, features):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Linear(features, 24)
        if kind == "fourier":
            self.head = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 64))
        else:
            self.readout = nn.Parameter(torch.linspace(-.15, .15, 6))
            states = torch.arange(64)
            bits = (states[:, None] >> torch.arange(6)) & 1
            parity = (bits * bits.roll(1, dims=1)).sum(dim=1) % 2
            self.register_buffer("cz_phase", 1. - 2. * parity)

    @staticmethod
    def rotate_y(state, angle, bit):
        pairs = state.reshape(len(state), -1, 2, 1 << bit)
        zero, one = pairs.unbind(dim=2)
        cosine, sine = torch.cos(angle / 2)[:, None, None], torch.sin(angle / 2)[:, None, None]
        return torch.stack((cosine * zero - sine * one, sine * zero + cosine * one), dim=2).reshape_as(state)

    def forward(self, features):
        angles = torch.pi * self.encoder(features).tanh()
        if self.kind == "fourier":
            return self.head(torch.cat((angles, angles.sin(), angles.cos()), dim=1))
        state = torch.zeros((len(features), 64), dtype=torch.complex64, device=features.device)
        state[:, 0] = 1
        basis = torch.arange(64, device=features.device)
        for layer in range(2):
            for bit in range(6):
                state = self.rotate_y(state, angles[:, layer * 12 + bit], bit)
                sign = ((basis >> bit) & 1).float() - .5
                state = state * torch.exp(1j * angles[:, layer * 12 + 6 + bit, None] * sign)
            state = state * self.cz_phase
        for bit in range(6):
            state = self.rotate_y(state, self.readout[bit].expand(len(features)), bit)
        return (state.abs().square() + 1e-8).log()


def mask_bank(env, policy, obs, gradient):
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    perpendicular = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    ids = torch.arange(64, device=env.device)
    active = ((ids[:, None] >> torch.arange(6, device=env.device)) & 1).bool()
    # Alternate signed lateral components across antennas and across mirror patterns.
    parity = ((ids[:, None] + torch.arange(6, device=env.device)) % 2) * 2 - 1
    move = .08 * (direction[:, None] + .55 * parity[None, :, :, None] * perpendicular[:, None])
    targets = env.T[:, None] + move * active[None, :, :, None]
    inputs = torch.cat((policy.ranker.normalizer.normalize(obs), direction.flatten(1).float()), dim=1)
    return targets, inputs


class ProposedMotion:
    needs_obs = True

    def __init__(self, base, proposer, shortlist_size=4, step_scales=(1.,), diversity_penalty=0.):
        self.base = base
        self.menu = base.menu
        self.proposer = proposer
        self.shortlist_size = shortlist_size
        self.step_scales = step_scales
        self.diversity_penalty = diversity_penalty

    def select_masks(self, env, ranks):
        if not self.diversity_penalty:
            return ranks.topk(self.shortlist_size, dim=1).indices + 1
        ids = torch.arange(1, 64, device=env.device)
        bits = (ids[:, None] >> torch.arange(6, device=env.device)) & 1
        options = ranks.clone()
        selected = []
        for _ in range(self.shortlist_size):
            index = options.argmax(dim=1)
            selected.append(index + 1)
            distance = (bits[None] != bits[index, None]).sum(dim=2)
            options = options - self.diversity_penalty * (2 - distance).clamp_min(0)
            options.scatter_(1, index[:, None], -torch.inf)
        return torch.stack(selected, dim=1)

    def act(self, env, obs):
        _, _, _, _, shortlist, _, choice = self.decision(env, obs)
        return {"T_raw": pick(shortlist, choice)}

    def build_shortlist(self, env, obs):
        gradient = self.menu.position_gradient(env)
        targets, inputs = mask_bank(env, self.base, obs, gradient)
        existing = self.menu.propose(env, gradient)
        deltas = (torch.stack(existing, dim=1) - env.T[:, None]) / env.dmax
        initial_index = self.base.ranker(obs, deltas).argmax(dim=1)
        initial = pick(existing, initial_index)
        ranks = self.proposer(inputs)[:, 1:]
        masks = self.select_masks(env, ranks)
        batch = torch.arange(env.B, device=env.device)
        shortlist = [initial]
        for index in masks.unbind(1):
            target = targets[batch, index]
            for scale in self.step_scales:
                shortlist.append(target if scale == 1. else env.T + scale * (target - env.T))
        return gradient, initial_index, masks, ranks, shortlist

    def decision(self, env, obs):
        gradient, initial_index, masks, ranks, shortlist = self.build_shortlist(env, obs)
        scores = []
        for raw in shortlist:
            placed, eta, repair = movement(env, raw)
            scores.append(eta * self.menu.score(env, placed, None) - env.rho_rep * repair)
        # A positive margin lets the learned rollout choice break near ties.
        scores = torch.stack(scores, dim=1)
        decision_scores = scores.clone()
        decision_scores[:, 0] += .05
        return gradient, initial_index, masks, ranks, shortlist, scores, decision_scores.argmax(dim=1)


class MaskStudy(BeamWidth):
    def __init__(self, args):
        super().__init__(args)
        if self.cfg["system"]["N"] != 6:
            raise ValueError("Mask comparison is defined for N=6")
        self.proposers = {}
        self.oracle = []

    def setup(self, method, condition, batch):
        env, base = super().setup("rank256+base", condition, batch)
        if method == "rank256+base":
            return env, base
        kind, _ = method.split("+")
        return env, ProposedMotion(base, self.proposers[kind])

    @torch.no_grad()
    def dataset(self, train):
        vectors, labels = [], []
        for condition in CONDITIONS:
            env, policy = self.setup("rank256+base", condition, 4 if self.args.smoke else 32)
            seeds = (223800,) if self.args.smoke and train else (200000,) if self.args.smoke else (
                range(223800, 223806) if train else range(200000, 200002))
            for seed in seeds:
                obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
                for slot in range(3 if self.args.smoke else env.N_s):
                    if slot % 30 == 0:
                        gradient = policy.menu.position_gradient(env)
                        targets, inputs = mask_bank(env, policy, obs, gradient)
                        gains = candidate_targets(env, list(targets.unbind(1)), .5)
                        if train:
                            vectors.append(inputs)
                            labels.append(gains)
                        else:
                            old = policy.menu.propose(env, gradient)
                            old_best = candidate_targets(env, old, .5).amax(dim=1)
                            all_best = gains.amax(dim=1)
                            row = dict(condition=condition, batch_seed=seed, slot=slot,
                                       original_best=old_best.mean().item(), mask_best=all_best.mean().item(),
                                       added_oracle=(torch.maximum(old_best, all_best)-old_best).mean().item())
                            for kind, model in self.proposers.items():
                                indices = model(inputs)[:, 1:].topk(4, dim=1).indices + 1
                                top = gains.gather(1, indices).amax(dim=1).clamp_min(0)
                                row[kind+"_top4"]=top.mean().item()
                                row[kind+"_added"]=(torch.maximum(old_best,top)-old_best).mean().item()
                            self.oracle.append(row)
                    obs, _, _, _, _ = env.step_controls(**policy.act(env, obs))
                print("DATA", "train" if train else "oracle", condition, seed, flush=True)
        if train:
            return torch.cat(vectors), torch.cat(labels)

    def fit(self, inputs, labels):
        # Soft supervision keeps multiple productive masks in play.
        targets = F.softmax(labels / .25, dim=1)
        stats = []
        for kind in KINDS:
            torch.manual_seed(0)
            model = MaskProposer(kind, inputs.shape[1]).to(self.device)
            if not torch.isfinite(model(inputs[:2])).all():
                raise ValueError("Invalid initial mask scores")
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            generator = torch.Generator(device=self.device).manual_seed(0)
            epochs = 1 if self.args.smoke else 20
            for epoch in range(epochs):
                for idx in torch.randperm(len(inputs), device=self.device, generator=generator).split(128):
                    loss = -(targets[idx] * F.log_softmax(model(inputs[idx]), dim=1)).sum(dim=1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
            self.proposers[kind] = model.eval().requires_grad_(False)
            stats.append(dict(model=kind, parameters=sum(p.numel() for p in model.parameters()),
                              examples=len(inputs), epochs=epochs, final_batch_loss=loss.item()))
            torch.save(dict(model=model.state_dict(), input_dim=inputs.shape[1], kind=kind), self.out / f"{kind}.pt")
            print("FIT_DONE", stats[-1], flush=True)
        write_csv(self.out / "models.csv", stats)

    def run(self):
        self.fit(*self.dataset(train=True))
        self.dataset(train=False)
        write_csv(self.out / "oracle.csv", self.oracle)
        methods = ("rank256+base", "fourier+base", "vqc+base")
        for condition in CONDITIONS:
            for name in methods:
                self.sample(name, condition)
            self.contrast(condition, methods[1], methods[0])
            self.contrast(condition, methods[2], methods[0])
            self.contrast(condition, methods[2], methods[1])
        torch.set_num_threads(1)
        self.device = torch.device("cpu")
        self.base.to(self.device)
        for model in self.proposers.values():
            model.to(self.device)
        self.args.task = "latency"
        self.out = self.out / "timing"
        for method in methods:
            self.results.pop(("nominal", method))
            self.sample(method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--ranker", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "mask_proposal"
    args.terminal = None
    MaskStudy(args).run()
