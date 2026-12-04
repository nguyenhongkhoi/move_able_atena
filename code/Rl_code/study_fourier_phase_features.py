"""Compare observable phase features against phase features with a geometry MLP."""

import argparse
from pathlib import Path

import torch
from torch import nn

from common.logger import write_csv
from envs.positions import move_and_repair
from study_fourier_selector_tuning import SelectorMotion, SelectorStudy


VARIANTS = ("phase_fourier", "phase_geometry_mlp")


class PhaseRanker(nn.Module):
    def __init__(self, antennas, links, geometry):
        super().__init__()
        self.phase_dim = 72 + 5 * antennas + 2 * antennas * links
        self.geometry_dim = 3 * antennas + 4 if geometry else 0
        self.geometry = nn.Sequential(
            nn.Linear(self.geometry_dim, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(),
        ) if geometry else None
        self.head = nn.Sequential(
            nn.Linear(self.phase_dim + (16 if geometry else 0), 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features):
        if self.geometry is not None:
            features = torch.cat((features[..., :self.phase_dim],
                                  self.geometry(features[..., self.phase_dim:])), dim=-1)
        return self.head(features).squeeze(-1)


class PhaseMotion(SelectorMotion):
    def features(self, env, obs, gradient, targets):
        common = super().features(env, obs, gradient, targets)
        raw = torch.stack(targets[1:], dim=1)
        current = env.T[:, None].expand_as(raw)
        placed, repair = move_and_repair(current.flatten(0, 1), raw.flatten(0, 1),
                                         env.A, env.d_min, env.dmax, env.I_rep)
        placed = placed.reshape_as(raw)
        step = placed - current
        estimated_angles = env.geo.rho_hat.clone()
        if env.monet:
            estimated_angles[:, 0] = env.mon["rho_hat"][:, env.block_idx]
        gains = env.blocks.g_hat[:, env.block_idx]
        weights = gains.abs().square() * env.geo.path_mask[None]
        weights = (weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)).float()
        # Layout coordinates are already measured in wavelengths.
        phase = (2 * torch.pi) * torch.einsum("bcnd,bkld->bcnkl", step.float(), estimated_angles.float())
        weights = weights[:, None, None]
        phase_features = torch.cat(((phase.sin() * weights).sum(dim=-1).flatten(2),
                                    ((phase.cos() - 1.) * weights).sum(dim=-1).flatten(2)), dim=-1)
        features = [common, phase_features]
        if self.model.geometry is not None:
            distances = torch.cdist(placed, placed, compute_mode="donot_use_mm_for_euclid_dist")
            diagonal = torch.eye(env.N, dtype=torch.bool, device=env.device)
            spacing = distances.masked_fill(diagonal, torch.inf).amin(dim=-1)
            displacement = step.norm(dim=-1) / env.dmax
            constraint_slack = (spacing - env.d_min).clamp(0., env.dmax) / env.dmax
            projected = (placed - raw).norm(dim=-1) / env.dmax
            eta = 1. - env.varsigma_m * displacement.amax(dim=-1)
            age = torch.full_like(eta, (env.t % env.T_b) / env.T_b)
            uncertainty = env.mon["eps_rho"][:, env._slot(), None].expand_as(eta)
            geometry = torch.cat((displacement, constraint_slack, projected,
                                  torch.stack((eta, repair.reshape_as(eta), age, uncertainty), dim=-1)), dim=-1)
            features.append(geometry.float())
        return torch.cat(features, dim=-1)


class PhaseStudy(SelectorStudy):
    def build_models(self):
        system = self.cfg["system"]
        torch.manual_seed(0)
        phase = PhaseRanker(system["N"], system["K"] + 1, geometry=False).to(self.device)
        augmented = PhaseRanker(system["N"], system["K"] + 1, geometry=True).to(self.device)
        with torch.no_grad():
            augmented.head[0].weight.zero_()
            augmented.head[0].weight[:, :phase.phase_dim].copy_(phase.head[0].weight)
            augmented.head[0].bias.copy_(phase.head[0].bias)
            for layer in (2, 4):
                augmented.head[layer].load_state_dict(phase.head[layer].state_dict())
        return dict(zip(VARIANTS, (phase, augmented)))

    def build_policy(self, base, env, method):
        return PhaseMotion(base, self.proposer, env, self.models[method], method, self.settings[method])

    def run(self):
        if self.args.variant:
            name = self.args.variant
            model = self.models[name]
            write_csv(self.out / "model.csv", [dict(method=name, seed=0, input_dim=model.phase_dim + model.geometry_dim,
                phase_dim=2 * self.cfg["system"]["N"] * (self.cfg["system"]["K"] + 1),
                geometry_dim=model.geometry_dim, parameters=sum(p.numel() for p in model.parameters()))])
        super().run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "baseline", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=VARIANTS)
    mode.add_argument("--checkpoints", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.timing = args.checkpoints is not None
    args.task = "latency" if args.timing else "phase_features"
    args.terminal = None
    PhaseStudy(args).run()
