"""Neural beam directions around a single MMSE solution or normalized channels."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache

import torch
from torch import nn

from common.config_manager import load_config
from common.paths import resolve_path
from envs.beamforming import mmse_precoder, scale_to_power
from envs.robust_aod import g0_stack


class NeuralBeamformer(nn.Module):
    """Predict beam directions and power fractions from quantities available at the AP."""

    needs_obs = False

    def __init__(self, n_antennas: int, n_users: int, width: int, mmse_anchor: bool = False) -> None:
        super().__init__()
        self.n_antennas = n_antennas
        self.n_users = n_users
        self.n_links = n_users + 1
        self.mmse_anchor = mmse_anchor
        self.residual_scale = 1.0
        self.projection_ridge = 0.0
        inputs = 2 * self.n_links * n_antennas + 2 * self.n_links ** 2 + self.n_links
        inputs += 2 * n_antennas + 4
        outputs = 2 * n_users * (self.n_links + n_antennas)
        if mmse_anchor:
            inputs += 2 * n_antennas * n_users
        else:
            outputs += n_users
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))
        nn.init.normal_(self.net[-1].weight, std=0.0 if mmse_anchor else 0.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, env, est: dict) -> torch.Tensor:
        links = torch.cat((est["Hc"], est["h0"][:, None, :]), dim=1)
        magnitudes = torch.linalg.vector_norm(links, dim=-1).clamp_min(1e-12)
        directions = links / magnitudes[..., None]
        gram = directions @ directions.conj().transpose(-1, -2)
        scales = torch.stack((env.p_max.log(), torch.full_like(env.p_max, env.p_th).log(),
                              est["eps_rho"], est["eps_g"] / est["g0_norm"].clamp_min(1e-12)), dim=-1)
        features = [directions.real.flatten(1), directions.imag.flatten(1), gram.real.flatten(1),
                    gram.imag.flatten(1), magnitudes.log(), (est["Tc"] / env.A).flatten(1), scales]
        if self.mmse_anchor:
            penalty = env.mu_mmse(est, torch.zeros_like(env.p_max))
            anchor = mmse_precoder(est["H"], est["Sigma_k"].sum(1), est["G0"], penalty, env.p_max)
            normalized = anchor / env.p_max.sqrt()[:, None, None]
            features.extend((normalized.real.flatten(1), normalized.imag.flatten(1)))
        outputs = self.net(torch.cat(features, dim=-1).float()).double()
        complex_parts = outputs if self.mmse_anchor else outputs[:, self.n_users:]
        pairs = complex_parts.reshape(env.B, self.n_links + self.n_antennas, self.n_users, 2)
        params = torch.complex(pairs[..., 0], pairs[..., 1])
        mix, residual = params.split((self.n_links, self.n_antennas), dim=1)
        correction = directions.transpose(1, 2) @ mix + residual
        if self.mmse_anchor:
            if self.projection_ridge > 0.0:
                rows = g0_stack(est["F0"], est["Tc"], env.sampler.Lw)
                rows = rows / torch.linalg.vector_norm(rows, dim=-1, keepdim=True).clamp_min(1e-12)
                adjoint = rows.conj().transpose(-1, -2)
                gram = rows @ adjoint
                eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
                correction = correction - adjoint @ torch.linalg.solve(
                    gram + self.projection_ridge * eye, rows @ correction)
            scale = self.residual_scale * env.p_max.sqrt()[:, None, None]
            return scale_to_power(anchor + scale * correction, env.p_max)
        # Channel directions initialize a usable search point. The full complex residual spans C^N.
        initial = directions[:, :self.n_users].transpose(1, 2)
        beam = initial + correction
        norm = torch.linalg.vector_norm(beam, dim=1, keepdim=True)
        unit = torch.where(norm > 1e-12, beam / norm.clamp_min(1e-12), initial)
        powers = env.p_max[:, None] * outputs[:, :self.n_users].softmax(dim=-1)
        return unit * powers.sqrt()[:, None, :]

    def act(self, env, _obs) -> dict:
        return {"beamformer": lambda est: self(env, est), "rescale": True}



@lru_cache(maxsize=4)
def _load_beamformer(path: str) -> NeuralBeamformer:
    checkpoint = resolve_path(path)
    cfg = load_config(checkpoint.with_name("config.yaml"))
    options = cfg["beam_pilot"]
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = NeuralBeamformer(cfg["system"]["N"], cfg["system"]["K"], options["hidden"],
                                mmse_anchor=options.get("mmse_anchor", False))
    model.load_state_dict(snapshot["beamformer"])
    model.projection_ridge = float(snapshot.get("projection_ridge", 0.0))
    model.residual_scale = float(snapshot.get("residual_scale", 1.0))
    return model.requires_grad_(False).eval()


def load_frozen_beamformer(path: str, n: int, k: int, device: torch.device) -> NeuralBeamformer:
    model = _load_beamformer(str(resolve_path(path).resolve(strict=True)))
    if (model.n_antennas, model.n_users) != (n, k):
        raise ValueError("Frozen beamformer N and K must match the environment")
    return deepcopy(model).to(device)
