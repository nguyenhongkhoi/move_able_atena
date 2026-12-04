"""Categorical movement actor for the MONET full-duplex pilot."""

import torch
from torch import nn
from torch.nn import functional as F

from agents.normalizer import RunningMeanStd
from networks.fourier_cache_motion import frozen_beamformer_gradient
from networks.vqc import VQCircuit, vqc_cfg


METHODS = ("direct_vqc", "direct_mlp")
ANTENNAS = 6
GEOMETRY_FEATURES = 7
MASK_ACTIONS = 1 << ANTENNAS
ACTION_DIM = MASK_ACTIONS + 8
LATENT_DIM = 48


def check_environment(env):
    if ((env.N, env.K) != (ANTENNAS, 3) or not env.monet or not env.data_jamming
            or env.mon_cfg["P_J_dBm"] != 20. or env.frozen_beamformer is None):
        raise ValueError("Direct motion requires MONET FD, N=6, K=3, P_J=20, and the frozen beamformer")


def motion_context(env):
    gradient = frozen_beamformer_gradient(env)
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    magnitude = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
    relative = magnitude / magnitude.amax(dim=1, keepdim=True).clamp_min(1e-12)
    positions = env.T / env.A
    diagonal = torch.eye(env.N, device=env.device, dtype=torch.bool)
    separation = torch.cdist(positions, positions).masked_fill(diagonal, torch.inf).amin(-1, keepdim=True)
    edge = torch.minimum(positions, 1. - positions).amin(-1, keepdim=True)
    geometry = torch.cat((positions, direction, relative, separation, edge), dim=-1)
    return geometry.float(), direction, relative


def movement_target(env, choice, direction, relative):
    """Decode the chosen action. The environment projects and repairs this target."""
    antennas = torch.arange(env.N, device=env.device)
    mask = ((choice[:, None] >> antennas) & 1).bool()
    parity = ((choice[:, None] + antennas) % 2) * 2 - 1
    tangent = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    mask_step = .08 * (direction + .55 * parity[..., None] * tangent) * mask[..., None]

    strong = relative.squeeze(-1).topk(env.N // 2, dim=1).indices
    sparse = torch.zeros_like(relative).scatter_(1, strong[..., None], 1.) * direction
    other_steps = torch.stack((
        .02 * direction, .05 * direction, .10 * direction, .08 * relative * direction,
        .06 * sparse, .12 * sparse, .04 * F.normalize(direction + tangent, dim=-1),
        .04 * F.normalize(direction - tangent, dim=-1),
    ), dim=1)
    row = torch.arange(env.B, device=env.device)
    step = torch.where(choice[:, None, None] < MASK_ACTIONS, mask_step,
                       other_steps[row, (choice - MASK_ACTIONS).clamp_min(0)])
    return env.T + step


class MovementActor(nn.Module):
    def __init__(self, observation_dim, method):
        super().__init__()
        self.global_encoder = nn.Sequential(nn.Linear(observation_dim, 128), nn.SiLU(), nn.Linear(128, 64))
        self.antenna_encoder = nn.Sequential(nn.Linear(GEOMETRY_FEATURES, 16), nn.SiLU(), nn.Linear(16, 8))
        self.fusion = nn.Sequential(nn.Linear(64 + ANTENNAS * 8, LATENT_DIM), nn.SiLU())
        self.decoder = nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, ACTION_DIM))
        nn.init.orthogonal_(self.decoder[-1].weight, gain=.01)
        nn.init.zeros_(self.decoder[-1].bias)
        if method == "direct_vqc":
            cfg = vqc_cfg({"vqc": {"n_qubits": 6, "n_layers": 2, "shared_encoding": True}})
            self.head = VQCircuit(LATENT_DIM, cfg)
        elif method == "direct_mlp":
            self.head = nn.Sequential(nn.Linear(LATENT_DIM, 10), nn.SiLU(), nn.Linear(10, 11), nn.Tanh())
        else:
            raise ValueError(f"Unknown movement actor {method}")

    def forward(self, obs, geometry):
        antennas = self.antenna_encoder(geometry).flatten(-2)
        latent = self.fusion(torch.cat((self.global_encoder(obs), antennas), dim=-1))
        return self.decoder(self.head(latent))


class MovementCritic(nn.Module):
    def __init__(self, observation_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(observation_dim + ANTENNAS * GEOMETRY_FEATURES, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, obs, geometry):
        return self.net(torch.cat((obs, geometry.flatten(-2)), dim=-1)).squeeze(-1)


@torch.no_grad()
def greedy_target(actor, normalizer, env, obs):
    geometry, direction, relative = motion_context(env)
    choice = actor(normalizer.normalize(obs), geometry).argmax(dim=-1)
    return movement_target(env, choice, direction, relative)


class DirectMotionPolicy:
    def __init__(self, env, checkpoint, method, train_seed, beamformer_sha256):
        check_environment(env)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["method"], state["observation_dim"], state["train_seed"]) != (method, env.obs_dim, train_seed):
            raise ValueError("Direct motion checkpoint does not match method, observations or training seed")
        if state["beamformer_sha256"] != beamformer_sha256:
            raise ValueError("Direct motion must use its training beamformer")
        self.actor = MovementActor(env.obs_dim, method).to(env.device).eval()
        self.actor.load_state_dict(state["actor"])
        self.normalizer = RunningMeanStd(env.obs_dim, env.device)
        self.normalizer.load_state_dict(state["obs_rms"])

    def act(self, env, obs):
        return greedy_target(self.actor, self.normalizer, env, obs)
