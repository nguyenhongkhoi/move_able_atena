"""Train the motion actor against paired move and hold rates in the simulator."""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from agents import LagPPO
from beamforming_leakage_repair import spread_layouts
from common.config_manager import add_common_args, config_from_args
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from envs.beamforming import sinr
from envs.positions import move_and_repair


def movement(env: CovertMAEnv, target: torch.Tensor):
    placed, repair = move_and_repair(env.T, target, env.A, env.d_min, env.dmax, env.I_rep)
    largest = torch.linalg.vector_norm(placed - env.T, dim=-1).amax(-1)
    eta = 1.0 - env.varsigma_m * largest / env.dmax
    return placed, eta, repair


def beam_at(env: CovertMAEnv, positions: torch.Tensor):
    est = env.est_model(positions, normalize_users=True)
    raw = env.frozen_beamformer(env, est)
    W, _ = env.chi_rescale(raw, est, torch.full_like(env.p_max, env.p_th))
    return est, W


def sum_rate(env: CovertMAEnv, positions: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    channels = env.truth(positions)["Hc"]
    return torch.log2(1.0 + sinr(channels, W, env.user_noise(oracle=True))).sum(-1)


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_motion_guidance.yaml", experiment="monet_fd")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = config_from_args(args)
    opts = cfg["motion_warmup"]
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), index)
    set_global_seed(cfg["seed"])
    batch = 8 if args.smoke_test else opts["train_batch"]
    updates = 2 if args.smoke_test else opts["max_updates"]
    env = CovertMAEnv(cfg, n_envs=batch, device=device, seed=cfg["seed"] + 2200)
    agent = LagPPO(env.obs_dim, env.act_dim, cfg, device, cond_idx=env.obs_cond_idx)
    optimizer = torch.optim.Adam(agent.actor.mean.parameters(), lr=opts["lr"])
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = CSVLogger(output / "warmup_log.csv")
    slots = []
    rng = random.Random(cfg["seed"] + 2200)
    p_max = cfg["power"]["summary_p_max_dBm"]
    start = time.perf_counter()
    for index in range(1, updates + 1):
        with torch.no_grad():
            if not slots:
                env.reset(p_max_dBm=p_max, keep_positions=False)
                spread_layouts(env, 2 if args.smoke_test else opts["layout_walk_steps"])
                slots = rng.sample(range(env.N_s), min(env.N_s, opts["slots_per_layout"]))
            env.t = slots.pop()
            est, W_hold = beam_at(env, env.T)
            hold = sum_rate(env, env.T, W_hold)
            env.cqi = sinr(est["Hc"], W_hold)
            obs = env._obs()
            if agent.obs_rms is not None:
                agent.obs_rms.update(obs)
        action = torch.tanh(agent.actor.mean_fn(agent.norm(obs)))
        target = env.action_to_controls(action)["T_raw"]
        placed, eta, repair = movement(env, target)
        _, W = beam_at(env, placed)
        reward = eta * sum_rate(env, placed, W) - env.rho_rep * repair
        gain = (reward - hold).mean()
        optimizer.zero_grad(set_to_none=True)
        (-gain).backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.mean.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        if index == 1 or index % opts["log_every"] == 0 or index == updates:
            log.write({"update": index, "train_pairs": index * batch, "R_move": reward.detach().mean(),
                       "R_hold": hold.mean(), "gain": gain.detach(), "elapsed_s": time.perf_counter() - start})
            safe_print(f"WARMUP update={index} move_minus_hold={gain.item():+.5f}")
    torch.save({"agent": agent.state_dict(), "iteration": 0, "warmup_updates": updates}, output / "warmup.pt")
    safe_print(f"WARMUP_DONE updates={updates} checkpoint={output / 'warmup.pt'}")


if __name__ == "__main__":
    main()
