"""Build and train residual beamformers for the common-trajectory replay."""
from __future__ import annotations

import copy
import random
import time

import torch

from beamforming_pilot import NeuralBeamformer, update_beamformer
from common.console import safe_print
from common.logger import CSVLogger
from common.run_manager import RunDir
from envs import CovertMAEnv
from envs.positions import move_and_repair


def spread_layouts(env: CovertMAEnv, max_steps: int) -> None:
    """Keep grid and near-grid samples while exploring feasible multi-step positions."""
    steps = torch.randint(2, max_steps + 1, (env.B, 1, 1), device=env.device)
    steps[:env.B // 8] = 0
    steps[env.B // 8:env.B // 4] = 1
    drift = torch.zeros_like(env.T)
    for step in range(max_steps):
        drift = 0.65 * drift + (2.0 * torch.rand_like(env.T) - 1.0) * env.dmax
        target = env.T + torch.where(steps > step, drift, 0.0)
        env.T, _ = move_and_repair(env.T, target, env.A, env.d_min, env.dmax, env.I_rep)


def repair_models(cfg: dict, base: NeuralBeamformer, device: torch.device,
                  run: RunDir) -> dict[str, NeuralBeamformer]:
    opts = cfg["repair_pilot"]
    models = {}
    for alpha in opts["alpha_values"]:
        model = copy.deepcopy(base)
        model.residual_scale = float(alpha)
        models[f"frozen_alpha_{alpha:g}"] = model
    frozen_projected = copy.deepcopy(base)
    frozen_projected.projection_ridge = float(opts["projection_ridge"])
    models["frozen_projected"] = frozen_projected

    trainable = {"finetuned_leakage": copy.deepcopy(base),
                 "finetuned_leakage_projected": copy.deepcopy(frozen_projected)}
    for model in trainable.values():
        model.train()
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=float(opts["lr"]))
                  for name, model in trainable.items()}
    env = CovertMAEnv(cfg, n_envs=int(opts["train_batch"]), device=device, seed=cfg["seed"] + 1000)
    env.skip_obs_features = True
    rng = random.Random(cfg["seed"] + 1000)
    p_max = cfg["power"]["summary_p_max_dBm"]
    slots: list[int] = []
    log = CSVLogger(run / "train_log.csv")
    start = time.perf_counter()
    penalty = float(opts["leakage_penalty"])
    period = int(opts["log_every"])
    max_updates = int(opts["max_updates"])
    for update in range(1, max_updates + 1):
        with torch.no_grad():
            if not slots:
                env.reset(p_max_dBm=p_max, keep_positions=False)
                spread_layouts(env, int(opts["layout_walk_steps"]))
                slots = rng.sample(range(env.N_s), min(env.N_s, int(opts["slots_per_layout"])))
            env.t = slots.pop()
            est = env.est_model(normalize_users=True)
            true_h = env.truth()["Hc"]
            true_noise = env.user_noise(oracle=True)
        samples = {name: update_beamformer(model, optimizers[name], env, est, true_h, true_noise, penalty)
                   for name, model in trainable.items()}
        elapsed = time.perf_counter() - start
        done = update == max_updates or elapsed >= float(opts["train_minutes"]) * 60.0
        if update == 1 or update % period == 0 or done:
            for name, (rate, chi) in samples.items():
                log.write({"method": name, "update": update, "training_slots": update * env.B,
                           "R_train": rate, "chi_mean": chi, "elapsed_s": elapsed})
                safe_print(f"TRAIN {name} update={update} R_train={rate.item():.4f} "
                           f"chi={chi.item():.4f} elapsed_s={elapsed:.1f}")
        if done:
            break
    for name, model in trainable.items():
        model.eval()
        torch.save({"beamformer": model.state_dict(), "updates": update,
                    "projection_ridge": model.projection_ridge, "residual_scale": model.residual_scale}, run / f"{name}.pt")
    run.meta["repair_updates"] = update
    run.save_meta()
    return {**models, **trainable}
