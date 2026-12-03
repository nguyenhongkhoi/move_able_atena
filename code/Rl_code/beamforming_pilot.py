"""Pilot MONET: train neural beamforming on sum-rate at fixed antenna layouts."""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time

import torch
from torch import nn

from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import CSVLogger, write_csv
from common.paths import BASELINE_DIR
from common.run_manager import RunDir
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from envs.beamforming import sinr
from envs.positions import move_and_repair
from evaluation import evaluate_point

sys.path.append(str(BASELINE_DIR))
from fpa_wmmse.policy import FPAWMMSEPolicy  # noqa: E402


class NeuralBeamformer(nn.Module):
    """Predict beam directions and power fractions from quantities available at the AP."""

    needs_obs = False

    def __init__(self, n_antennas: int, n_users: int, width: int) -> None:
        super().__init__()
        self.n_antennas = n_antennas
        self.n_users = n_users
        self.n_links = n_users + 1
        inputs = 2 * self.n_links * n_antennas + 2 * self.n_links ** 2 + self.n_links
        inputs += 2 * n_antennas + 4
        outputs = 2 * n_users * (self.n_links + n_antennas) + n_users
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))
        nn.init.normal_(self.net[-1].weight, std=0.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, env: CovertMAEnv, est: dict) -> torch.Tensor:
        links = torch.cat((est["Hc"], est["h0"][:, None, :]), dim=1)
        magnitudes = torch.linalg.vector_norm(links, dim=-1).clamp_min(1e-12)
        directions = links / magnitudes[..., None]
        gram = directions @ directions.conj().transpose(-1, -2)
        scales = torch.stack((env.p_max.log(), torch.full_like(env.p_max, env.p_th).log(),
                              est["eps_rho"], est["eps_g"] / est["g0_norm"].clamp_min(1e-12)), dim=-1)
        features = torch.cat((directions.real.flatten(1), directions.imag.flatten(1),
                              gram.real.flatten(1), gram.imag.flatten(1), magnitudes.log(),
                              (est["Tc"] / env.A).flatten(1), scales), dim=-1)
        outputs = self.net(features.float()).double()
        logits, complex_parts = outputs.split((self.n_users, outputs.shape[-1] - self.n_users), dim=-1)
        pairs = complex_parts.reshape(env.B, self.n_links + self.n_antennas, self.n_users, 2)
        params = torch.complex(pairs[..., 0], pairs[..., 1])
        mix, residual = params.split((self.n_links, self.n_antennas), dim=1)
        # Channel directions initialize a usable search point. The full complex residual spans C^N.
        initial = directions[:, :self.n_users].transpose(1, 2)
        beam = initial + directions.transpose(1, 2) @ mix + residual
        norm = torch.linalg.vector_norm(beam, dim=1, keepdim=True)
        unit = torch.where(norm > 1e-12, beam / norm.clamp_min(1e-12), initial)
        powers = env.p_max[:, None] * logits.softmax(dim=-1)
        return unit * powers.sqrt()[:, None, :]

    def act(self, env: CovertMAEnv, _obs) -> dict:
        return {"W_raw": self(env, env.est_model(normalize_users=True)), "rescale": True}


def fit(cfg: dict, model: NeuralBeamformer, device: torch.device, run: RunDir) -> int:
    options = cfg["beam_pilot"]
    rng = random.Random(cfg["seed"])
    env = CovertMAEnv(cfg, n_envs=int(options["train_batch"]), device=device, seed=cfg["seed"])
    env.skip_obs_features = True
    p_max = cfg["power"]["summary_p_max_dBm"]
    opt = torch.optim.AdamW(model.parameters(), lr=float(options["lr"]))
    log = CSVLogger(run / "train_log.csv")
    start = time.perf_counter()
    elapsed = 0.0
    slot_limit = min(int(options["slots_per_batch"]), env.N_s)
    max_updates = int(options["max_updates"])
    log_every = int(options["log_every"])
    seconds = float(options["train_minutes"]) * 60.0
    rate_total = 0.0
    count = 0
    slots: list[int] = []
    for update in range(1, max_updates + 1):
        with torch.no_grad():
            if not slots:
                env.reset(p_max_dBm=p_max)
                # Half of each training batch stays on the reference grid, half jitters once.
                if options["jitter_layouts"]:
                    delta = (2.0 * torch.rand_like(env.T) - 1.0) * env.dmax
                    delta[:env.B // 2] = 0.0
                    env.T, _ = move_and_repair(env.T, env.T + delta, env.A, env.d_min, env.dmax, env.I_rep)
                slots = rng.sample(range(env.N_s), slot_limit)
            env.t = slots.pop()
            est = env.est_model(normalize_users=True)
            channels = env.truth()["Hc"]
            noise = env.user_noise(oracle=True)
        raw = model(env, est)
        constrained, _ = env.chi_rescale(raw, est, torch.full_like(env.p_max, env.p_th))
        rate = torch.log2(1.0 + sinr(channels, constrained, noise)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        (-rate).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        rate_total += rate.detach().item()
        count += 1
        elapsed = time.perf_counter() - start
        done = update == max_updates or elapsed >= seconds
        if update == 1 or update % log_every == 0 or done:
            mean_rate = rate_total / count
            log.write({"update": update, "training_slots": update * env.B, "train_rate": mean_rate,
                       "elapsed_s": elapsed})
            safe_print(f"TRAIN update={update} slots={update * env.B} R_train={mean_rate:.4f} elapsed_s={elapsed:.1f}")
            rate_total = 0.0
            count = 0
        if done:
            return update
    raise ValueError("beam_pilot.max_updates must be positive")


def validate(cfg: dict, model: NeuralBeamformer, device: torch.device, run: RunDir) -> None:
    eval_cfg = cfg["eval"]
    p_max = cfg["power"]["summary_p_max_dBm"]
    mu_a = cfg["csi"]["mu_a"]
    episodes = eval_cfg["n_eval_ep_final"]
    model.eval()
    learned = evaluate_point(cfg, model, p_max, mu_a, episodes, device, timing=False)
    safe_print(f"VALIDATION learned R_bar={learned['R_bar']:.4f} viol={learned['viol_rate']:.4%}")

    reference_cfg = copy.deepcopy(cfg)
    reference_cfg["env"].update(interface="proposed", interface_overrides={"use_margin": False})
    reference_cfg["eval"]["validation_seed_base"] = cfg["beam_pilot"]["reference_tune_seed"]
    reference = FPAWMMSEPolicy(reference_cfg, device)
    classical = evaluate_point(reference_cfg, reference, p_max, mu_a, episodes, device, timing=False)
    safe_print(f"VALIDATION reference R_bar={classical['R_bar']:.4f} viol={classical['viol_rate']:.4%}")

    delta = learned["R_bar"] - classical["R_bar"]
    common = {"pilot_run_id": run.run_id, "seed": cfg["seed"], "experiment": cfg["experiment"],
              "N": cfg["system"]["N"], "K": cfg["system"]["K"], "p_max_dBm": p_max,
              "P_J_dBm": cfg["monet"]["P_J_dBm"], "eval_seed_base": eval_cfg["eval_seed_base"],
              "channel_sampling": eval_cfg["channel_sampling"], "eval_batch": eval_cfg["eval_batch"],
              "is_smoke_test": cfg["runtime"].get("is_smoke_test", False)}
    metrics = ("R_bar", "R_bar_raw", "R_bar_std", "viol_rate", "chi_mean", "eta_mov_mean", "n_episodes")
    rows = [
        {**common, "run_id": run.run_id, "method": "neural_beamforming_pilot",
         "a_mu": None, "reference_tune_seed": None, **{k: learned[k] for k in metrics}},
        {**common, "run_id": f"{run.run_id}_fpa_wmmse_ref", "method": "fpa_wmmse",
         "a_mu": reference.a_mu, "reference_tune_seed": cfg["beam_pilot"]["reference_tune_seed"],
         **{k: classical[k] for k in metrics}},
    ]
    equivalent_viol = learned["viol_rate"] <= classical["viol_rate"]
    threshold = cfg["beam_pilot"]["parity_gap"]
    write_csv(run / "summary.csv", [{**rows[0], "delta_vs_fpa_wmmse": delta,
                                      "meets_pilot_threshold": delta >= -threshold and equivalent_viol}])
    write_csv(run / "comparison.csv", rows)
    safe_print(f"COMPARISON delta={delta:+.4f} output={run / 'comparison.csv'}")


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_beamforming_pilot.yaml", experiment="monet_fd")
    args = parser.parse_args()
    if args.resume:
        parser.error("Use a fresh pilot run")
    # Preserve the run destination supplied by the pilot config across --experiment.
    results = load_config(args.config)["runtime"].get("results_root")
    if results is not None:
        args.overrides.insert(0, f"runtime.results_root={results}")
    cfg = config_from_args(args)
    if (cfg["experiment"] != "monet_fd" or cfg["env"]["antenna_mode"] != "fpa"
            or cfg["eval"]["qimarl_split"] != "validation" or cfg["env"]["bootstrap_cqi_mmse"]):
        parser.error("The pilot requires fixed antennas, monet_fd validation and solver-free CQI")
    if args.smoke_test:
        cfg["beam_pilot"].update(train_batch=8, max_updates=2, log_every=1)
        cfg["eval"].update(n_tune_ep=2, n_eval_ep_final=2, eval_batch=2)
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        limit = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if limit <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), index)
    set_global_seed(cfg["seed"])
    net = NeuralBeamformer(cfg["system"]["N"], cfg["system"]["K"], cfg["beam_pilot"]["hidden"]).to(device)
    run = RunDir(cfg, str(device))
    run.meta["actor_params"] = sum(p.numel() for p in net.parameters())
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path} device={device}")
    updates = fit(cfg, net, device, run)
    torch.save({"beamformer": net.state_dict(), "updates": updates}, run / "last.pt")
    validate(cfg, net, device, run)
    run.finish(updates=updates)


if __name__ == "__main__":
    main()
