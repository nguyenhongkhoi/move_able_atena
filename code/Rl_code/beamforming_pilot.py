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
from envs.beamforming import mmse_precoder, scale_to_power, sinr
from envs.positions import move_and_repair
from envs.robust_aod import g0_stack
from evaluation import evaluate_point

sys.path.append(str(BASELINE_DIR))
from fpa_wmmse.policy import FPAWMMSEPolicy  # noqa: E402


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

    def forward(self, env: CovertMAEnv, est: dict) -> torch.Tensor:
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

    def act(self, env: CovertMAEnv, _obs) -> dict:
        return {"beamformer": lambda est: self(env, est), "rescale": True}


class MMSEPolicy:
    needs_obs = False

    def act(self, _env, _obs) -> dict:
        return {"bf_mode": "mmse", "rescale": True}


def update_beamformer(model, opt, env, est, channels, noise, penalty: float = 0.0):
    raw = model(env, est)
    constrained, chi = env.chi_rescale(raw, est, torch.full_like(env.p_max, env.p_th))
    rate = torch.log2(1.0 + sinr(channels, constrained, noise)).sum(-1).mean()
    # -2 log(chi) equals the positive log ratio of the pre-covert leakage bound to p_th.
    loss = -rate - 2.0 * penalty * chi.log().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    opt.step()
    return rate.detach(), chi.detach().mean()


def fit(cfg: dict, model: NeuralBeamformer, device: torch.device, run: RunDir) -> tuple[int, int]:
    options = cfg["beam_pilot"]
    rng = random.Random(cfg["seed"])
    env = CovertMAEnv(cfg, n_envs=int(options["train_batch"]), device=device, seed=cfg["seed"])
    env.skip_obs_features = True
    p_max = cfg["power"]["summary_p_max_dBm"]
    opt = torch.optim.AdamW(model.parameters(), lr=float(options["lr"]))
    log = CSVLogger(run / "train_log.csv")
    start = time.perf_counter()
    elapsed = 0.0
    monitor_every = int(options.get("monitor_every", 0))
    best_rate = -float("inf")
    best_update = None
    eval_log = CSVLogger(run / "eval_log.csv")

    def monitor(update: int) -> None:
        nonlocal best_rate, best_update
        metrics = evaluate_point(cfg, model, p_max, cfg["csi"]["mu_a"], options["monitor_episodes"],
                                 device, seed_base=options["monitor_seed"], timing=False)
        rate, viol = metrics["R_bar"], metrics["viol_rate"]
        eval_log.write({"update": update, "R_bar": rate, "viol_rate": viol,
                        "seed_base": options["monitor_seed"], "n_episodes": metrics["n_episodes"]})
        safe_print(f"CHECKPOINT update={update} R_bar={rate:.4f} viol={viol:.4%}")
        if viol <= cfg["eval"]["best_requires_viol_le"] and rate > best_rate:
            best_rate, best_update = rate, update
            torch.save({"beamformer": model.state_dict(), "updates": update}, run / "best_model.pt")

    if monitor_every:
        monitor(0)
        start = time.perf_counter()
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
        rate, _ = update_beamformer(model, opt, env, est, channels, noise)
        rate_total += rate.item()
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
        if monitor_every and (update % monitor_every == 0 or done):
            evaluation_start = time.perf_counter()
            monitor(update)
            start += time.perf_counter() - evaluation_start
        if done:
            return update, best_update if best_update is not None else update
    raise ValueError("beam_pilot.max_updates must be positive")


def validate(cfg: dict, model: NeuralBeamformer, device: torch.device, run: RunDir, selected_update: int) -> None:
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

    results = [(cfg["algo"], learned, run.run_id, None, None),
               ("fpa_wmmse", classical, f"{run.run_id}_fpa_wmmse_ref", reference.a_mu,
                cfg["beam_pilot"]["reference_tune_seed"])]
    mmse = MMSEPolicy()
    if model.mmse_anchor:
        single = evaluate_point(cfg, mmse, p_max, mu_a, episodes, device, timing=False)
        safe_print(f"VALIDATION single_mmse R_bar={single['R_bar']:.4f} viol={single['viol_rate']:.4%}")
        results.insert(1, ("fpa_mmse", single, f"{run.run_id}_fpa_mmse_ref", 0.0, None))

    timing_episodes = int(cfg["beam_pilot"].get("timing_episodes", 0))
    timing = {}
    if timing_episodes:
        timing_cfg = copy.deepcopy(reference_cfg)
        timing_cfg["eval"].update(eval_batch=1, timing_warmup_ep=1)
        torch.set_num_threads(1)
        cpu = torch.device("cpu")
        model.to(cpu)
        for name, policy in ((cfg["algo"], model), ("fpa_mmse", mmse), ("fpa_wmmse", reference)):
            timing[name] = evaluate_point(timing_cfg, policy, p_max, mu_a, timing_episodes, cpu,
                                          timing=True, do_tune=False)["inference_time_ms"]
            safe_print(f"TIMING {name} batch=1 cpu_threads=1 ms_slot={timing[name]:.4f}")

    delta = learned["R_bar"] - classical["R_bar"]
    common = {"pilot_run_id": run.run_id, "seed": cfg["seed"], "experiment": cfg["experiment"],
              "N": cfg["system"]["N"], "K": cfg["system"]["K"], "p_max_dBm": p_max,
              "P_J_dBm": cfg["monet"]["P_J_dBm"], "eval_seed_base": eval_cfg["eval_seed_base"],
              "channel_sampling": eval_cfg["channel_sampling"], "eval_batch": eval_cfg["eval_batch"],
              "is_smoke_test": cfg["runtime"].get("is_smoke_test", False)}
    metrics = ("R_bar", "R_bar_raw", "R_bar_std", "viol_rate", "chi_mean", "eta_mov_mean", "n_episodes")
    rows = []
    for name, scores, run_id, a_mu, tune_seed in results:
        row = {**common, "run_id": run_id, "method": name, "a_mu": a_mu,
               "reference_tune_seed": tune_seed, **{k: scores[k] for k in metrics}}
        if timing:
            row.update(ms_slot_batch1=timing[name], timing_episodes=timing_episodes, timing_device="cpu",
                       timing_threads=1)
        rows.append(row)
    equivalent_viol = learned["viol_rate"] <= classical["viol_rate"]
    threshold = cfg["beam_pilot"]["parity_gap"]
    summary = {**rows[0], "selected_update": selected_update, "delta_vs_fpa_wmmse": delta,
               "meets_pilot_threshold": delta >= -threshold and equivalent_viol}
    if model.mmse_anchor:
        summary["delta_vs_single_mmse"] = learned["R_bar"] - single["R_bar"]
    write_csv(run / "summary.csv", [summary])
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
        if cfg["beam_pilot"].get("monitor_every"):
            cfg["beam_pilot"].update(monitor_every=2, monitor_episodes=2, timing_episodes=2)
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        limit = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if limit <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), index)
    set_global_seed(cfg["seed"])
    pilot = cfg["beam_pilot"]
    net = NeuralBeamformer(cfg["system"]["N"], cfg["system"]["K"], pilot["hidden"],
                          mmse_anchor=pilot.get("mmse_anchor", False)).to(device)
    run = RunDir(cfg, str(device))
    run.meta["actor_params"] = sum(p.numel() for p in net.parameters())
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path} device={device}")
    updates, selected = fit(cfg, net, device, run)
    torch.save({"beamformer": net.state_dict(), "updates": updates}, run / "last.pt")
    if selected != updates:
        best = torch.load(run / "best_model.pt", map_location=device, weights_only=True)
        net.load_state_dict(best["beamformer"])
    validate(cfg, net, device, run, selected)
    run.finish(updates=updates, selected_update=selected)


if __name__ == "__main__":
    main()
