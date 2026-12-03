"""Compare three beamformers on an identical GS-Full antenna trajectory."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import torch

from beamforming_pilot import NeuralBeamformer
from beamforming_leakage_repair import repair_models
from common.config_manager import add_common_args, config_from_args, load_config
from common.console import safe_print, setup_utf8_stdout
from common.logger import write_csv
from common.run_manager import RunDir
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from gs_full.policy import GSFullPolicy


METHODS = ("gs_full_wmmse8", "gs_full_mmse", "gs_full_mmse_neural")
METRICS = {"R_bar": "R_sum_covert", "R_bar_raw": "R_sum", "R_bar_before_chi": "R_sum_before_chi",
           "viol_rate": "viol", "chi_mean": "chi", "eta_mov_mean": "eta_mov", "rep_frac": "rep_frac"}


def assert_same_episode(reference: CovertMAEnv, env: CovertMAEnv) -> None:
    pairs = [(reference.T, env.T), (reference.geo.rho, env.geo.rho),
             (reference.blocks.g_hat, env.blocks.g_hat), (reference.blocks.g_true, env.blocks.g_true)]
    pairs.extend((reference.mon[key], env.mon[key]) for key in
                 ("rho_true", "rho_hat", "g0_true", "data_noise_est", "data_noise_true"))
    if not all(torch.equal(a, b) for a, b in pairs):
        raise RuntimeError("Replay policies did not receive the same episode")


@torch.no_grad()
def replay(cfg: dict, model: NeuralBeamformer, device: torch.device, episodes: int, batch: int,
           warmup: int = 0, timing: bool = False,
           extra_models: dict[str, NeuralBeamformer] | None = None) -> tuple[list[dict], torch.Tensor]:
    eval_cfg = cfg["eval"]
    learned = {METHODS[-1]: model, **(extra_models or {})}
    methods = (*METHODS[:2], *learned)
    method_count = len(methods)
    envs = [CovertMAEnv(cfg, n_envs=batch, device=device, seed=0, sampling_device="cpu") for _ in methods]
    reference = envs[0]
    mover = GSFullPolicy(cfg, device)
    for i, env in enumerate(envs):
        env.skip_obs_features = i != 0
        env.timing = timing
        env.record_unscaled_rate = not timing
    metric_map = METRICS if not timing else {"R_bar": "R_sum_covert"}
    per_episode = []
    elapsed = [0.0] * method_count
    seed_base = int(eval_cfg["eval_seed_base"])
    n_batches = math.ceil(episodes / batch)
    for j in range(-warmup, n_batches):
        p_max = cfg["power"]["summary_p_max_dBm"]
        obs = reference.reset(seed=seed_base + j, p_max_dBm=p_max, mu_a=cfg["csi"]["mu_a"])
        for env in envs[1:]:
            env.reset(seed=seed_base + j, p_max_dBm=p_max, mu_a=cfg["csi"]["mu_a"])
            assert_same_episode(reference, env)
        count = min(batch, episodes - j * batch)
        sums = torch.zeros(method_count, len(metric_map), count, dtype=torch.float64, device=device)
        for _ in range(reference.N_s):
            controls = reference.action_to_controls(mover.act(reference, obs))
            target = controls["T_raw"]
            # One command and identical starting positions. Each method enters the same repair and chi code.
            obs, _, _, _, wmmse = reference.step_controls(**controls)
            _, _, _, _, mmse = envs[1].step_controls(T_raw=target, bf_mode="mmse")
            scores = [wmmse, mmse]
            for env, beam in zip(envs[2:], learned.values()):
                _, _, _, _, info = env.step_controls(T_raw=target,
                    beamformer=lambda est, env=env, beam=beam: beam(env, est))
                scores.append(info)
            if any(not torch.equal(reference.T, env.T) for env in envs[1:]):
                raise RuntimeError("Antenna positions diverged after repair")
            if j >= 0:
                for i, info in enumerate(scores):
                    sums[i] += torch.stack([info[key][:count].double() for key in metric_map.values()])
                    elapsed[i] += envs[i].last_bf_time * count / batch
        if j >= 0:
            per_episode.append(sums.cpu() / reference.N_s)
            safe_print(f"{'TIMING' if timing else 'VALIDATION'} episodes={min((j + 1) * batch, episodes)}/{episodes}")
    scores = torch.cat(per_episode, dim=-1)
    rows = []
    for i, name in enumerate(methods):
        means = {key: scores[i, k].mean().item() for k, key in enumerate(metric_map)}
        if timing:
            means["beamforming_ms_slot_batch1"] = 1000.0 * elapsed[i] / (episodes * reference.N_s)
        else:
            means["chi_rate_loss"] = means["R_bar_before_chi"] - means["R_bar_raw"]
            means["R_bar_std"] = scores[i, 0].std().item() if episodes > 1 else 0.0
        rows.append({"method": name, **means})
    return rows, scores[:, 0, :]


def main() -> None:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(config="code/Rl_code/configs/monet_mmse_trajectory_pilot.yaml", experiment="monet_fd")
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if args.resume:
        parser.error("Replay creates a new evaluation run")
    results = load_config(args.config)["runtime"]["results_root"]
    args.overrides.insert(0, f"runtime.results_root={results}")
    cfg = config_from_args(args)
    if (cfg["experiment"] != "monet_fd" or not cfg["monet"]["data_jamming"]
            or cfg["env"]["antenna_mode"] != "ma" or cfg["eval"]["channel_sampling"] != "cpu"
            or cfg["eval"]["qimarl_split"] != "validation" or not cfg["env"]["obs_target"]):
        parser.error("Replay requires MONET full-duplex, CPU-sampled validation and GS-Full motion")
    checkpoint = args.checkpoint.resolve(strict=True)
    source = load_config(checkpoint.with_name("config.yaml"))
    for key in ("N", "K"):
        if cfg["system"][key] != source["system"][key]:
            parser.error(f"Checkpoint has different {key}")
    if not source["beam_pilot"].get("mmse_anchor"):
        parser.error("The checkpoint must use one-shot MMSE anchoring")
    if args.smoke_test and "repair_pilot" in cfg:
        cfg["repair_pilot"].update(train_batch=8, layout_walk_steps=2, max_updates=2, log_every=1)
    device = resolve_device(cfg["runtime"]["device"])
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - int(cfg["runtime"].get("cuda_reserve_mib", 0)) * 2 ** 20
        if budget <= 0:
            raise RuntimeError("Insufficient CUDA memory after reservation")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), index)
    set_global_seed(cfg["seed"])
    model = NeuralBeamformer(source["system"]["N"], source["system"]["K"], source["beam_pilot"]["hidden"],
                            mmse_anchor=True).to(device)
    snapshot = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(snapshot["beamformer"])
    model.eval()
    cfg["trajectory_pilot"]["checkpoint"] = str(checkpoint)
    run = RunDir(cfg, str(device))
    source_id = checkpoint.parent.name
    run.meta.update(source_run_id=source_id, checkpoint_update=snapshot["updates"],
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    run.save_meta()
    safe_print(f"RUN_ID={run.run_id} output={run.path} source_run={source_id} update={snapshot['updates']}")

    extra = {}
    if "repair_pilot" in cfg:
        extra = repair_models(cfg, model, device, run)
    candidates = {METHODS[-1]: model, **extra}
    options = cfg["trajectory_pilot"]
    ev = cfg["eval"]
    episodes = ev["n_eval_ep_final"]
    batch = min(episodes, ev["eval_batch"])
    rows, rates = replay(cfg, model, device, episodes, batch, extra_models=extra)
    common = {"run_id": run.run_id, "source_run_id": source_id, "source_update": snapshot["updates"],
              "experiment": cfg["experiment"], "N": cfg["system"]["N"], "K": cfg["system"]["K"],
              "p_max_dBm": cfg["power"]["summary_p_max_dBm"], "P_J_dBm": cfg["monet"]["P_J_dBm"],
              "n_episodes": episodes, "eval_batch": batch, "eval_seed_base": ev["eval_seed_base"],
              "channel_sampling": ev["channel_sampling"], "pga_target_iters": cfg["env"]["pga_target_iters"],
              "reference_wmmse_iters": cfg["beamforming"]["wmmse_iters"],
              "is_smoke_test": cfg["runtime"].get("is_smoke_test", False)}
    for i, row in enumerate(rows):
        row.update(common)
        row["delta_vs_wmmse"] = (rates[i] - rates[0]).mean().item()
        if extra:
            candidate = candidates.get(row["method"])
            row.update(residual_scale=candidate.residual_scale if candidate is not None else None,
                       projection_ridge=candidate.projection_ridge if candidate is not None else None,
                       repair_updates=run.meta["repair_updates"] if row["method"].startswith("finetuned_") else 0)
        safe_print(f"RATE method={row['method']} R_bar={row['R_bar']:.5f} viol={row['viol_rate']:.4%} "
                   f"chi_loss={row['chi_rate_loss']:.5f} delta={row['delta_vs_wmmse']:+.5f}")
    write_csv(run / "rate_comparison.csv", rows)

    timing_ep = 1 if args.smoke_test else options["timing_episodes"]
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    for candidate in candidates.values():
        candidate.to(cpu)
    timing_rows, _ = replay(cfg, model.to(cpu), cpu, timing_ep, 1,
                            warmup=options["timing_warmup_episodes"], timing=True, extra_models=extra)
    for row, timed in zip(rows, timing_rows):
        row.update(beamforming_ms_slot_batch1=timed["beamforming_ms_slot_batch1"], timing_device="cpu",
                   timing_threads=1, timing_episodes=timing_ep)
        safe_print(f"TIMING method={row['method']} ms_slot={row['beamforming_ms_slot_batch1']:.4f}")
    write_csv(run / "comparison.csv", rows)
    learned = max(rows[2:], key=lambda row: (row["viol_rate"] <= rows[0]["viol_rate"], row["R_bar"]))
    passed = learned["delta_vs_wmmse"] >= -options["parity_gap"] and learned["viol_rate"] <= rows[0]["viol_rate"]
    if extra:
        passed = passed and learned["R_bar"] > rows[1]["R_bar"]
    write_csv(run / "summary.csv", [{**learned, "delta_vs_mmse": learned["R_bar"] - rows[1]["R_bar"],
                                      "meets_pilot_threshold": passed}])
    run.finish(meets_pilot_threshold=passed)
    safe_print(f"COMPARISON output={run / 'comparison.csv'} meets_pilot_threshold={passed}")


if __name__ == "__main__":
    main()
