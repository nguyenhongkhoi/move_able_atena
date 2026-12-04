"""Evaluate the frozen MONET Fourier policy with a separate batch-1 timing mode."""

import argparse
import time
from pathlib import Path

import torch

from common.config_manager import load_config
from common.logger import write_csv
from common.paths import RL_CODE_DIR
from common.seed import resolve_device
from common.sum_rate import SLOT_RATE_COLUMNS, slot_rate_rows, sum_rates_across_episodes, write_slot_rate_report
from envs import CovertMAEnv
from networks.fourier_cache_motion import FourierCachePolicy


CONFIG = RL_CODE_DIR / "configs" / "monet_fourier_cache.yaml"
CONDITIONS = {"nominal": {}, "unseen_aod": {"eps_a_max": .05, "c_a": .10}}


def make_environment(checkpoints, condition, batch, device, *, antennas=6, virtual_aod_mu=None):
    cfg = load_config(CONFIG)
    cfg["monet"].update(CONDITIONS[condition])
    cfg["system"]["N"] = antennas
    if virtual_aod_mu is not None:
        cfg["monet"]["virtual_aod_mu"] = virtual_aod_mu
    cfg["env"]["frozen_beamformer_checkpoint"] = str(
        (checkpoints / "finetuned_leakage_projected.pt").resolve(strict=True))
    return CovertMAEnv(cfg, n_envs=batch, device=device, seed=0, sampling_device="cpu")


@torch.no_grad()
def evaluate(checkpoints, condition, episodes, batch, seed_base, device, timing=False):
    env = make_environment(checkpoints, condition, batch, device)
    env.profile_ap = env.timing = timing
    policy = FourierCachePolicy(env, checkpoints)
    rows, times = [], []
    slot_totals = torch.zeros((env.N_s, len(SLOT_RATE_COLUMNS)), dtype=torch.float64, device=device)
    warmup = int(timing)
    for index in range(-warmup, episodes // batch):
        seed = seed_base + index
        obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
        rates, violations, displacements = [], [], []
        for slot in range(env.N_s):
            obs_time = env.last_obs_time
            start = time.perf_counter()
            action = policy.act(env, obs)
            policy_time = time.perf_counter() - start
            obs, _, _, _, info = env.step_controls(**action)
            if timing and index >= 0:
                times.append(1000. * (obs_time + policy_time + env.last_ap_step_time))
            if index >= 0:
                slot_totals[slot] += sum_rates_across_episodes(info)
            rates.append(info["R_sum_covert"])
            violations.append(info["viol"])
            displacements.append(info["disp_max"])
        if index < 0:
            continue
        slot_rates = torch.stack(rates, dim=1)
        rate = slot_rates.mean(dim=1)
        viol = torch.stack(violations, dim=1).double().mean(dim=1)
        displacement = torch.stack(displacements, dim=1)
        hold = (displacement <= 1e-9).double().mean(dim=1)
        mean_dist = displacement.mean(dim=1)
        for instance, values in enumerate(zip(rate.tolist(), viol.tolist(), hold.tolist(), mean_dist.tolist())):
            rows.append(dict(condition=condition, seed=seed, instance=instance, rate=values[0], viol=values[1],
                             hold_frac=values[2], mean_dist=values[3],
                             mean_covert_sum_rate=values[0]))
    summary = dict(condition=condition, episodes=len(rows),
                   rate=sum(row["rate"] for row in rows) / len(rows),
                   viol_rate=sum(row["viol"] for row in rows) / len(rows),
                   cache_hits=policy.hits.item(), score_requests=policy.requests,
                   score_evaluations=policy.evaluations)
    summary["mean_covert_sum_rate"] = summary["rate"]
    if times:
        latency = torch.tensor(times, dtype=torch.float64)
        summary.update(mean_ms=latency.mean().item(), median_ms=latency.quantile(.5).item(),
                       p95_ms=latency.quantile(.95).item(), timing_slots=len(times))
    by_slot = slot_rate_rows(slot_totals, len(rows), condition=condition)
    return summary, rows, by_slot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed-base", type=int, default=200000)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    episodes = args.episodes if args.episodes is not None else (10 if args.timing else 200)
    batch = args.batch if args.batch is not None else (1 if args.timing else 50)
    if batch <= 0 or episodes <= 0 or episodes % batch:
        parser.error("--episodes must be a positive multiple of --batch")
    if args.timing and batch != 1:
        parser.error("--timing requires batch 1")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    summaries = []
    slot_rates = []
    for condition in args.condition or (["nominal"] if args.timing else CONDITIONS):
        summary, rows, by_slot = evaluate(args.checkpoint_dir, condition, episodes, batch, args.seed_base,
                                          device, args.timing)
        write_csv(args.out / f"episodes_{condition}.csv", rows)
        summaries.append(summary)
        slot_rates.extend(by_slot)
    write_csv(args.out / "summary.csv", summaries)
    write_slot_rate_report(args.out, slot_rates, legacy_labels=("condition",))


if __name__ == "__main__":
    main()
