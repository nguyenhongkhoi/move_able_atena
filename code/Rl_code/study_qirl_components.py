"""Factorial ablation of the QiRL shortlist and advantage critic at N=6."""

import argparse
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import torch

from common.logger import read_csv, write_csv
from common.seed import resolve_device
from evaluate_virtual_aod import evaluate_point
from study_fourier_physics_features import MIN_GAIN, RATE_GUARD, fit, make_ranker
from train_mlp_physics import load_mask_proposer


FULL = "mps_own_wmmse"
VARIANTS = {
    "classical_ranker": (False, False),
    "classical_ranker_critic": (False, True),
    "mps_shortlist": (True, False),
    "qirl": (True, True),
}
CONTRASTS = (
    ("critic_without_mps", "classical_ranker_critic", "classical_ranker"),
    ("critic_with_mps", "qirl", "mps_shortlist"),
    ("shortlist_without_critic", "mps_shortlist", "classical_ranker"),
    ("shortlist_with_critic", "qirl", "classical_ranker_critic"),
    ("qirl_minus_ranker", "qirl", "classical_ranker"),
)


def assets(args, seed):
    if seed == 0:
        return args.seed_zero_mps, args.seed_zero_critic, args.seed_zero_reference
    stored = args.other_fits / f"N6_s{seed}"
    return stored / "mask/mps.pt", stored / "selector/rankers.pt", args.other_references / f"ant_N6_s{seed}"


def load_critic(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = make_ranker(saved["input_dim"]).to(device)
    model.load_state_dict(saved["models"]["physics"])
    return model.eval().requires_grad_(False)


def fit_classical(args, seed, proposer, device):
    out = args.out / f"fit_classical_s{seed}"
    out.mkdir(parents=True, exist_ok=False)
    settings = SimpleNamespace(checkpoint_dir=args.checkpoint_dir, out=out, antennas=6,
                               batch=4 if args.smoke else 20, slots=31 if args.smoke else 150,
                               stride=15, epochs=1 if args.smoke else 15, train_episodes=8 if args.smoke else 80,
                               train_seed_base=238000 + seed * 1000, model_seed=seed, virtual_mu=None,
                               power_dBm=30., use_mask_shortlist=False)
    print(f"START fit_classical_critic seed={seed}", flush=True)
    return fit(settings, device, proposer=proposer, names=("physics",))["physics"]


def evaluate(args, seed, name, proposer, critic, device, *, timing=False,
             validation=False, min_gain=MIN_GAIN, rate_guard=RATE_GUARD):
    shortlist, use_critic = VARIANTS[name]
    label = f"{name}_s{seed}"
    if validation:
        label = f"validation_{min_gain:.2f}_{rate_guard:.2f}"
    elif timing:
        label = f"timing_{name}"
    out = args.out / label
    out.mkdir(parents=True, exist_ok=False)
    episodes, batch, slots = (10, 1, None) if timing else (100, 20, None)
    if validation:
        episodes = 40
    if args.smoke:
        episodes, batch, slots = (1, 1, 4) if timing else (4, 4, 8)
    config = SimpleNamespace(antennas=6, checkpoint_dir=args.checkpoint_dir, out=out, train_seed=seed,
                             power_dBm=30., jam_dBm=20., seed_base=510000 if validation else 200000 + 1000 * seed,
                             batch=batch, episodes=episodes, slots=slots, timing=timing,
                             selector_train_seed_base=238000 + seed * 1000, mps_rankers=None, mps_proposer=None)
    print(f"START {label}", flush=True)
    summary, rows, _ = evaluate_point(config, FULL, .05, device, critic, proposer=proposer, use_mask_shortlist=shortlist,
                                      use_critic=use_critic, min_gain=min_gain, rate_guard=rate_guard)
    summary.update(method=name, shortlist=shortlist, critic=use_critic, min_gain=min_gain, rate_guard=rate_guard)
    for row in rows:
        row["method"] = name
    write_csv(out / "summary.csv", [summary])
    write_csv(out / "episodes.csv", rows)
    print(f"DONE {label} rate={summary['mean_covert_sum_rate']:.6f}", flush=True)
    return summary, rows


def archived_full(path, seed):
    summary, = (row for row in read_csv(path / "summary.csv") if row["method"] == FULL and row["mu"] == .05)
    expected = dict(N=6, K=3, mu=.05, train_seed=seed, p_max_dBm=30., P_J_dBm=20.,
                    episodes=100, slots=150, batch=20, seed_base=200000 + 1000 * seed)
    if any(summary[key] != value for key, value in expected.items()):
        raise ValueError(f"Archived full QiRL evaluation differs from the protocol for seed {seed}")
    rows = [row for row in read_csv(path / "episodes.csv") if row["method"] == FULL and row["mu"] == .05]
    if len(rows) != 100:
        raise ValueError(f"Archived QiRL episode rows are incomplete for seed {seed}")
    summary.update(method="qirl", shortlist=True, critic=True, min_gain=MIN_GAIN, rate_guard=RATE_GUARD)
    for row in rows:
        row["method"] = "qirl"
    print(f"ARCHIVE PASS QiRL seed={seed} rate={summary['mean_covert_sum_rate']:.6f}", flush=True)
    return summary, rows


def save_report(out, summaries, episodes):
    write_csv(out / "by_seed.csv", summaries)
    write_csv(out / "episodes.csv", episodes)
    lookup = {(row["method"], row["train_seed"]): row for row in summaries}
    seeds = sorted({row["train_seed"] for row in summaries})
    composition = []
    for name in VARIANTS:
        rows = [lookup[name, seed] for seed in seeds]
        rates = [row["mean_covert_sum_rate"] for row in rows]
        averages = {key:mean(row[key] for row in rows)
                    for key in ("viol_rate", "chi_mean", "eta_mov_mean", "changed_frac")}
        composition.append(dict(method=name, seeds=len(seeds), rate=mean(rates),
                                rate_sd=stdev(rates) if len(seeds) > 1 else None, **averages))
    write_csv(out / "composition.csv", composition)
    paired = []
    for label, method, reference in CONTRASTS:
        delta = [lookup[method, seed]["mean_covert_sum_rate"] - lookup[reference, seed]["mean_covert_sum_rate"]
                 for seed in seeds]
        half = 2.776445 * stdev(delta) / len(delta)**.5 if len(delta) == 5 else None
        paired.append(dict(contrast=label, method=method, reference=reference, seeds=len(delta), delta=mean(delta),
                           ci_low=mean(delta)-half if half is not None else None,
                           ci_high=mean(delta)+half if half is not None else None))
    write_csv(out / "paired.csv", paired)


def timing_and_sensitivity(args, device):
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    proposer = load_mask_proposer(args.seed_zero_mps, cpu, "mps")
    classical = load_critic(args.out / "fit_classical_s0/rankers.pt", cpu)
    full = load_critic(args.seed_zero_critic, cpu)
    timings = []
    for name, (shortlist, use_critic) in VARIANTS.items():
        model = (full if shortlist else classical) if use_critic else None
        summary, _ = evaluate(args, 0, name, proposer, model, cpu, timing=True)
        timings.append(summary)
        write_csv(args.out / "timing.csv", timings)
    proposer = load_mask_proposer(args.seed_zero_mps, device, "mps")
    full = load_critic(args.seed_zero_critic, device)
    grid = [(MIN_GAIN, RATE_GUARD), (.05, RATE_GUARD), (.15, RATE_GUARD), (MIN_GAIN, .04), (MIN_GAIN, .12)]
    results = []
    for gain, guard in grid[:1] if args.smoke else grid:
        summary, _ = evaluate(args, 0, "qirl", proposer, full, device, validation=True, min_gain=gain, rate_guard=guard)
        results.append(summary)
        write_csv(args.out / "thresholds.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint-dir", "seed-zero-mps", "seed-zero-critic", "seed-zero-reference",
                 "other-fits", "other-references", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    summaries, episodes = [], []
    for seed in range(1 if args.smoke else 5):
        stored_mps, stored_critic, reference = assets(args, seed)
        proposer = load_mask_proposer(stored_mps, device, "mps")
        classical = fit_classical(args, seed, proposer, device)
        full = load_critic(stored_critic, device) if args.smoke else None
        paired_keys = None
        for name, (shortlist, use_critic) in VARIANTS.items():
            if name == "qirl" and not args.smoke:
                summary, rows = archived_full(reference, seed)
            else:
                model = (full if shortlist else classical) if use_critic else None
                summary, rows = evaluate(args, seed, name, proposer, model, device)
            keys = {(row["seed"], row["instance"]) for row in rows}
            if len(keys) != len(rows) or (paired_keys is not None and keys != paired_keys):
                raise ValueError(f"Episode keys differ for {name}, seed {seed}")
            paired_keys = keys
            summaries.append(summary)
            episodes.extend(rows)
        save_report(args.out, summaries, episodes)
        print(f"SEED_DONE {seed}", flush=True)
    timing_and_sensitivity(args, device)


if __name__ == "__main__":
    main()
