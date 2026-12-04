"""Evaluate frozen MONET policies over the Mao-style virtual AoD grid."""

import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import torch

from common.config_manager import load_config, save_yaml
from common.logger import read_csv, write_csv
from common.paths import BASELINE_DIR
from common.seed import resolve_device
from common.sum_rate import SLOT_RATE_COLUMNS, slot_rate_rows, sum_rates_across_episodes, write_slot_rate_report
from envs import CovertMAEnv
from evaluate import load_policy
from evaluate_fourier_cache import CONFIG
from networks.direct_motion import ACTION_DIM as DIRECT_ACTION_DIM
from networks.direct_motion import DirectMotionPolicy, METHODS as DIRECT_METHODS
from networks.fourier_cache_motion import FourierCachePolicy
from networks.mlp_mask_ranker import load_mlp_proposer
from study_fourier_physics_features import make_ranker, rank_action
from train_mlp_physics import load_mask_proposer

sys.path.insert(0, str(BASELINE_DIR))
from gs_full.policy import GSFullPolicy
from bsum_pda.policy import BSUMPDAPolicy
from fpa_wmmse.policy import FPAWMMSEPolicy


MU_GRID = (0.0, 0.10, 0.20, 0.30, 0.35)
METHODS = ("fourier", "physics", "pga_wmmse")
PHYSICS_METHODS = ("physics", "mlp_physics")
CHECKPOINT_METHODS = ("ppo_mlp", "hung_ppo", "hung_td3")
SOLVER_METHODS = ("mao_ma_pda", "fpa_wmmse")
ADDED_BASELINES = ("hung_ppo", "hung_td3", *SOLVER_METHODS)
BASELINE_LABELS = {
    "mao_ma_pda": ("bsum_pda", BSUMPDAPolicy),
    "fpa_wmmse": ("fpa_wmmse", FPAWMMSEPolicy),
}
LABELS = {"fourier": "Fourier", "physics": "Fourier + physics", "pga_wmmse": "PGA–WMMSE"}
EPISODE_COLUMNS = ("mean_covert_sum_rate", "viol_rate", "chi_mean", "eta_mov_mean", "changed_frac")


def make_environment(args, method, mu, device):
    cfg = load_config(CONFIG)
    cfg["monet"]["virtual_aod_mu"] = mu
    if method in CHECKPOINT_METHODS:
        saved = load_config(args.ppo_run / "config.yaml")
        algo = "ppo_mlpm" if method == "ppo_mlp" else method + "_orig"
        if saved.get("algo") != algo or saved.get("experiment") != "monet_fd" or saved.get("seed") != args.train_seed:
            raise ValueError(f"Expected full-duplex {algo}, seed {args.train_seed}")
        if any(saved["system"][key] != cfg["system"][key] for key in ("N", "K")):
            raise ValueError("Checkpoint dimensions differ from the reference grid")
        for key in ("algo", "trainer", "env", "network", "ppo", "cmdp", "beamforming"):
            cfg[key] = saved[key]
        if method == "hung_td3":
            cfg["td3"] = saved["td3"]
    elif method in SOLVER_METHODS:
        name, _ = BASELINE_LABELS[method]
        saved = load_config(BASELINE_DIR / "configs" / f"{name}.yaml")
        config_key = "bsum" if method == "mao_ma_pda" else name
        cfg["algo"], cfg["trainer"], cfg["env"] = method, "none", saved["env"]
        cfg[config_key] = saved[config_key]
        cfg["env"].update(obs_grad=False, obs_target=False)
        cfg["env"]["interface_overrides"] = dict(use_margin=False)
        if method == "mao_ma_pda":
            cfg["env"]["interface_overrides"]["rescale"] = False
            # The smoke run checks the protocol and solver with a short iteration budget.
            if args.slots is not None:
                cfg["bsum"].update(M_max=1, S_max=5, slot_pda_iters=5)
        else:
            cfg["time"]["keep_positions"] = False
            cfg["eval"].update(eval_seed_base=args.seed_base, eval_batch=20,
                               tune_seed_offset=1_000_000, n_tune_ep=args.tune_episodes)
    elif method == "pga_wmmse":
        cfg["env"].update(obs_target=True, move_deadzone=.1, interface_overrides={
            "pos_action": "pga_guided", "bf_mode": "wmmse", "use_margin": False,
        })
    else:
        cfg["env"]["frozen_beamformer_checkpoint"] = str(
            (args.checkpoint_dir / "finetuned_leakage_projected.pt").resolve(strict=True))
        if method in DIRECT_METHODS:
            cfg["algo"], cfg["trainer"] = method, "categorical_ppo"
    env = CovertMAEnv(cfg, n_envs=args.batch, device=device, seed=0, sampling_device="cpu")
    return env, cfg


@torch.no_grad()
def check_pairing(args, device):
    physical, _ = make_environment(args, "fourier", None, device)
    exact, _ = make_environment(args, "pga_wmmse", 0.0, device)
    noisy, _ = make_environment(args, "physics", .35, device)
    for env in (physical, exact, noisy):
        env.reset(seed=args.seed_base, p_max_dBm=30., mu_a=0., keep_positions=False)
    for env in (exact, noisy):
        for key in ("rho_true", "g0_true", "eps_g", "gammaJ", "data_noise_true", "data_noise_est"):
            torch.testing.assert_close(env.mon[key], physical.mon[key], rtol=0., atol=0.)
        torch.testing.assert_close(env.blocks.g_true, physical.blocks.g_true, rtol=0., atol=0.)
        torch.testing.assert_close(env.blocks.g_hat, physical.blocks.g_hat, rtol=0., atol=0.)
    torch.testing.assert_close(exact.mon["rho_hat"], exact.mon["rho_true"][:, :1].expand_as(exact.mon["rho_hat"]),
                               rtol=0., atol=0.)
    error = noisy.mon["rho_hat"] - exact.mon["rho_hat"]
    assert 0 < error.abs().amax().item() <= .35 + 1e-12
    torch.testing.assert_close(noisy.mon["eps_rho"], torch.full_like(noisy.mon["eps_rho"], math.sqrt(2.) * .35))
    print("PAIRING PASS: the true channels, gain errors and jam are identical", flush=True)


@torch.no_grad()
def evaluate_point(args, method, mu, device, ranker, *, proposer=None):
    env, cfg = make_environment(args, method, mu, device)
    point = "nominal" if mu is None else f"{mu:.2f}"
    env_step_policy = method in ("pga_wmmse", *CHECKPOINT_METHODS)
    if method in CHECKPOINT_METHODS:
        policy = load_policy(cfg, args.ppo_run, args.ppo_checkpoint, device)
    elif method in DIRECT_METHODS:
        checkpoint = getattr(args, f"{method}_checkpoint")
        beamformer = Path(cfg["env"]["frozen_beamformer_checkpoint"])
        beamformer_sha256 = hashlib.sha256(beamformer.read_bytes()).hexdigest()
        policy = DirectMotionPolicy(env, checkpoint, method, args.train_seed, beamformer_sha256)
    elif method in SOLVER_METHODS:
        _, factory = BASELINE_LABELS[method]
        policy = factory(cfg, device)
        env.skip_obs_features = not policy.needs_obs
        if method == "fpa_wmmse":
            policy.tune(cfg, {"p_max_dBm": 30., "mu_a": 0.}, device)
            cfg["fpa_wmmse"]["selected_a_mu"] = policy.a_mu
    elif method == "pga_wmmse":
        policy = GSFullPolicy(cfg, device)
    else:
        policy = FourierCachePolicy(env, args.checkpoint_dir, proposer=proposer)
    if method in (*CHECKPOINT_METHODS, *SOLVER_METHODS, *PHYSICS_METHODS, *DIRECT_METHODS):
        # Verify both true and estimated input channels, including the jam realizations.
        reference, _ = make_environment(args, "pga_wmmse", mu, device)
        for scenario in (env, reference):
            scenario.reset(seed=args.seed_base, p_max_dBm=30., mu_a=0., keep_positions=False)
        for key, value in env.mon.items():
            torch.testing.assert_close(value, reference.mon[key], atol=0., rtol=0.)
        for key in ("g_true", "g_hat"):
            torch.testing.assert_close(getattr(env.blocks, key), getattr(reference.blocks, key), atol=0., rtol=0.)
        torch.testing.assert_close(env.T, reference.T, atol=0., rtol=0.)
        del reference
        act_dim = DIRECT_ACTION_DIM if method in DIRECT_METHODS else env.act_dim
        print(f"PAIRING PASS {method} mu={point} obs_dim={env.obs_dim} act_dim={act_dim}", flush=True)
    checkpoint_run = args.ppo_run.name if method in CHECKPOINT_METHODS else ""
    checkpoint_name = args.ppo_checkpoint if checkpoint_run else ""
    if method in DIRECT_METHODS:
        checkpoint_run, checkpoint_name = checkpoint.parent.name, checkpoint.name
    if method in (*CHECKPOINT_METHODS, *SOLVER_METHODS, *PHYSICS_METHODS, *DIRECT_METHODS, "pga_wmmse"):
        cfg["reproducibility"] = dict(train_seed=args.train_seed, checkpoint_run=checkpoint_run,
                                      checkpoint=checkpoint_name, seed_base=args.seed_base)
        if method in PHYSICS_METHODS:
            cfg["reproducibility"]["frozen_common_checkpoint"] = "monet/fourier_cache_exact_2026-12-04"
            cfg["reproducibility"]["selector_train_seed_base"] = 238000 + args.train_seed * 1000
            cfg["reproducibility"]["proposer"] = "fourier" if method == "physics" else "mlp"
            cfg["env"].pop("frozen_beamformer_checkpoint", None)
        if method in DIRECT_METHODS:
            cfg["env"].pop("frozen_beamformer_checkpoint", None)
            cfg["reproducibility"]["beamformer_sha256"] = beamformer_sha256
        save_yaml(cfg, args.out / f"config_{method}_{point}.yaml")
    timing = args.timing
    env.profile_ap = env.timing = timing
    durations = []
    n_slots = env.N_s if args.slots is None else args.slots
    if not 1 <= n_slots <= env.N_s:
        raise ValueError("slots are outside the episode")
    totals = torch.zeros((n_slots, len(SLOT_RATE_COLUMNS)), dtype=torch.float64, device=device)
    rows = []
    columns = (*EPISODE_COLUMNS, "mean_raw_sum_rate")
    for batch in range(-int(timing), args.episodes // args.batch):
        seed = args.seed_base + batch
        if hasattr(policy, "reset_episode"):
            policy.reset_episode(env)
        obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
        metrics = totals.new_zeros((args.batch, len(columns)))
        for slot in range(n_slots):
            changed = torch.zeros(args.batch, dtype=torch.bool, device=device)
            obs_time = env.last_obs_time if timing else 0.
            start = time.perf_counter() if timing else 0.
            if env_step_policy or method in (*SOLVER_METHODS, *DIRECT_METHODS):
                action = policy.act(env, obs)
            else:
                if method in PHYSICS_METHODS:
                    action, changed = rank_action(env, policy, obs, ranker, "physics")
                else:
                    action = policy.act(env, obs)["T_raw"]
            elapsed = time.perf_counter() - start if timing else 0.
            if env_step_policy:
                obs, _, _, _, info = env.step(action)
            elif method in SOLVER_METHODS:
                obs, _, _, _, info = env.step_controls(**action)
            else:
                obs, _, _, _, info = env.step_controls(T_raw=action)
            if batch < 0:
                continue
            if timing:
                durations.append(1000. * (obs_time + elapsed + env.last_ap_step_time))
            totals[slot] += sum_rates_across_episodes(info)
            metrics += torch.stack((info["R_sum_covert"], info["viol"].double(), info["chi"],
                                    info["eta_mov"], changed.double(), info["R_sum"]), dim=1)
        if batch < 0:
            continue
        if not metrics.isfinite().all():
            raise RuntimeError(f"Nonfinite metrics for {method}, mu={point}, seed={seed}")
        for instance, values in enumerate((metrics / n_slots).tolist()):
            rows.append(dict(mu=mu, method=method, train_seed=args.train_seed, seed=seed, instance=instance,
                             **dict(zip(columns, values))))
        print(f"BATCH {method} mu={point} {len(rows)}/{args.episodes}", flush=True)
    means = {column: math.fsum(r[column] for r in rows) / len(rows) for column in columns}
    summary = dict(mu=mu, method=method, episodes=len(rows), slots=n_slots, seed_base=args.seed_base,
                   batch=args.batch, N=env.N, K=env.K, p_max_dBm=30, P_J_dBm=cfg["monet"]["P_J_dBm"],
                   eps_rho=None if mu is None else math.sqrt(2.) * mu, train_seed=args.train_seed,
                   checkpoint_run=checkpoint_run, **means)
    if method == "fpa_wmmse":
        summary["selected_a_mu"] = policy.a_mu
    if timing:
        summary["ms_per_slot"] = math.fsum(durations) / len(durations)
        summary["p95_ms"] = torch.tensor(durations).quantile(.95).item()
    print(f"DONE_POINT {method} mu={point} rate={means['mean_covert_sum_rate']:.6f} "
          f"viol={means['viol_rate']:.4%} chi={means['chi_mean']:.6f}", flush=True)
    return summary, rows, slot_rate_rows(totals, len(rows), mu=mu, method=method, train_seed=args.train_seed)


def run_group(args):
    if args.batch < 1 or args.episodes < 1 or args.episodes % args.batch:
        raise ValueError("episodes must be a positive multiple of batch")
    if not all(mu is None or 0 <= mu <= .35 for mu in args.mu):
        raise ValueError("mu must be in [0, 0.35]")
    if args.timing and args.batch != 1:
        raise ValueError("Timing requires batch 1")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.check_pairing:
        check_pairing(args, device)
    rankers = {}
    for method, path in (("physics", args.rankers), ("mlp_physics", args.mlp_rankers)):
        if method in args.methods:
            saved = torch.load(path, map_location=device, weights_only=True)
            ranker = make_ranker(saved["input_dim"]).to(device).eval()
            ranker.load_state_dict(saved["models"]["physics"])
            rankers[method] = ranker
    proposers = {}
    if "mlp_physics" in args.methods:
        proposers["mlp_physics"] = load_mlp_proposer(args.mlp_proposer, device)
    if "physics" in args.methods and args.fourier_proposer:
        proposers["physics"] = load_mask_proposer(args.fourier_proposer, device, "fourier")
    if args.nominal:
        args.mu = (None,)
    summaries, episodes, by_slot = [], [], []
    for mu in dict.fromkeys(args.mu):
        for method in dict.fromkeys(args.methods):
            summary, rows, slots = evaluate_point(args, method, mu, device, rankers.get(method),
                                                  proposer=proposers.get(method))
            summaries.append(summary)
            episodes.extend(rows)
            by_slot.extend(slots)
            write_csv(args.out / "summary.csv", summaries)
            write_csv(args.out / "episodes.csv", episodes)
            write_slot_rate_report(args.out, by_slot)
    if any(method in DIRECT_METHODS for method in args.methods):
        histories = {}
        for row in episodes:
            values = histories.setdefault((row["method"], row["mu"]), {})
            values[(row["seed"], row["instance"])] = row["mean_covert_sum_rate"]
        pairs = [(DIRECT_METHODS[0], DIRECT_METHODS[1]), *((method, "physics") for method in DIRECT_METHODS)]
        comparisons = [paired_row(histories, method, mu, reference, mu) for mu in dict.fromkeys(args.mu)
                       for method, reference in pairs if (method, mu) in histories and (reference, mu) in histories]
        if comparisons:
            write_csv(args.out / "paired.csv", comparisons)
    print("GROUP_DONE", flush=True)


def paired_row(histories, method, mu, reference, reference_mu):
    first = histories[(method, mu)]
    second = histories[(reference, reference_mu)]
    if first.keys() != second.keys():
        raise ValueError("Methods did not evaluate the same episodes")
    diff = torch.tensor([value - second[key] for key, value in first.items()], dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    indices = torch.randint(diff.numel(), (4000, diff.numel()), generator=generator)
    bootstrap = diff[indices].mean(dim=1)
    return dict(method=method, mu=mu, reference=reference, reference_mu=reference_mu, episodes=diff.numel(),
                delta=diff.mean().item(), ci_low=bootstrap.quantile(.025).item(), ci_high=bootstrap.quantile(.975).item())


def plot_summary(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    grid = sorted({row["mu"] for row in rows})
    for method, marker in zip(METHODS, ("o", "s", "^")):
        points = [row for row in rows if row["method"] == method]
        for ax, key, label in zip(axes, ("mean_covert_sum_rate", "chi_mean"),
                                  ("Covert sum rate (bit/s/Hz)", r"Mean beam scaling $\chi$")):
            ax.plot([r["mu"] for r in points], [r[key] for r in points], marker=marker, label=LABELS[method])
            ax.set(xlabel=r"Maximum virtual AoD error $\mu$", ylabel=label, xticks=grid)
            ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def merge_groups(args):
    grid = sorted(set(args.mu))
    if grid[0] != 0 or any(not 0 <= mu <= .35 for mu in grid):
        raise ValueError("The merged grid must start at mu=0 and stay within [0, 0.35]")
    summaries, episodes, slots = [], [], []
    for source in args.inputs:
        source_run = source.resolve().parents[2].name
        summaries.extend(dict(row, source_run=source_run) for row in read_csv(source / "summary.csv")
                         if row["mu"] in grid)
        episodes.extend(row for row in read_csv(source / "episodes.csv") if row["mu"] in grid)
        slots.extend(row for row in read_csv(source / "sum_rate_by_slot.csv") if row["mu"] in grid)
    summaries.sort(key=lambda row: (row["mu"], METHODS.index(row["method"])))
    if len(summaries) != len(grid) * len(METHODS) or {
        (row["method"], row["mu"]) for row in summaries
    } != {(method, mu) for method in METHODS for mu in grid}:
        raise ValueError("Incomplete sweep or duplicate grid points")
    protocol = ("episodes", "slots", "seed_base", "batch", "N", "K", "p_max_dBm", "P_J_dBm")
    if len({tuple(row[key] for key in protocol) for row in summaries}) != 1:
        raise ValueError("Sweep points differ in their evaluation settings")
    histories = {}
    for row in episodes:
        values = histories.setdefault((row["method"], row["mu"]), {})
        key = row["seed"], row["instance"]
        if key in values:
            raise ValueError("Duplicate episode")
        values[key] = row["mean_covert_sum_rate"]
    for row in summaries:
        if len(histories[(row["method"], row["mu"])]) != row["episodes"]:
            raise ValueError("Episode rows do not match the summary")
    pairs = [paired_row(histories, method, mu, reference, mu) for mu in grid
             for method, reference in (("physics", "fourier"), ("fourier", "pga_wmmse"), ("physics", "pga_wmmse"))]
    pairs.extend(paired_row(histories, method, mu, method, 0.) for method in METHODS for mu in grid[1:])
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "paired.csv", pairs)
    write_slot_rate_report(args.out, slots)
    plot_summary(summaries, args.out / "virtual_aod_sweep.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="task", required=True)
    run = subparsers.add_parser("evaluate")
    run.add_argument("--checkpoint-dir", type=Path)
    run.add_argument("--rankers", type=Path)
    run.add_argument("--mlp-proposer", type=Path)
    run.add_argument("--fourier-proposer", type=Path)
    run.add_argument("--mlp-rankers", type=Path)
    run.add_argument("--direct-vqc-checkpoint", type=Path)
    run.add_argument("--direct-mlp-checkpoint", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--ppo-run", type=Path)
    run.add_argument("--ppo-checkpoint", default="best_model.pt")
    run.add_argument("--methods", nargs="+",
                     choices=(*METHODS, "mlp_physics", "ppo_mlp", *ADDED_BASELINES, *DIRECT_METHODS),
                     default=METHODS)
    run.add_argument("--train-seed", type=int, default=0)
    run.add_argument("--tune-episodes", type=int, default=50)
    run.add_argument("--mu", nargs="+", type=float, default=MU_GRID)
    run.add_argument("--seed-base", type=int, default=200000)
    run.add_argument("--episodes", type=int, default=100)
    run.add_argument("--batch", type=int, default=20)
    run.add_argument("--slots", type=int)
    run.add_argument("--check-pairing", action="store_true")
    run.add_argument("--timing", action="store_true")
    run.add_argument("--nominal", action="store_true", help="Use native AoD rather than the virtual sweep")
    run.set_defaults(func=run_group)
    merge = subparsers.add_parser("merge")
    merge.add_argument("--inputs", required=True, type=Path, nargs="+")
    merge.add_argument("--out", required=True, type=Path)
    merge.add_argument("--mu", nargs="+", type=float, default=MU_GRID)
    merge.set_defaults(func=merge_groups)
    args = parser.parse_args()
    if args.task == "evaluate":
        if any(method in CHECKPOINT_METHODS for method in args.methods) and args.ppo_run is None:
            run.error("--ppo-run is required for checkpoint policies")
        if (args.check_pairing or any(method in ("fourier", *PHYSICS_METHODS, *DIRECT_METHODS)
                                      for method in args.methods)) and not args.checkpoint_dir:
            run.error("--checkpoint-dir is required for Fourier or direct motion policies or --check-pairing")
        for method in DIRECT_METHODS:
            if method in args.methods and getattr(args, f"{method}_checkpoint") is None:
                run.error(f"--{method.replace('_', '-')}-checkpoint is required for {method}")
    args.func(args)


if __name__ == "__main__":
    main()
