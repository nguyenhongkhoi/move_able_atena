"""Audit and fit block-level motion choices around the frozen Fourier policy."""

import argparse
import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import write_csv
from common.sum_rate import SLOT_RATE_COLUMNS, slot_rate_rows, sum_rates_across_episodes
from common.seed import resolve_device
from evaluate_fourier_cache import make_environment
from networks.fourier_cache_motion import FourierCachePolicy, movement, pick


MODES = ("fourier", "short_step", "alternate")
CONDITIONS = ("nominal", "unseen_aod", "jam_corr_080")
INTERVENTION_SLOTS = 3
MIN_BLOCK_GAIN = .10
LOCAL_GUARD = .20
METRICS = ("rate", "viol", "eta", "chi", "distance", "changed", "early_rate", "late_rate")


def environment(assets, condition, batch, device):
    nominal = condition == "jam_corr_080"
    env = make_environment(assets, "nominal" if nominal else condition, batch, device)
    if nominal:
        env.data_fading_corr = .8
    return env


class BlockRanker(nn.Module):
    def __init__(self, observation_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(observation_dim, 64), nn.SiLU(), nn.Linear(64, len(MODES) - 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def choice(self, obs):
        estimate, index = self.net(obs).max(dim=1)
        return torch.where(estimate > MIN_BLOCK_GAIN, index + 1, 0)


def motion_action(policy, env, obs, mode):
    _, choices, scores, winner = policy.decide(env, obs)
    original = pick(choices, winner)
    untouched = torch.zeros_like(mode, dtype=torch.bool)
    if env.t % env.T_b >= INTERVENTION_SLOTS or not bool(mode.any()):
        return original, untouched

    incumbent, _, _ = movement(env, original)
    current_value = scores.gather(1, winner[:, None])[:, 0]
    raw = original
    use_short = mode == 1
    if bool(use_short.any()):
        short = env.T + .6 * (incumbent - env.T)
        short = torch.where(use_short[:, None, None], short, original)
        placed, eta, repair = movement(env, short)
        moved = (incumbent - env.T).abs().amax(dim=-1) > 1e-8
        changed = (placed - env.T).abs().amax(dim=-1) > 1e-8
        respects_subset = ~(changed & ~moved).any(dim=1)
        value = eta * policy.rate(env, placed) - env.rho_rep * repair
        use_short &= respects_subset & (value >= current_value - LOCAL_GUARD)
        raw = torch.where(use_short[:, None, None], short, raw)

    use_alt = mode == 2
    if bool(use_alt.any()):
        alternate_value, index = scores.scatter(1, winner[:, None], -torch.inf).max(dim=1)
        other = pick(choices, index)
        use_alt &= alternate_value >= current_value - LOCAL_GUARD
        raw = torch.where(use_alt[:, None, None], other, raw)

    placed, _, _ = movement(env, raw)
    changed = (placed - incumbent).abs().amax(dim=(-2, -1)) > 1e-8
    return raw, changed


def fresh_policy(policy):
    branch = copy.copy(policy)
    branch.map = None
    branch.hits = torch.zeros_like(policy.hits)
    branch.evaluations = branch.requests = 0
    return branch


@torch.no_grad()
def run_block(env, policy, obs, mode, timing=None, slot_rate_sums=None):
    steps = min(env.T_b, env.N_s - env.t)
    values = []
    for _ in range(steps):
        observation_time = env.last_obs_time
        start = time.perf_counter()
        action, changed = motion_action(policy, env, obs, mode)
        policy_time = time.perf_counter() - start
        obs, _, _, _, info = env.step_controls(T_raw=action)
        if timing is not None:
            timing.append(1000. * (observation_time + policy_time + env.last_ap_step_time))
        values.append(torch.stack((info["R_sum_covert"], info["viol"].double(), info["eta_mov"],
                                   info["chi"], info["disp_max"], changed.double()), dim=1))
        if slot_rate_sums is not None:
            slot_rate_sums.append(sum_rates_across_episodes(info))
    data = torch.stack(values, dim=1)
    split = min(INTERVENTION_SLOTS, steps)
    early = data[:, :split, 0].mean(dim=1)
    late = data[:, split:, 0].mean(dim=1) if steps > split else early
    return obs, torch.cat((data.mean(dim=1), early[:, None], late[:, None]), dim=1)


@torch.no_grad()
def branch_returns(env, policy, obs):
    outcomes, end_states = [], []
    for index in range(len(MODES)):
        branch_env = copy.copy(env)
        branch_policy = fresh_policy(policy)
        mode = torch.full((env.B,), index, device=env.device, dtype=torch.long)
        next_obs, result = run_block(branch_env, branch_policy, obs, mode)
        end_states.append((branch_env, branch_policy, next_obs))
        outcomes.append(result)
    return torch.stack(outcomes, dim=1), end_states[0]


def features(policy, obs):
    return policy.ranker.normalizer.normalize(obs)


def blocks_to_run(env, args):
    return min(env.n_blocks, args.max_blocks) if args.max_blocks is not None else env.n_blocks


def audit(args, device):
    rows, totals = [], []
    for condition in args.condition or CONDITIONS:
        collected = []
        for index in range(args.episodes // args.batch):
            seed = args.seed_base + index
            env = environment(args.checkpoint_dir, condition, args.batch, device)
            policy = FourierCachePolicy(env, args.checkpoint_dir)
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
            for block in range(blocks_to_run(env, args)):
                outcomes, reference = branch_returns(env, policy, obs)
                collected.append(outcomes.cpu())
                for instance, alternatives in enumerate(outcomes.tolist()):
                    for mode, values in zip(MODES, alternatives):
                        rows.append(dict(condition=condition, seed=seed, block=block, instance=instance,
                                         mode=mode, **dict(zip(METRICS, values))))
                env, policy, obs = reference
        measured = torch.cat(collected)
        gains = measured[:, :, 0] - measured[:, :1, 0]
        for column, name in enumerate(MODES):
            aggregate = measured[:, column].mean(dim=0).tolist()
            gain = gains[:, column]
            totals.append(dict(condition=condition, mode=name, blocks=len(gain), delta=gain.mean().item(),
                               gain_gt_point_1=(gain > MIN_BLOCK_GAIN).double().mean().item(),
                               **dict(zip(METRICS, aggregate))))
        oracle = gains.amax(dim=1)
        totals.append(dict(condition=condition, mode="oracle_per_block", blocks=len(oracle),
                           delta=oracle.mean().item(),
                           gain_gt_point_1=(oracle > MIN_BLOCK_GAIN).double().mean().item()))
    write_csv(args.out / "block_counterfactuals.csv", rows)
    # Keep the same columns in every CSV row, including the oracle statistic.
    keys = tuple(dict.fromkeys(key for row in totals for key in row))
    write_csv(args.out / "audit_summary.csv", [{key: row.get(key, "") for key in keys} for row in totals])


def train(args, device):
    probe = environment(args.checkpoint_dir, "nominal", args.batch, device)
    torch.manual_seed(0)
    model = BlockRanker(probe.obs_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    for round_id in range(2):
        inputs, labels = [], []
        for index in range(args.episodes // args.batch):
            seed = args.seed_base + round_id * 100 + index
            env = environment(args.checkpoint_dir, "nominal", args.batch, device)
            policy = FourierCachePolicy(env, args.checkpoint_dir)
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
            with torch.no_grad():
                for _ in range(blocks_to_run(env, args)):
                    state = features(policy, obs)
                    outcomes, reference = branch_returns(env, policy, obs)
                    inputs.append(state)
                    labels.append((outcomes[:, 1:, 0] - outcomes[:, :1, 0]).float())
                    if round_id:
                        obs, _ = run_block(env, policy, obs, model.choice(state))
                    else:
                        env, policy, obs = reference
        data, target = torch.cat(inputs), torch.cat(labels)
        for epoch in range(15):
            losses = []
            for batch in torch.randperm(len(data), device=device).split(128):
                loss = F.smooth_l1_loss(model.net(data[batch]), target[batch], beta=.2)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite block-ranker loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(loss.detach())
            history.append(dict(round=round_id + 1, epoch=epoch + 1, blocks=len(data),
                                loss=torch.stack(losses).mean().item()))
        write_csv(args.out / "train.csv", history)
        torch.save({"model": model.state_dict(), "obs_dim": probe.obs_dim},
                   args.out / f"block_round{round_id + 1}.pt")


@torch.no_grad()
def validate(args, device):
    state = torch.load(args.model, map_location=device, weights_only=True)
    model = BlockRanker(state["obs_dim"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    rows, summaries, timings, comparisons, slot_rows = [], [], [], [], []
    for condition in args.condition or (("nominal",) if args.timing else CONDITIONS):
        rates = {}
        for method in ("fourier", "block_ranker"):
            env = environment(args.checkpoint_dir, condition, args.batch, device)
            env.timing = env.profile_ap = args.timing
            policy = FourierCachePolicy(env, args.checkpoint_dir)
            times, episode_metrics = [], []
            n_blocks = blocks_to_run(env, args)
            lengths = [min(env.T_b, env.N_s - i * env.T_b) for i in range(n_blocks)]
            n_slots = sum(lengths)
            slot_totals = torch.zeros((n_slots, len(SLOT_RATE_COLUMNS)), dtype=torch.float64, device=device)
            for index in range(-int(args.timing), args.episodes // args.batch):
                seed = args.seed_base + index
                obs = env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)
                blocks = []
                slot_rate_sums = [] if index >= 0 else None
                for _ in range(n_blocks):
                    start = time.perf_counter()
                    choices = (model.choice(features(policy, obs)) if method == "block_ranker"
                               else torch.zeros(env.B, dtype=torch.long, device=device))
                    if args.timing and index >= 0:
                        decision_ms = 1000. * (time.perf_counter() - start)
                        first_index = len(times)
                        obs, block = run_block(env, policy, obs, choices, timing=times,
                                               slot_rate_sums=slot_rate_sums)
                        times[first_index] += decision_ms
                    else:
                        obs, block = run_block(env, policy, obs, choices, slot_rate_sums=slot_rate_sums)
                    blocks.append(block)
                if index >= 0:
                    slot_totals += torch.stack(slot_rate_sums)
                    block_metrics = torch.stack(blocks, dim=1)
                    episode = block_metrics.mean(dim=1)
                    if lengths[-1] != env.T_b:
                        weighted = (block_metrics[:, :, :6] * episode.new_tensor(lengths)[None, :, None])
                        episode[:, :6] = weighted.sum(dim=1) / n_slots
                    episode_metrics.append(episode)
                    for instance, values in enumerate(episode.tolist()):
                        rows.append(dict(condition=condition, method=method, seed=seed, instance=instance,
                                         **dict(zip(METRICS, values)), mean_covert_sum_rate=values[0]))
            combined = torch.cat(episode_metrics)
            rates[method] = combined[:, 0]
            averages = dict(zip(METRICS, combined.mean(dim=0).tolist()))
            summaries.append(dict(condition=condition, method=method, episodes=len(combined), **averages,
                                  mean_covert_sum_rate=averages["rate"]))
            slot_rows.extend(slot_rate_rows(slot_totals, len(combined), condition=condition, method=method))
            if times:
                tensor = torch.tensor(times, dtype=torch.float64)
                timings.append(dict(condition=condition, method=method, slots=len(times),
                                    mean_ms=tensor.mean().item(), median_ms=tensor.quantile(.5).item(),
                                    p95_ms=tensor.quantile(.95).item()))
        diff = rates["block_ranker"] - rates["fourier"]
        rng = torch.Generator().manual_seed(399)
        indices = torch.randint(len(diff), (4000, len(diff)), generator=rng)
        resampled = diff.cpu()[indices].mean(dim=1)
        comparisons.append(dict(condition=condition, episodes=len(diff), delta=diff.mean().item(),
                                ci_low=resampled.quantile(.025).item(), ci_high=resampled.quantile(.975).item(),
                                win_fraction=(diff > 0).double().mean().item()))
    write_csv(args.out / "episodes.csv", rows)
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "sum_rate_by_slot.csv", slot_rows)
    write_csv(args.out / "covert_sum_rate_by_slot.csv", slot_rows,
              fieldnames=("condition", "method", "slot", "episodes", "covert_sum_rate"))
    write_csv(args.out / "paired.csv", comparisons)
    if timings:
        write_csv(args.out / "latency.csv", timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("audit", "train", "validate"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed-base", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--max-blocks", type=int, help="Limit pilot blocks per episode for a smoke run")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.task == "validate" and not args.model:
        parser.error("--model is required for validation")
    if args.timing and args.task != "validate":
        parser.error("--timing is only used for validation")
    if args.max_blocks is not None and args.max_blocks <= 0:
        parser.error("--max-blocks must be positive")
    default_episodes, default_batch = (96, 24) if args.task == "train" else (200, 50)
    args.episodes = args.episodes if args.episodes is not None else (10 if args.timing else default_episodes)
    args.batch = args.batch if args.batch is not None else (1 if args.timing else default_batch)
    args.seed_base = args.seed_base if args.seed_base is not None else (237000 if args.task == "train" else 200000)
    if args.batch <= 0 or args.episodes <= 0 or args.episodes % args.batch:
        parser.error("--episodes must be a positive multiple of --batch")
    if args.timing and args.batch != 1:
        parser.error("--timing requires batch 1")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False, parents=True)
    {"audit": audit, "train": train, "validate": validate}[args.task](args, device)


if __name__ == "__main__":
    main()
