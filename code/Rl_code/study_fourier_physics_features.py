"""Compare candidate rankers with and without estimated candidate-level link features."""

import argparse
import copy
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.logger import write_csv
from common.seed import resolve_device
from common.sum_rate import SLOT_RATE_COLUMNS, slot_rate_rows, sum_rates_across_episodes, write_slot_rate_report
from envs.channel import channels, field_response
from evaluate_fourier_cache import CONDITIONS, make_environment
from networks.fourier_cache_motion import FourierCachePolicy, movement
from study_fourier_block_decisions import fresh_policy


MODELS = ("context", "physics")
TOP_K = 4
MIN_GAIN = .10
RATE_GUARD = .08
HORIZON = 3
# Six antenna gradient magnitudes, signal and interference for three users, and leakage.
PHYSICS_DIM = 13


def make_ranker(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 64), nn.SiLU(), nn.Linear(64, 64),
                         nn.SiLU(), nn.Linear(64, 1))


def candidate_bank(env, policy, obs):
    gradient, shortlist, scores, choice = policy.decide(env, obs)
    batch = torch.arange(env.B, device=env.device)
    incumbent = torch.stack(shortlist, dim=1)[batch, choice]
    delta = incumbent - env.T
    tangent = torch.stack((-delta[..., 1], delta[..., 0]), dim=-1)
    raw = [incumbent, *shortlist, env.T, env.T + .60 * delta, env.T + 1.40 * delta,
           incumbent + .40 * tangent, incumbent - .40 * tangent]
    # Keep raw actions for execution. Scoring features use the realized positions.
    placed = torch.stack([movement(env, candidate)[0] for candidate in raw], dim=1)
    equal = ((placed[:, :, None] - placed[:, None, :]).abs() <= 1e-10).all(dim=(-1, -2))
    duplicates = equal.tril(diagonal=-1).any(dim=-1)
    return torch.stack(raw, dim=1), placed, gradient, scores[batch, choice], ~duplicates[:, 1:]


def features(env, policy, obs, placed, gradient, *, physics):
    direction = F.normalize(gradient, dim=-1, eps=1e-12)
    inputs = torch.cat((policy.ranker.normalizer.normalize(obs), direction.flatten(1).float()), dim=1)
    context = policy.proposer.context_features(inputs)
    delta = ((placed - env.T[:, None]) / env.dmax).flatten(2)
    count = placed.shape[1]
    common = torch.cat((context[:, None].expand(-1, count - 1, -1),
                        delta[:, :1].expand(-1, count - 1, -1).float(), delta[:, 1:].float()), dim=-1)
    if not physics:
        return F.pad(common, (0, env.N + 2 * env.K + 1))

    est = env.est_model(placed[:, 0], normalize_users=True)
    w0 = env.frozen_beamformer(env, est)
    beam, _ = env.chi_rescale(w0, est, torch.full_like(env.p_max, env.p_th))
    response = field_response(placed.flatten(0, 1) - .5 * env.A,
                              est["rho"].repeat_interleave(count, dim=0), env.geo.path_mask)
    channel = channels(response, est["g_hat"].repeat_interleave(count, dim=0))
    channel = channel.reshape(env.B, count, env.K + 1, env.N)
    power = (channel.conj() @ beam[:, None]).abs().square()
    user_power = power[:, :, 1:]
    signal = user_power.diagonal(dim1=-2, dim2=-1)
    interference = (user_power.sum(dim=-1) - signal).clamp_min(0.)
    leakage = (power[:, :, 0].sum(dim=-1, keepdim=True) / env.p_th).log1p()
    measured = torch.cat((signal.log1p(), interference.log1p(), leakage), dim=-1)
    magnitude = gradient.norm(dim=-1).log1p()[:, None].expand(-1, count - 1, -1)
    return torch.cat((common, magnitude.float(), (measured[:, 1:] - measured[:, :1]).float()), dim=-1)


def rollout_gains(env, policy, raw):
    horizon = min(HORIZON, env.N_s - env.t)
    outcomes = []
    for candidate in raw.unbind(dim=1):
        branch = copy.copy(env)
        follower = fresh_policy(policy)
        next_obs, _, _, _, info = branch.step_controls(T_raw=candidate)
        rate = info["R_sum_covert"].clone()
        for _ in range(1, horizon):
            action = follower.act(branch, next_obs)
            next_obs, _, _, _, info = branch.step_controls(**action)
            rate += info["R_sum_covert"]
        outcomes.append(rate / horizon)
    outcomes = torch.stack(outcomes, dim=1)
    return (outcomes[:, 1:] - outcomes[:, :1]).float()


@torch.no_grad()
def collect(args, device, *, condition, seed_base, episodes, proposer=None):
    env = make_environment(args.checkpoint_dir, condition, args.batch, device,
                           antennas=getattr(args, "antennas", 6), virtual_aod_mu=getattr(args, "virtual_mu", None))
    policy = FourierCachePolicy(env, args.checkpoint_dir, proposer=proposer,
                                use_mask_shortlist=getattr(args, "use_mask_shortlist", True))
    parts = []
    for batch_index in range(episodes // args.batch):
        seed = seed_base + batch_index
        obs = env.reset(seed=seed, p_max_dBm=getattr(args, "power_dBm", 30.), mu_a=0., keep_positions=False)
        for slot in range(args.slots):
            if slot % args.stride == 0:
                raw, placed, gradient, _, valid = candidate_bank(env, policy, obs)
                enriched = features(env, policy, obs, placed, gradient, physics=True)
                parts.append((enriched, valid, rollout_gains(env, policy, raw)))
                action = raw[:, 0]
            else:
                action = policy.act(env, obs)["T_raw"]
            obs, _, _, _, _ = env.step_controls(T_raw=action)
        print(f"COLLECT {condition} seed={seed}", flush=True)
    return tuple(torch.cat(chunks) for chunks in zip(*parts))


def context_only(data, physics_dim=PHYSICS_DIM):
    return F.pad(data[..., :-physics_dim], (0, physics_dim))


@torch.no_grad()
def checkpoint_validation(args, env, policy, model, name, episodes):
    total = torch.zeros((), dtype=torch.float64, device=env.device)
    for batch_index in range(episodes // args.batch):
        obs = env.reset(seed=args.selector_validation_seed_base + batch_index,
                        p_max_dBm=args.power_dBm, mu_a=0., keep_positions=False)
        for _ in range(args.slots):
            raw, _ = rank_action(env, policy, obs, model, name)
            obs, _, _, _, info = env.step_controls(T_raw=raw)
            total += info["R_sum_covert"].sum()
    return (total / (episodes * args.slots)).item()


def fit(args, device, *, proposer=None, names=MODELS):
    data, valid, gains = collect(args, device, condition="nominal",
                                 seed_base=args.train_seed_base, episodes=args.train_episodes, proposer=proposer)
    if not valid.any():
        raise RuntimeError("All collected candidates duplicate the incumbent")
    model_seed = getattr(args, "model_seed", 0)
    torch.manual_seed(model_seed)
    initial = make_ranker(data.shape[-1]).to(device)
    models, logs = {}, []
    validation_episodes = getattr(args, "selector_validation_episodes", 0)
    validation_log = []
    selected_epochs = {}
    if validation_episodes:
        validation_env = make_environment(args.checkpoint_dir, "nominal", args.batch, device,
                                          antennas=args.antennas, virtual_aod_mu=args.virtual_mu)
        validation_policy = FourierCachePolicy(validation_env, args.checkpoint_dir, proposer=proposer,
                                               use_mask_shortlist=getattr(args, "use_mask_shortlist", True))
    for name in names:
        model = copy.deepcopy(initial)
        inputs = data if name == "physics" else context_only(data, getattr(args, "antennas", 6) + 7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
        generator = torch.Generator(device=device).manual_seed(model_seed)
        best_score = -float("inf")
        best_state = None
        for epoch in range(args.epochs):
            order = torch.randperm(len(inputs), device=device, generator=generator)
            for indices in order.split(64):
                prediction = model(inputs[indices]).squeeze(-1)
                mask = valid[indices]
                error = F.smooth_l1_loss(prediction, gains[indices], reduction="none")
                loss = (error * mask).sum() / mask.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                loss = F.smooth_l1_loss(model(inputs).squeeze(-1)[valid], gains[valid])
                logs.append(dict(method=name, epoch=epoch + 1, states=len(inputs), loss=loss.item()))
            if validation_episodes and ((epoch + 1) % 5 == 0 or epoch + 1 == args.epochs):
                score = checkpoint_validation(args, validation_env, validation_policy, model.eval(),
                                              name, validation_episodes)
                if not math.isfinite(score):
                    raise RuntimeError("Nonfinite selector validation rate")
                if score > best_score:
                    best_score = score
                    best_state = copy.deepcopy(model.state_dict())
                    selected_epochs[name] = epoch + 1
                validation_log.append(dict(method=name, epoch=epoch + 1, mean_covert_sum_rate=score,
                                           seed_base=args.selector_validation_seed_base,
                                           episodes=validation_episodes))
                print(f"SELECT {name} epoch={epoch + 1} rate={score:.6f}", flush=True)
                model.train()
        if best_state is not None:
            model.load_state_dict(best_state)
        models[name] = model.eval()
    write_csv(args.out / "train.csv", logs)
    checkpoint = {"input_dim": data.shape[-1], "models": {name: model.state_dict() for name, model in models.items()}}
    if validation_log:
        for row in validation_log:
            row["selected"] = row["epoch"] == selected_epochs[row["method"]]
        write_csv(args.out / "checkpoint_validation.csv", validation_log)
        checkpoint["selected_epochs"] = selected_epochs
        checkpoint["training_seed_base"] = args.train_seed_base
        checkpoint["validation_seed_base"] = args.selector_validation_seed_base
    torch.save(checkpoint, args.out / "rankers.pt")
    return models


@torch.no_grad()
def audit(models, data, condition):
    features_all, valid, gains = data
    truth = gains.masked_fill(~valid, -torch.inf)
    best = truth.max(dim=1).values.clamp_min(0.)
    useful = best > MIN_GAIN
    rows = []
    for name, model in models.items():
        inputs = features_all if name == "physics" else context_only(features_all)
        predicted = model(inputs).squeeze(-1).masked_fill(~valid, -torch.inf)
        top = truth.gather(1, predicted.topk(TOP_K, dim=1).indices).max(dim=1).values.clamp_min(0.)
        retained = useful & (top > MIN_GAIN)
        rows.append(dict(condition=condition, method=name, states=len(best), useful_states=useful.sum().item(),
                         useful_in_top4=retained.sum().item(),
                         recall_at_4=retained.sum().item() / max(1, useful.sum().item()),
                         oracle_pool_gain=best.mean().item(), oracle_top4_gain=top.mean().item(),
                         top4_regret=(best - top).mean().item()))
    return rows


def rank_action(env, policy, obs, model, name, *, min_gain=MIN_GAIN, rate_guard=RATE_GUARD):
    raw, placed, gradient, incumbent_score, valid = candidate_bank(env, policy, obs)
    inputs = features(env, policy, obs, placed, gradient, physics=name == "physics")
    predicted = model(inputs).squeeze(-1).masked_fill(~valid, -torch.inf)
    values, indices = predicted.topk(TOP_K, dim=1)
    batch = torch.arange(env.B, device=env.device)
    selected = raw[:, 0]
    found = torch.zeros(env.B, dtype=torch.bool, device=env.device)
    for rank in range(TOP_K):
        use = (values[:, rank] > min_gain) & ~found
        if not use.any():
            continue
        candidate = raw[batch, indices[:, rank] + 1]
        position, eta, repair = movement(env, candidate)
        score = eta * policy.rate(env, position) - env.rho_rep * repair
        use &= score >= incumbent_score - rate_guard
        selected = torch.where(use[:, None, None], candidate, selected)
        found |= use
    return selected, found


@torch.no_grad()
def validate(args, device, models, condition, *, timing=False):
    env = make_environment(args.checkpoint_dir, condition, args.batch, device)
    env.profile_ap = timing
    summaries, slots, times, histories = [], [], [], {}
    for name in ("fourier", *MODELS):
        policy = FourierCachePolicy(env, args.checkpoint_dir)
        totals = torch.zeros((args.slots, len(SLOT_RATE_COLUMNS)), dtype=torch.float64, device=device)
        outcomes, duration = [], []
        n_changed = 0
        for index in range(-int(timing), args.episodes // args.batch):
            obs = env.reset(seed=args.validation_seed_base + index, p_max_dBm=30., mu_a=0., keep_positions=False)
            rates = []
            for slot in range(args.slots):
                obs_time = env.last_obs_time
                start = time.perf_counter()
                if name == "fourier":
                    raw = policy.act(env, obs)["T_raw"]
                else:
                    raw, changed = rank_action(env, policy, obs, models[name], name)
                policy_time = time.perf_counter() - start
                obs, _, _, _, info = env.step_controls(T_raw=raw)
                if index >= 0:
                    if timing:
                        duration.append(1000. * (obs_time + policy_time + env.last_ap_step_time))
                    if name != "fourier":
                        n_changed += changed.sum()
                    totals[slot] += sum_rates_across_episodes(info)
                    rates.append(info["R_sum_covert"])
            if index >= 0:
                outcomes.append(torch.stack(rates, dim=1).mean(dim=1))
        histories[name] = torch.cat(outcomes).cpu()
        summaries.append(dict(condition=condition, method=name, episodes=args.episodes,
                              mean_covert_sum_rate=histories[name].mean().item(),
                              viol_rate=(totals[:, 1].sum() / (args.slots * args.episodes)).item(),
                              changed_frac=float(n_changed) / (args.slots * args.episodes)))
        slots.extend(slot_rate_rows(totals, args.episodes, condition=condition, method=name))
        if timing:
            distribution = torch.tensor(duration, dtype=torch.float64)
            times.append(dict(method=name, ms_per_slot=distribution.mean().item(),
                              p95_ms=distribution.quantile(.95).item(), slots=len(duration)))
        print(f"VALIDATE {condition} {name} {histories[name].mean().item():.6f}", flush=True)
    pairs = []
    generator = torch.Generator().manual_seed(0)
    indices = torch.randint(args.episodes, (4000, args.episodes), generator=generator)
    for challenger, reference in (("context", "fourier"), ("physics", "fourier"), ("physics", "context")):
        diff = histories[challenger] - histories[reference]
        bootstrap = diff[indices].mean(dim=1)
        pairs.append(dict(condition=condition, method=challenger, reference=reference,
                          delta=diff.mean().item(), ci_low=bootstrap.quantile(.025).item(),
                          ci_high=bootstrap.quantile(.975).item(), episodes=args.episodes))
    return summaries, slots, pairs, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rankers", type=Path)
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--audit-episodes", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--slots", type=int, default=150)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--train-seed-base", type=int, default=238000)
    parser.add_argument("--validation-seed-base", type=int, default=200000)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or not 1 <= args.slots <= 150 or args.stride < 1 or args.epochs < 1:
        parser.error("require batch, stride and epochs >= 1, and slots in 1..150")
    if args.timing and (args.batch != 1 or args.rankers is None):
        parser.error("timing requires --batch 1 and --rankers")
    counts = [args.episodes] if args.rankers else [args.episodes, args.train_episodes, args.audit_episodes]
    if any(count < 1 or count % args.batch for count in counts):
        parser.error("episode counts must be positive multiples of batch")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.rankers:
        saved = torch.load(args.rankers, map_location=device, weights_only=True)
        models = {name: make_ranker(saved["input_dim"]).to(device).eval() for name in MODELS}
        for name, model in models.items():
            model.load_state_dict(saved["models"][name])
    else:
        models = fit(args, device)
    summaries, slots, pairs, times, diagnostics = [], [], [], [], []
    for condition in args.condition or (["nominal"] if args.timing else CONDITIONS):
        if args.rankers is None:
            data = collect(args, device, condition=condition, seed_base=args.validation_seed_base,
                           episodes=args.audit_episodes)
            diagnostics.extend(audit(models, data, condition))
        summary, by_slot, paired, latency = validate(args, device, models, condition, timing=args.timing)
        summaries.extend(summary)
        slots.extend(by_slot)
        pairs.extend(paired)
        times.extend(latency)
    write_csv(args.out / "summary.csv", summaries)
    write_slot_rate_report(args.out, slots)
    write_csv(args.out / "paired.csv", pairs)
    if diagnostics:
        write_csv(args.out / "audit.csv", diagnostics)
    if times:
        write_csv(args.out / "latency.csv", times)


if __name__ == "__main__":
    main()
