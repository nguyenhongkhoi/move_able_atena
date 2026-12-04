"""Fine-tune the final beam and a bounded position correction over frozen Fourier decisions."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import random
import time

import torch
from torch import nn

from common.logger import write_csv
from common.seed import resolve_device, set_global_seed
from envs.beamforming import project_power
from evaluate_virtual_aod import make_environment, paired_row
from networks.fourier_cache_motion import FourierCachePolicy, movement
from study_fourier_physics_features import make_ranker, rank_action


METHODS = ("phase2", "beam_only", "residual20", "residual10")
CAPS = {"residual20": .20, "residual10": .10}
RATE_FIELDS = ("mean_covert_sum_rate", "viol_rate", "chi_mean", "eta_mov_mean", "residual_frac",
               "residual_near_limit", "residual_fallback")


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def setup(args, device):
    env, cfg = make_environment(args, "physics", args.mu, device)
    if (env.N, env.K) != (6, 3) or not env.data_jamming or cfg["monet"]["P_J_dBm"] != 20:
        raise ValueError("Expected full-duplex MONET seed-0 protocol with N=6, K=3, and fixed 20 dBm jamming")
    policy = FourierCachePolicy(env, args.checkpoint_dir)
    return env, policy


def load_ranker(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    ranker = make_ranker(saved["input_dim"]).to(device).eval().requires_grad_(False)
    ranker.load_state_dict(saved["models"]["physics"])
    return ranker


def reset(env, seed):
    return env.reset(seed=seed, p_max_dBm=30., mu_a=0., keep_positions=False)


@torch.no_grad()
def collect_group(env, policy, ranker, *, seed_base, episodes, slots, stride):
    blocks = []
    for seed in range(seed_base, seed_base + episodes // env.B):
        obs = reset(env, seed)
        times, observations, positions, selected = [], [], [], []
        for slot in range(slots):
            target, _ = rank_action(env, policy, obs, ranker, "physics")
            if slot % stride == 0:
                times.append(slot)
                observations.append(obs.cpu())
                positions.append(env.T.cpu())
                selected.append(movement(env, target)[0].cpu())
            obs, _, _, _, _ = env.step_controls(T_raw=target)
        blocks.append(dict(seed=seed, slot=times, obs=torch.stack(observations),
                           previous=torch.stack(positions), selected=torch.stack(selected)))
        print(f"COLLECT seed={seed} states={len(times) * env.B}", flush=True)
    return blocks


def collect(args, device):
    env, policy = setup(args, device)
    ranker = load_ranker(args.rankers, device)
    slots = env.N_s if args.slots is None else args.slots
    if not 1 <= slots <= env.N_s:
        raise ValueError("Invalid collection slot count")
    if (min(args.episodes, args.holdout_episodes, args.stride) < 1
            or args.episodes % env.B or args.holdout_episodes % env.B):
        raise ValueError("Collection and holdout need complete batches and a positive stride")
    train_end = args.train_seed_base + args.episodes // env.B
    if train_end > args.holdout_seed_base:
        raise ValueError("Training and holdout seed ranges overlap")
    train = collect_group(env, policy, ranker, seed_base=args.train_seed_base,
                          episodes=args.episodes, slots=slots, stride=args.stride)
    holdout = collect_group(env, policy, ranker, seed_base=args.holdout_seed_base,
                            episodes=args.holdout_episodes, slots=slots, stride=args.stride)
    torch.save(dict(mu=args.mu, batch=args.batch, train=train, holdout=holdout), args.out / "states.pt")
    print("COLLECT_DONE", flush=True)


class PositionCorrection(nn.Module):
    def __init__(self, obs_dim, antennas, cap):
        super().__init__()
        self.cap = cap
        self.net = nn.Sequential(nn.Linear(obs_dim + antennas * 2, 64), nn.SiLU(),
                                 nn.Linear(64, antennas * 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def propose(self, env, normalized_obs, selected):
        displacement = ((selected - env.T) / env.dmax).flatten(1).float()
        unit = self.net(torch.cat((normalized_obs, displacement), dim=1)).reshape_as(selected).double().tanh()
        norm = torch.linalg.vector_norm(unit, dim=-1, keepdim=True)
        return selected + (self.cap * env.dmax) * unit / norm.clamp_min(1.)

    def position(self, env, normalized_obs, selected):
        target = self.propose(env, normalized_obs, selected)
        with torch.no_grad():
            placed, _, _ = movement(env, target)
            realized_frac = torch.linalg.vector_norm(placed - selected, dim=-1).amax(dim=-1) / env.dmax
            allowed = realized_frac <= self.cap + 1e-9
            final = torch.where(allowed[:, None, None], placed, selected)
        # Backpropagate through the proposed step while scoring only the feasible deployed position.
        return final + (target - target.detach()), ~allowed


def rate_at(env, position, beam):
    est = env.est_model(position, normalize_users=True)
    w = project_power(beam(env, est), env.p_max)
    w, _ = env.chi_rescale(w, est, torch.full_like(env.p_max, env.p_th))
    gamma, leakage, _, _ = env._true_slot_sinr_and_leakage(position, w, est)
    eta = 1. - env.varsigma_m * torch.linalg.vector_norm(position - env.T, dim=-1).amax(-1) / env.dmax
    violation = leakage > env.p_th * (1. + 1e-9)
    return torch.where(violation, 0., eta * torch.log2(1. + gamma).sum(-1)), violation


def replay_blocks(env, blocks, shuffle):
    blocks = list(blocks)
    if shuffle is not None:
        shuffle.shuffle(blocks)
    for block in blocks:
        reset(env, block["seed"])
        order = list(range(len(block["slot"])))
        if shuffle is not None:
            shuffle.shuffle(order)
        for idx in order:
            env.t = block["slot"][idx]
            env.T = block["previous"][idx].to(env.device)
            yield block["obs"][idx].to(env.device), block["selected"][idx].to(env.device)


def load_tuned_beam(env, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    beam = deepcopy(env.frozen_beamformer)
    beam.net[-1].load_state_dict(state["last_layer"])
    return beam.eval().requires_grad_(False), state


@torch.no_grad()
def holdout_score(env, policy, blocks, beam, correction):
    totals = torch.zeros(2, dtype=torch.float64, device=env.device)
    samples = 0
    for obs, selected in replay_blocks(env, blocks, shuffle=None):
        position = selected if correction is None else correction.position(
            env, policy.ranker.normalizer.normalize(obs), selected)[0]
        rate, violation = rate_at(env, position, beam)
        totals += torch.stack((rate.sum(), violation.sum()))
        samples += env.B
    if not totals.isfinite().all():
        raise RuntimeError("Nonfinite holdout metrics")
    return (totals / samples).tolist()


def train(args, device):
    set_global_seed(args.seed)
    env, policy = setup(args, device)
    corpus = torch.load(args.states, map_location="cpu", weights_only=True)
    if (corpus["mu"], corpus["batch"]) != (args.mu, args.batch):
        raise ValueError("Dataset AoD or batch differs from training")
    data_hash = digest(args.states)
    correction = None
    beam_hash = None
    if args.stage == "train-beam":
        beam = deepcopy(env.frozen_beamformer)
        beam.net[-1].requires_grad_(True)
        trainable = list(beam.net[-1].parameters())
    else:
        beam, saved = load_tuned_beam(env, args.beam)
        if saved["data_sha256"] != data_hash:
            raise ValueError("Beam and motion must train on the same states")
        beam_hash = digest(args.beam)
        correction = PositionCorrection(env.obs_dim, env.N, CAPS[args.variant]).to(device)
        trainable = list(correction.parameters())
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    shuffle = random.Random(args.seed)
    rows, best = [], None
    for epoch in range(args.epochs + 1):
        train_totals = torch.zeros((), dtype=torch.float64, device=device)
        updates = 0
        if epoch:
            for obs, selected in replay_blocks(env, corpus["train"], shuffle):
                position = selected if correction is None else correction.position(
                    env, policy.ranker.normalizer.normalize(obs), selected)[0]
                rate, _ = rate_at(env, position, beam)
                loss = -rate.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                optimizer.step()
                train_totals += rate.detach().mean()
                updates += 1
        score, violations = holdout_score(env, policy, corpus["holdout"], beam, correction)
        row = dict(epoch=epoch, holdout_rate=score, holdout_viol_rate=violations,
                   train_rate=train_totals.item() / updates if updates else None)
        rows.append(row)
        write_csv(args.out / "train_log.csv", rows)
        key = (violations == 0., score if violations == 0. else -violations, score)
        if best is None or key > best:
            best = key
            checkpoint = dict(epoch=epoch, holdout_rate=score, data_sha256=data_hash, mu=args.mu, seed=args.seed)
            if correction is None:
                checkpoint["last_layer"] = beam.net[-1].state_dict()
            else:
                checkpoint.update(model=correction.state_dict(), beam_sha256=beam_hash, variant=args.variant)
            torch.save(checkpoint, args.out / "best.pt")
        print(f"EPOCH {epoch}/{args.epochs} holdout={score:.6f} viol={violations:.6f}", flush=True)
    print("TRAIN_DONE", flush=True)


@torch.no_grad()
def evaluate(args, device):
    env, phase2 = setup(args, device)
    ranker = load_ranker(args.rankers, device)
    beam, beam_state = load_tuned_beam(env, args.beam)
    beam_hash = digest(args.beam)
    models = {}
    for name in CAPS:
        state = torch.load(getattr(args, name), map_location="cpu", weights_only=True)
        if (state["beam_sha256"], state["data_sha256"], state["variant"]) != (
                beam_hash, beam_state["data_sha256"], name):
            raise ValueError(f"Mismatched shared beam or corpus for {name}")
        model = PositionCorrection(env.obs_dim, env.N, CAPS[name]).to(device).eval()
        model.load_state_dict(state["model"])
        models[name] = (model, state["epoch"])

    def beamformer(est):
        return beam(env, est)

    env.profile_ap = env.timing = args.timing
    slots = env.N_s if args.slots is None else args.slots
    if not 1 <= slots <= env.N_s or args.episodes < 1 or args.episodes % env.B:
        raise ValueError("Evaluation requires valid slots and complete batches")
    rows, histories, summaries = [], {}, []
    for method in METHODS:
        model, epoch = models.get(method, (None, beam_state["epoch"] if method == "beam_only" else None))
        times, current = [], []
        for batch in range(-int(args.timing), args.episodes // env.B):
            seed = args.seed_base + batch
            obs = reset(env, seed)
            totals = env.T.new_zeros((env.B, len(RATE_FIELDS)))
            for _ in range(slots):
                obs_time = env.last_obs_time if args.timing else 0.
                start = time.perf_counter() if args.timing else 0.
                raw, _ = rank_action(env, phase2, obs, ranker, "physics")
                residual = env.T.new_zeros(env.B)
                near_limit = residual
                fallback = residual
                if model is not None:
                    selected, _, _ = movement(env, raw)
                    raw, rejected = model.position(env, phase2.ranker.normalizer.normalize(obs), selected)
                    residual = torch.linalg.vector_norm(raw - selected, dim=-1).amax(-1) / env.dmax
                    near_limit = (residual >= .95 * model.cap).double()
                    fallback = rejected.double()
                policy_time = time.perf_counter() - start if args.timing else 0.
                obs, _, _, _, info = env.step_controls(T_raw=raw,
                                                       beamformer=None if method == "phase2" else beamformer)
                if args.timing and batch >= 0:
                    times.append(1000. * (obs_time + policy_time + env.last_ap_step_time))
                totals += torch.stack((info["R_sum_covert"], info["viol"].double(), info["chi"], info["eta_mov"],
                                       residual, near_limit, fallback), dim=1)
            if batch >= 0:
                for instance, values in enumerate((totals / slots).tolist()):
                    current.append(dict(method=method, mu=args.mu, seed=seed, instance=instance,
                                        **dict(zip(RATE_FIELDS, values))))
        rows.extend(current)
        histories[method, args.mu] = {(r["seed"], r["instance"]): r["mean_covert_sum_rate"] for r in current}
        summary = dict(method=method, mu=args.mu, episodes=len(current), slots=slots, batch=env.B,
                       seed_base=args.seed_base, selected_epoch=epoch, beam_epoch=beam_state["epoch"],
                       cap=CAPS.get(method, 0.), **{key: sum(r[key] for r in current) / len(current)
                                                     for key in RATE_FIELDS})
        if times:
            summary["ms_per_slot"] = sum(times) / len(times)
            summary["p95_ms"] = torch.tensor(times, dtype=torch.float64).quantile(.95).item()
        summaries.append(summary)
        write_csv(args.out / "summary.csv", summaries)
        write_csv(args.out / "episodes.csv", rows)
        print(f"DONE {method} rate={summary['mean_covert_sum_rate']:.6f} viol={summary['viol_rate']:.6f}", flush=True)
    contrasts = (("beam_only", "phase2"), ("residual20", "phase2"), ("residual10", "phase2"),
                 ("residual20", "beam_only"), ("residual10", "beam_only"), ("residual10", "residual20"))
    write_csv(args.out / "paired.csv", [paired_row(histories, method, args.mu, reference, args.mu)
                                         for method, reference in contrasts])
    print("EVAL_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "train-beam", "train-motion", "evaluate"))
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rankers", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--beam", type=Path)
    parser.add_argument("--residual20", type=Path)
    parser.add_argument("--residual10", type=Path)
    parser.add_argument("--variant", choices=CAPS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--holdout-episodes", type=int, default=40)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=200000)
    parser.add_argument("--train-seed-base", type=int, default=310000)
    parser.add_argument("--holdout-seed-base", type=int, default=320000)
    parser.add_argument("--mu", type=float, default=0.)
    args = parser.parse_args()
    required = {"collect": ("rankers",), "train-beam": ("states",),
                "train-motion": ("states", "beam", "variant"),
                "evaluate": ("rankers", "beam", "residual20", "residual10")}
    if any(getattr(args, name) is None for name in required[args.stage]):
        parser.error(f"{args.stage} requires " + ", ".join("--" + name for name in required[args.stage]))
    if args.batch < 1 or args.epochs < 1 or not 0. < args.lr or not 0. <= args.mu <= .35:
        parser.error("Invalid batch, epochs, learning rate or AoD")
    if (args.stage != "evaluate" and args.mu != 0.) or (args.timing and (args.stage != "evaluate" or args.batch != 1)):
        parser.error("Training is at AoD 0 and timing requires CPU batch 1 evaluation")
    device = torch.device("cpu") if args.timing else resolve_device(args.device)
    if args.timing:
        torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.stage == "collect":
        collect(args, device)
    elif args.stage == "evaluate":
        evaluate(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    main()
