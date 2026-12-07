"""Fit Fourier/MLP assets at a specified antenna count, power, and virtual AoD."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from common.config_manager import load_config, save_yaml
from common.logger import write_csv
from common.seed import resolve_device, set_global_seed
from envs import CovertMAEnv
from envs.beamforming import sinr
from evaluate_fourier_cache import CONFIG
from networks.fourier_cache_motion import CandidateRanker, FourierCachePolicy, FourierMaskRanker, movement, pick
from networks.mlp_mask_ranker import MLPMaskRanker
from networks.mps_mask_ranker import MPSMaskRanker
from networks.mps_matched_mlp import MATCHED_MLP_CLASSES
from networks.neural_beamforming import NeuralBeamformer, load_frozen_beamformer
from study_fourier_physics_features import fit as fit_selector


MU = .05


class Geometry(FourierCachePolicy):
    """Use the same candidate geometry before model checkpoints exist."""

    def __init__(self):
        pass


def build_env(args, device):
    cfg = load_config(CONFIG)
    cfg["system"]["N"] = args.antennas
    cfg["monet"]["virtual_aod_mu"] = args.virtual_mu
    cfg["power"]["p_max_train_dBm"] = [args.power_dBm, args.power_dBm]
    cfg["beam_pilot"] = {"hidden": 192, "mmse_anchor": True}
    # The in-memory beam is assigned after construction, before any training slot.
    cfg["env"]["interface_overrides"]["bf_mode"] = "mmse"
    return CovertMAEnv(cfg, n_envs=args.batch, device=device, seed=0, sampling_device="cpu"), cfg


def gain(env, placed, eta):
    est = env.est_model(placed, normalize_users=True)
    beam = env.frozen_beamformer(env, est)
    beam, _ = env.chi_rescale(beam, est, torch.full_like(env.p_max, env.p_th))
    gamma, leakage, _, _ = env._true_slot_sinr_and_leakage(placed, beam, est)
    return torch.where(leakage <= env.p_th * (1. + 1e-9), eta * torch.log2(1. + gamma).sum(-1), 0.)


def beam_fit(args, env, geometry, beam):
    optimizer = torch.optim.AdamW(beam.parameters(), lr=2e-4)
    records = []
    for episode in range(args.beam_rollouts):
        env.reset(seed=410000 + episode, p_max_dBm=args.power_dBm, mu_a=0., keep_positions=False)
        total = 0.
        for slot in range(args.slots):
            with torch.no_grad():
                gradient = geometry.gradient(env)
                targets = geometry.base_targets(env, gradient)
                # Visit distinct feasible positions using the same directional menu.
                raw = targets[(slot + episode) % len(targets)]
                placed, eta, _ = movement(env, raw)
            if slot % args.stride == 0:
                objective = gain(env, placed, eta).mean()
                optimizer.zero_grad(set_to_none=True)
                (-objective).backward()
                nn.utils.clip_grad_norm_(beam.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                obs, _, _, _, info = env.step_controls(T_raw=raw, bf_mode="learned")
                total += info["R_sum_covert"].mean().item()
        records.append(dict(rollout=episode + 1, rate=total / args.slots))
        print(f"BEAM rollout={episode + 1} rate={total / args.slots:.6f}", flush=True)
    return records


@torch.no_grad()
def candidate_scores(env, bank):
    scores = []
    for target in bank.unbind(dim=1):
        placed, eta, _ = movement(env, target)
        scores.append(gain(env, placed, eta))
    return torch.stack(scores, dim=1)


@torch.no_grad()
def corpus(args, env, geometry):
    rows = []
    for episode in range(args.label_rollouts):
        obs = env.reset(seed=420000 + episode, p_max_dBm=args.power_dBm, mu_a=0., keep_positions=False)
        for slot in range(args.slots):
            gradient = geometry.gradient(env)
            base_targets = geometry.base_targets(env, gradient)
            base = torch.stack(base_targets, dim=1)
            if slot % args.stride == 0:
                masks, direction = geometry.mask_targets(env, gradient)
                base_gains = candidate_scores(env, base)
                mask_gains = candidate_scores(env, masks)
                rows.append((obs, (base - env.T[:, None]) / env.dmax, base_gains, direction.flatten(1), mask_gains))
                raw = pick(base_targets, base_gains.argmax(dim=1))
            else:
                raw = base_targets[2]
            obs, _, _, _, _ = env.step_controls(T_raw=raw, bf_mode="learned")
        print(f"CORPUS rollout={episode + 1}/{args.label_rollouts}", flush=True)
    return tuple(torch.cat(col) for col in zip(*rows))


def prepare(args, device):
    set_global_seed(0)
    env, cfg = build_env(args, device)
    if args.slots > env.N_s:
        raise ValueError("Training slots exceed episode length")
    geometry = Geometry()
    if args.init_beam is None:
        beam = NeuralBeamformer(env.N, env.K, width=192, mmse_anchor=True).to(device)
        beam.projection_ridge = 1e-3
    else:
        beam = load_frozen_beamformer(str(args.init_beam.resolve()), env.N, env.K, device)
        beam.requires_grad_(True).train()
    env.frozen_beamformer = beam
    records = beam_fit(args, env, geometry, beam)
    beam.eval().requires_grad_(False)
    save_yaml({"system": cfg["system"], "beam_pilot": cfg["beam_pilot"],
               "training": {"power_dBm": args.power_dBm, "virtual_mu": args.virtual_mu,
                            "jam_dBm": cfg["monet"]["P_J_dBm"], "seed": 0,
                            "beam_warm_start": args.init_beam is not None,
                            "beam_seed_base": 410000, "label_seed_base": 420000,
                            "batch": args.batch, "slots": args.slots,
                            "beam_rollouts": args.beam_rollouts, "label_rollouts": args.label_rollouts,
                            "stride": args.stride}}, args.out / "config.yaml")
    torch.save(dict(beamformer=beam.state_dict(), projection_ridge=beam.projection_ridge,
                    residual_scale=beam.residual_scale), args.out / "finetuned_leakage_projected.pt")
    write_csv(args.out / "beam.csv", records)

    obs, moves, scores, directions, mask_scores = corpus(args, env, geometry)
    ranker = CandidateRanker(env.obs_dim, env.N, 256, device).to(device)
    ranker.normalizer.update(obs)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=8e-4)
    relative = (scores - scores[:, :1]).float()
    for _ in range(15):
        for idx in torch.randperm(len(obs), device=device).split(64):
            loss = F.smooth_l1_loss(ranker(obs[idx], moves[idx]), relative[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    torch.save(dict(width=256, ranker=ranker.state_dict(), obs_rms=ranker.normalizer.state_dict()), args.out / "w256.pt")
    inputs = torch.cat((ranker.normalizer.normalize(obs), directions.float()), dim=1)
    torch.save(dict(inputs=inputs.cpu(), labels=mask_scores.cpu()), args.out / "labels.pt")
    print(f"PREPARED N={env.N} STATES={len(obs)}", flush=True)


def fit(args, device):
    set_global_seed(args.seed)
    prepared = load_config(args.checkpoint_dir / "config.yaml")
    condition = prepared.get("training")
    if condition is not None and (condition["power_dBm"], condition["virtual_mu"]) != (args.power_dBm, args.virtual_mu):
        raise ValueError("The source checkpoints were prepared for a different AP power or virtual AoD")
    saved = torch.load(args.labels or args.checkpoint_dir / "labels.pt", map_location=device, weights_only=True)
    inputs, labels = saved["inputs"], saved["labels"]
    if args.kind in ("mps_physics", *MATCHED_MLP_CLASSES):
        fit_mps(args, device, inputs, labels)
        return
    kind = "fourier" if args.kind == "physics" else "mlp"
    factory = FourierMaskRanker if kind == "fourier" else MLPMaskRanker
    model = factory(inputs.shape[1], args.antennas).to(device)
    target = (labels.float() / .25).softmax(dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    for _ in range(20):
        for idx in torch.randperm(len(inputs), device=device).split(64):
            loss = -(target[idx] * F.log_softmax(model(inputs[idx]), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    torch.save(dict(input_dim=inputs.shape[1], antennas=args.antennas, model=model.state_dict()),
               args.out / f"{kind}.pt")
    selector_args = SimpleNamespace(batch=args.batch, slots=args.slots, stride=15, epochs=15,
                                    train_seed_base=438000 + args.seed * 1000, train_episodes=args.selector_episodes,
                                    checkpoint_dir=args.checkpoint_dir, out=args.out, model_seed=args.seed,
                                    antennas=args.antennas, virtual_mu=args.virtual_mu, power_dBm=args.power_dBm,
                                    selector_validation_episodes=args.selector_validation_episodes,
                                    selector_validation_seed_base=args.selector_validation_seed_base)
    fit_selector(selector_args, device, proposer=model.eval(), names=("physics",))


def fit_mps(args, device, inputs, labels):
    """MPS D = --bond: cùng công thức fit như bản N = 6 (train_mlp_physics fit-mask --kind mps),
    critic riêng trên ngữ cảnh <X>, <Z> của MPS theo đúng giao thức critic của Fourier ở N này."""
    if labels.shape[1] != 2 ** args.antennas:
        raise ValueError("Mask labels do not match the antenna count")
    torch.manual_seed(args.seed)
    kind = "mps" if args.kind == "mps_physics" else args.kind
    factory = MATCHED_MLP_CLASSES.get(kind, MPSMaskRanker)
    model = factory(inputs.shape[1], args.antennas, bond=args.bond).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    target = (labels.float() / .25).softmax(dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    logs = []
    for epoch in range(20):
        for idx in torch.randperm(len(inputs), device=device, generator=generator).split(128):
            loss = -(target[idx] * F.log_softmax(model(inputs[idx]), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        logs.append(dict(epoch=epoch + 1, kind=kind, bond=args.bond, antennas=args.antennas,
                         train_seed=args.seed, loss=loss.item(), examples=len(inputs),
                         parameters=parameters,
                         mps_reference_parameters=getattr(model, "reference_parameters", parameters)))
    write_csv(args.out / f"{kind}_train.csv", logs)
    torch.save(dict(model=model.state_dict(), input_dim=inputs.shape[1], kind=kind, train_seed=args.seed,
                    bond=args.bond, antennas=args.antennas), args.out / f"{kind}.pt")
    selector_seed = args.selector_train_seed_base
    if selector_seed is None:
        selector_seed = 438000 + args.seed * 1000
    selector_args = SimpleNamespace(batch=args.batch, slots=args.slots, stride=15, epochs=15,
                                    train_seed_base=selector_seed, train_episodes=args.selector_episodes,
                                    checkpoint_dir=args.checkpoint_dir, out=args.out, model_seed=args.seed,
                                    antennas=args.antennas, virtual_mu=None if args.native_selector_aod else args.virtual_mu,
                                    power_dBm=args.power_dBm,
                                    selector_validation_episodes=args.selector_validation_episodes,
                                    selector_validation_seed_base=args.selector_validation_seed_base)
    fit_selector(selector_args, device, proposer=model.eval(), names=("physics",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fit"))
    parser.add_argument("--antennas", required=True, type=int, choices=range(3, 9))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--kind", choices=("physics", "mlp_physics", "mps_physics", *MATCHED_MLP_CLASSES))
    parser.add_argument("--labels", type=Path, help="Optional archived mask-training data")
    parser.add_argument("--native-selector-aod", action="store_true")
    parser.add_argument("--bond", type=int, default=4, help="Bond dimension D of the MPS proposer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--power-dBm", type=float, default=30.)
    parser.add_argument("--virtual-mu", type=float, default=MU)
    parser.add_argument("--init-beam", type=Path)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--slots", type=int, default=150)
    parser.add_argument("--beam-rollouts", type=int, default=6)
    parser.add_argument("--label-rollouts", type=int, default=6)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--selector-episodes", type=int, default=80)
    parser.add_argument("--selector-train-seed-base", type=int)
    parser.add_argument("--selector-validation-episodes", type=int, default=0)
    parser.add_argument("--selector-validation-seed-base", type=int, default=510000)
    args = parser.parse_args()
    if min(args.batch, args.slots, args.beam_rollouts, args.label_rollouts, args.stride) < 1:
        parser.error("Positive training budgets are required")
    if not 0 <= args.virtual_mu <= .35:
        parser.error("virtual-mu must be in [0, .35]")
    if args.mode == "fit" and (
        not args.checkpoint_dir or not args.kind or args.selector_episodes < 1 or args.selector_episodes % args.batch
        or args.selector_validation_episodes < 0 or args.selector_validation_episodes % args.batch
    ):
        parser.error("fit requires a checkpoint directory, kind and full selector batches")
    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    (prepare if args.mode == "prepare" else fit)(args, device)


if __name__ == "__main__":
    main()
