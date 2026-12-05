"""Fit Fourier, MLP, or VQC mask encoders and classical physics selectors."""

import argparse
from argparse import Namespace
from pathlib import Path
import sys

import torch

from networks.mlp_mask_ranker import MLPMaskRanker, load_mlp_proposer
from networks.vqc_mask_ranker import VQCMaskRanker
from networks.mps_mask_ranker import MPSMaskRanker


def original_mask_data(args):
    # Keep the archived observations, label generator and optimization settings used for fourier.pt.
    sys.path.insert(0, str(args.mask_repo.resolve() / "code" / "Rl_code"))
    import study_motion_mask_proposers as original

    study = original.MaskStudy(Namespace(source=args.source, ranker=args.ranker, out=args.out,
                                        smoke=args.smoke, task="mask_proposal", terminal=None))
    inputs, labels = study.dataset(train=True)
    if not args.smoke and len(inputs) != 1920:
        raise ValueError(f"Expected the original 1920 training examples, got {len(inputs)}")
    return original, study, inputs, labels


def fit_mask(args):
    original, study, inputs, labels = original_mask_data(args)
    reference = original.MaskProposer("fourier", inputs.shape[1])
    torch.manual_seed(0)
    model = MLPMaskRanker(inputs.shape[1]).to(study.device)
    reference_params = sum(parameter.numel() for parameter in reference.parameters())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if abs(parameters / reference_params - 1.) >= .02:
        raise ValueError("Mask proposer parameter counts differ by at least 2%")
    old_fit = original.MaskStudy.fit
    # Run the original fitting routine with only the encoder under comparison.
    original.KINDS = ("mlp",)
    original.MaskProposer = lambda kind, input_dim: MLPMaskRanker(input_dim)
    old_fit(study, inputs, labels)
    print(f"PARAMETERS mask_mlp={parameters} mask_fourier={reference_params} seed=0", flush=True)


def prepare_masks(args):
    _, _, inputs, labels = original_mask_data(args)
    torch.save({"inputs": inputs.cpu(), "labels": labels.cpu()}, args.out / "dataset.pt")
    print(f"MASK_DATA_DONE examples={len(inputs)}", flush=True)


def fit_seeded_mask(args):
    from common.logger import write_csv
    from networks.fourier_cache_motion import FourierMaskRanker
    from torch.nn import functional as F

    args.out.mkdir(parents=True, exist_ok=False)
    data = torch.load(args.dataset, map_location="cpu", weights_only=True)
    inputs, labels = data["inputs"], data["labels"]
    if args.kind == "vqc" and (inputs.ndim != 2 or not len(inputs) or labels.shape != (len(inputs), 64)):
        raise ValueError("VQC mask training requires a six-antenna dataset with 64 scores per observation")
    antennas = labels.shape[1].bit_length() - 1
    if args.kind == "mps" and (inputs.ndim != 2 or not len(inputs) or labels.shape != (len(inputs), 2 ** antennas)):
        raise ValueError("MPS mask training requires 2^N scores per observation")
    device = torch.device(args.device)
    inputs, labels = inputs.to(device), labels.to(device)
    targets = F.softmax(labels / .25, dim=1)
    torch.manual_seed(args.model_seed)
    factories = {"fourier": FourierMaskRanker, "mlp": MLPMaskRanker, "vqc": VQCMaskRanker,
                 "mps": lambda dim: MPSMaskRanker(dim, antennas, bond=args.bond)}
    model = factories[args.kind](inputs.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    generator = torch.Generator(device=device).manual_seed(args.model_seed)
    logs = []
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(inputs), device=device, generator=generator).split(128):
            loss = -(targets[idx] * F.log_softmax(model(inputs[idx]), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        logs.append(dict(epoch=epoch + 1, kind=args.kind, train_seed=args.model_seed, loss=loss.item(),
                         examples=len(inputs), parameters=sum(p.numel() for p in model.parameters())))
    write_csv(args.out / "train.csv", logs)
    torch.save(dict(model=model.state_dict(), input_dim=inputs.shape[1], kind=args.kind,
                    train_seed=args.model_seed, bond=args.bond if args.kind == "mps" else None,
                    antennas=antennas if args.kind == "mps" else None),
               args.out / f"{args.kind}.pt")
    print(f"MASK_FIT_DONE {args.kind} seed={args.model_seed}", flush=True)


def load_mask_proposer(path, device, kind):
    if kind == "mlp":
        return load_mlp_proposer(path, device)
    from networks.fourier_cache_motion import FourierMaskRanker

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "vqc":
        if saved.get("kind") != "vqc":
            raise ValueError("Expected a VQC mask checkpoint from fit-mask --kind vqc")
        model = VQCMaskRanker(saved["input_dim"])
    elif kind == "mps":
        if saved.get("kind") != "mps":
            raise ValueError("Expected an MPS mask checkpoint from fit-mask --kind mps")
        model = MPSMaskRanker(saved["input_dim"], saved.get("antennas") or 6, bond=saved["bond"])
    else:
        model = FourierMaskRanker(saved["input_dim"], saved.get("antennas", 6))
    model.load_state_dict(saved["model"])
    return model.to(device).eval().requires_grad_(False)


def fit_selector(args):
    from common.seed import resolve_device
    from study_fourier_physics_features import fit

    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    proposer = load_mask_proposer(args.proposer, device, args.kind)
    model = fit(args, device, proposer=proposer, names=("physics",))["physics"]
    print(f"PARAMETERS physics_ranker={sum(p.numel() for p in model.parameters())} seed={args.model_seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    mask = stages.add_parser("mask")
    for name in ("mask-repo", "source", "ranker", "out"):
        mask.add_argument(f"--{name}", required=True, type=Path)
    mask.add_argument("--smoke", action="store_true")
    mask.set_defaults(func=fit_mask)
    dataset = stages.add_parser("prepare-masks")
    for name in ("mask-repo", "source", "ranker", "out"):
        dataset.add_argument(f"--{name}", required=True, type=Path)
    dataset.add_argument("--smoke", action="store_true")
    dataset.set_defaults(func=prepare_masks)
    fit = stages.add_parser("fit-mask")
    fit.add_argument("--dataset", required=True, type=Path)
    fit.add_argument("--out", required=True, type=Path)
    fit.add_argument("--kind", choices=("fourier", "mlp", "vqc", "mps"), required=True)
    fit.add_argument("--bond", type=int, default=4, help="Bond dimension D của bộ đề xuất MPS")
    fit.add_argument("--model-seed", type=int, required=True)
    fit.add_argument("--device", default="cuda:0")
    fit.add_argument("--epochs", type=int, default=20)
    fit.set_defaults(func=fit_seeded_mask)
    selector = stages.add_parser("selector")
    for name in ("checkpoint-dir", "proposer", "out"):
        selector.add_argument(f"--{name}", required=True, type=Path)
    selector.add_argument("--device", default="cuda:0")
    selector.add_argument("--kind", choices=("fourier", "mlp", "mps"), default="mlp")
    selector.add_argument("--model-seed", type=int, default=0)
    selector.add_argument("--batch", type=int, default=20)
    selector.add_argument("--train-episodes", type=int, default=80)
    selector.add_argument("--slots", type=int, default=150)
    selector.add_argument("--epochs", type=int, default=15)
    selector.add_argument("--stride", type=int, default=15)
    selector.add_argument("--train-seed-base", type=int, default=238000)
    selector.set_defaults(func=fit_selector)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
