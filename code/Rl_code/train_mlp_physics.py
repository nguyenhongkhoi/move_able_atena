"""Fit a matched classical mask encoder and its physics selector in separate processes."""

import argparse
from argparse import Namespace
from pathlib import Path
import sys

import torch

from networks.mlp_mask_ranker import MLPMaskRanker, load_mlp_proposer


def fit_mask(args):
    # Keep the archived observations, label generator and optimization settings used for fourier.pt.
    sys.path.insert(0, str(args.mask_repo.resolve() / "code" / "Rl_code"))
    import study_motion_mask_proposers as original

    study = original.MaskStudy(Namespace(source=args.source, ranker=args.ranker, out=args.out,
                                        smoke=args.smoke, task="mask_proposal", terminal=None))
    inputs, labels = study.dataset(train=True)
    if not args.smoke and len(inputs) != 1920:
        raise ValueError(f"Expected the original 1920 training examples, got {len(inputs)}")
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


def fit_selector(args):
    from common.seed import resolve_device
    from study_fourier_physics_features import fit

    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    proposer = load_mlp_proposer(args.proposer, device)
    model = fit(args, device, proposer=proposer, names=("physics",))["physics"]
    print(f"PARAMETERS physics_ranker={sum(p.numel() for p in model.parameters())} seed=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    mask = stages.add_parser("mask")
    for name in ("mask-repo", "source", "ranker", "out"):
        mask.add_argument(f"--{name}", required=True, type=Path)
    mask.add_argument("--smoke", action="store_true")
    mask.set_defaults(func=fit_mask)
    selector = stages.add_parser("selector")
    for name in ("checkpoint-dir", "proposer", "out"):
        selector.add_argument(f"--{name}", required=True, type=Path)
    selector.add_argument("--device", default="cuda:0")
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
