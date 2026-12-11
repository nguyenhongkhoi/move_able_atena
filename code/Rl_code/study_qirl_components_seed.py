"""Ablation QiRL (shortlist MPS x critic) cho MỘT seed, trên bộ arrays train ở virtual AoD mu = 0.05.

Khác study_qirl_components.py (bản 5 seed của bài): mọi thành phần lấy từ cùng một pipeline
train_fourier_array (prepare + fit --kind mps_physics) ở mu = 0.05, kể cả N = 6, và critic cổ điển
cũng học ở mu = 0.05 với cùng seed dữ liệu như critic của QiRL (438000 + 1000 * seed).
Bốn biến thể: classical_ranker, classical_ranker_critic, mps_shortlist, qirl (đánh giá lại, không lấy từ archive).
Seed test = 200000 + 1000 * seed, 100 episode, cùng kênh cho cả bốn biến thể.

  python code/Rl_code/study_qirl_components_seed.py --checkpoint-dir <arrays/N6> --mps <fit/mps.pt> \
      --critic <fit/rankers.pt> --seed 5 --out <dir>
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

from common.seed import resolve_device
from study_fourier_physics_features import fit
from study_qirl_components import VARIANTS, evaluate, load_critic, save_report
from train_mlp_physics import load_mask_proposer


def fit_classical(args, proposer, device):
    out = args.out / f"fit_classical_s{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    settings = SimpleNamespace(checkpoint_dir=args.checkpoint_dir, out=out, antennas=6,
                               batch=4 if args.smoke else 20, slots=31 if args.smoke else 150,
                               stride=15, epochs=1 if args.smoke else 15, train_episodes=8 if args.smoke else 80,
                               train_seed_base=438000 + args.seed * 1000, model_seed=args.seed,
                               virtual_mu=args.virtual_mu, power_dBm=30., use_mask_shortlist=False,
                               selector_validation_episodes=0, selector_validation_seed_base=510000)
    print(f"START fit_classical_critic seed={args.seed}", flush=True)
    return fit(settings, device, proposer=proposer, names=("physics",))["physics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("checkpoint-dir", "mps", "critic", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--virtual-mu", type=float, default=.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    proposer = load_mask_proposer(args.mps, device, "mps")
    if proposer.antennas != 6:
        raise ValueError("Ablation chỉ ở N = 6")
    classical = fit_classical(args, proposer, device)
    full = load_critic(args.critic, device)
    summaries, episodes, keys0 = [], [], None
    for name, (shortlist, use_critic) in VARIANTS.items():
        model = (full if shortlist else classical) if use_critic else None
        summary, rows = evaluate(args, args.seed, name, proposer, model, device)
        keys = {(row["seed"], row["instance"]) for row in rows}
        if keys0 is not None and keys != keys0:
            raise ValueError(f"Episode keys differ for {name}")
        keys0 = keys
        summaries.append(summary)
        episodes.extend(rows)
        save_report(args.out, summaries, episodes) if len(summaries) == len(VARIANTS) else None
    print("ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
