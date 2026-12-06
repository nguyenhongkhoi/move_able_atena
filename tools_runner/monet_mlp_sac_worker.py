"""Run the paired MONET ablation, SAC baseline, and single-thread timing."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time


EVAL = "code/Rl_code/evaluate_virtual_aod.py"
ABLATION = "mlp_matched_mps_wmmse"
PROPOSED = "mps_own_wmmse"


def run(label, script, *arguments):
    started = time.perf_counter()
    print(f"START {label}", flush=True)
    subprocess.run([sys.executable, "-B", script, *map(str, arguments)], check=True)
    print(f"DONE {label} seconds={time.perf_counter() - started:.1f}", flush=True)


def evaluate(output, n, seed, methods, *arguments, timing=False, smoke=False):
    run(output.name, EVAL, "evaluate", "--methods", *methods, "--out", output,
        "--antennas", n, "--train-seed", seed, "--seed-base", 200000 + seed * 1000,
        "--power-dBm", 30, "--jam-dBm", 20, "--mu", .05,
        "--device", "cpu" if timing else "cuda:0",
        "--batch", 1 if timing else 2 if smoke else 20,
        "--episodes", 10 if timing else 2 if smoke else 100,
        *(("--timing",) if timing else ()),
        *(("--slots", 8) if smoke else ()), *arguments)


def ablation(root, n, seed, *, smoke=False):
    assets = root / "assets" / f"N{n}"
    output = root / f"{'smoke_' if smoke else ''}ablation_N{n}_s{seed}"
    fit = output / "fit"
    selector_base = (238000 if n == 6 else 438000) + seed * 1000
    run(f"{output.name}/fit", "code/Rl_code/train_fourier_array.py", "fit",
        "--antennas", n, "--kind", "mlp_matched_mps", "--seed", seed, "--bond", 4,
        "--checkpoint-dir", assets, "--selector-train-seed-base", selector_base,
        *(("--native-selector-aod",) if n == 6 else ()),
        *(("--batch", 2, "--slots", 8, "--selector-episodes", 2) if smoke else ()),
        "--out", fit)
    evaluate(output / "eval", n, seed, (ABLATION,), "--checkpoint-dir", assets,
             "--mlp-proposer", fit / "mlp_matched_mps.pt", "--mlp-rankers", fit / "rankers.pt",
             "--selector-train-seed-base", selector_base, smoke=smoke)


def sac(root, seed, *, smoke=False):
    output = root / f"{'smoke_' if smoke else ''}sac_N6_s{seed}"
    run(f"{output.name}/train", "code/Rl_code/train_monet_sac.py", "--out", output / "fit",
        "--train-seed", seed,
        *(("--batch", 32, "--rounds", 1, "--slots", 10, "--warmup", 64, "--updates-per-slot", 1) if smoke else ()))
    evaluate(output / "eval", 6, seed, ("sac_mlp",), "--sac-checkpoint", output / "fit" / "best_model.pt",
             "--mu", .05, *(() if smoke else (0,)), smoke=smoke)


def timing(root):
    rows = []
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for n in range(4, 9):
        assets = root / "assets" / f"N{n}"
        output = root / f"timing_N{n}"
        fit = root / f"ablation_N{n}_s0" / "fit"
        evaluate(output, n, 0, ("pga_wmmse", PROPOSED, ABLATION), "--checkpoint-dir", assets,
                 "--fourier-proposer", assets / "fourier.pt", "--mps-proposer", assets / "mps.pt",
                 "--mps-rankers", assets / "mps_rankers.pt", "--mlp-proposer", fit / "mlp_matched_mps.pt",
                 "--mlp-rankers", fit / "rankers.pt", timing=True)
        with (output / "summary.csv").open(newline="", encoding="utf-8-sig") as file:
            values = {row["method"]: float(row["ms_per_slot"]) for row in csv.DictReader(file)}
        pga, qirl, mlp = (values[key] for key in ("pga_wmmse", PROPOSED, ABLATION))
        rows.append(dict(N=n, pga_ms_slot=pga, qirl_ms_slot=qirl, mlp_ms_slot=mlp,
                         qirl_reduction_pct=100 * (1 - qirl / pga), qirl_speedup=pga / qirl))
        with (root / "timing_table.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ablation", nargs="*", default=[])
    parser.add_argument("--sac", nargs="*", type=int, default=[])
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--sac-timing", type=Path)
    args = parser.parse_args()
    points = [tuple(map(int, value.split(":"))) for value in args.ablation]
    if points:
        n, seed = next(((n, seed) for n, seed in points if n == 6), points[0])
        ablation(args.root, n, seed, smoke=True)
    if args.sac:
        sac(args.root, args.sac[0], smoke=True)
    for index in range(max(len(points), len(args.sac))):
        if index < len(args.sac):
            sac(args.root, args.sac[index])
        if index < len(points):
            ablation(args.root, *points[index])
    if args.timing:
        timing(args.root)
    if args.sac_timing:
        os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        evaluate(args.root / "timing_sac_N6", 6, 0, ("sac_mlp",),
                 "--sac-checkpoint", args.sac_timing, timing=True)


if __name__ == "__main__":
    main()
