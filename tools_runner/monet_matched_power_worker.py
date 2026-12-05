"""Train and test one seed of the MONET Fourier policy at each assigned condition."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "code/Rl_code/train_fourier_array.py"
EVAL = ROOT / "code/Rl_code/evaluate_virtual_aod.py"
POWERS = (-5, 0, 5, 10, 15, 20, 25, 30)
AOD_VALUES = ("0.00", "0.05")


def condition(value):
    power_text, separator, mu_text = value.partition(":")
    try:
        power = int(power_text.removeprefix("p"))
        mu = f"{float(mu_text):.2f}"
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected pPOWER:MU") from exc
    if not separator or power not in POWERS or mu not in AOD_VALUES or float(mu) != float(mu_text):
        raise argparse.ArgumentTypeError("Unsupported power or virtual AoD")
    return power, mu


def point_id(power, mu):
    return f"p{power:+03d}_mu{mu.replace('.', '')}"


def stamp(log, message):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with log.open("a", encoding="ascii") as stream:
        print(now, message, file=stream, flush=True)


def run_stage(status, logs, name, script, *options):
    stamp(status, f"START {name}")
    with (logs / f"{name}.log").open("xb") as output:
        command = [sys.executable, "-B", str(script), *map(str, options)]
        with subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT) as proc:
            stamp(status, f"PID {name} {proc.pid}")
            code = proc.wait()
    stamp(status, f"DONE {name} EXIT={code}")
    if code != 0:
        raise RuntimeError(f"{name} failed with exit {code}")


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def run_point(args, power, mu, *, smoke=False):
    label = "smoke" if smoke else point_id(power, mu)
    dest = args.out / label
    dest.mkdir(exist_ok=False)
    logs = dest / "logs"
    logs.mkdir()
    status = args.out / "status.log"
    common = ("--antennas", 6, "--power-dBm", power, "--device", "cuda:0")
    batch, slots = (2, 4) if smoke else (20, 150)
    training = (*common, "--virtual-mu", mu, "--batch", batch, "--slots", slots)
    prepare, selector, test = (dest / part for part in ("prepare", "selector", "test"))
    run_stage(status, logs, f"{label}_prepare", TRAIN, "prepare", *training,
              "--out", prepare, "--init-beam", args.init_beam,
              "--beam-rollouts", 1 if smoke else 6, "--label-rollouts", 1 if smoke else 6,
              "--stride", 2 if smoke else 10)
    run_stage(status, logs, f"{label}_fit", TRAIN, "fit", *training, "--kind", "physics",
              "--seed", 0, "--out", selector, "--checkpoint-dir", prepare,
              "--selector-episodes", 2 if smoke else 80,
              "--selector-validation-episodes", 2 if smoke else 40,
              "--selector-validation-seed-base", 510000)
    episodes = 2 if smoke else 100
    run_stage(status, logs, f"{label}_test", EVAL, "evaluate", *common,
              "--methods", "physics", "pga_wmmse", "--out", test, "--checkpoint-dir", prepare,
              "--rankers", selector / "rankers.pt", "--fourier-proposer", selector / "fourier.pt",
              "--selector-train-seed-base", 438000, "--seed-base", 600000, "--train-seed", 0,
              "--mu", mu, "--jam-dBm", 20, "--batch", batch, "--slots", slots, "--episodes", episodes)
    selected = [r for r in read_rows(selector / "checkpoint_validation.csv") if r["selected"] == "True"]
    summary = read_rows(test / "summary.csv")
    paired = read_rows(test / "paired.csv")
    expected = (0, 6, 3, power, 20, float(mu), 600000, episodes, slots)
    fields = ("train_seed", "N", "K", "p_max_dBm", "P_J_dBm", "mu", "seed_base", "episodes", "slots")
    if len(selected) != 1 or len(summary) != 2 or {r["method"] for r in summary} != {"physics", "pga_wmmse"}:
        raise ValueError(f"{label}: incomplete checkpoint selection or test summary")
    if any(tuple(float(row[k]) for k in fields) != expected for row in summary):
        raise ValueError(f"{label}: test condition differs from the plan")
    if len(paired) != 1 or (paired[0]["method"], paired[0]["reference"], int(paired[0]["episodes"])) != (
        "pga_wmmse", "physics", episodes
    ):
        raise ValueError(f"{label}: incomplete episode pairing")
    stamp(status, f"POINT_DONE {label} epoch={selected[0]['epoch']} episodes={episodes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-beam", type=Path, required=True)
    parser.add_argument("--points", nargs="+", type=condition, required=True)
    args = parser.parse_args()
    if len(args.points) != len(set(args.points)):
        parser.error("Duplicate conditions")
    args.out = args.out.resolve()
    args.init_beam = args.init_beam.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    status = args.out / "status.log"
    try:
        run_point(args, -5, "0.00", smoke=True)
    except (OSError, RuntimeError, ValueError) as exc:
        stamp(status, f"ERROR smoke {ascii(str(exc))}")
        stamp(status, "EXIT=1")
        raise
    failures = 0
    for power, mu in args.points:
        try:
            run_point(args, power, mu)
        except (OSError, RuntimeError, ValueError) as exc:
            failures += 1
            stamp(status, f"POINT_FAILED {point_id(power, mu)} {ascii(str(exc))}")
    stamp(status, f"EXIT={int(bool(failures))}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
