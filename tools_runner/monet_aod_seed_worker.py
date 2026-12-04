"""Run one host's MONET AoD seed lanes and serialize CPU timing after evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Lock


RL = Path("code/Rl_code")
BASE = Path("code/base_line_code")
TRAINER = RL / "train_mlp_physics.py"
EVALUATOR = RL / "evaluate_virtual_aod.py"
WORKSPACE = Path("D:/workspaceq")
ARCHIVE_ASSETS = WORKSPACE / "monet_fourier_block_decisions_20261204161203/reference_artifacts/monet/fourier_cache_exact_2026-12-04"
ORIGINAL_MASK_REPO = WORKSPACE / "monet_mask_proposers_20261204083436"
ORIGINAL_MASK_SOURCE = WORKSPACE / "monet_motion_ranked_joint_20261204003451/results_monet_motion_ranked_joint"
MASK_DATA = Path("labels/dataset.pt")
PHYSICS = ("physics", "mlp_physics")
HUNG = {"hung_ppo": BASE / "hung_ppo/run.py", "hung_td3": BASE / "hung_td3/train.py"}
METHODS = {*PHYSICS, *HUNG, "pga_wmmse", "fpa_wmmse", "mao_ma_pda"}
GRID = ("0", "0.05", "0.10", "0.15", "0.20")
LOG = Lock()
LABELS_READY = Event()


def status(message):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with LOG, Path("logs/status.log").open("a", encoding="ascii") as stream:
        print(stamp, message, file=stream, flush=True)


def execute(label, script, args):
    command = [sys.executable, "-B", str(script), *(str(arg) for arg in args)]
    status(f"START {label}")
    with Path(f"logs/{label}.log").open("wb") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        status(f"PID {label} {child.pid}")
        code = child.wait()
    status(f"DONE {label} EXIT={code}")
    if code:
        raise RuntimeError(f"{label} exit {code}")


def prepare_masks():
    try:
        execute("mask_data", TRAINER, ["prepare-masks", "--mask-repo", ORIGINAL_MASK_REPO, "--source",
                ORIGINAL_MASK_SOURCE, "--ranker", ARCHIVE_ASSETS / "w256.pt", "--out", MASK_DATA.parent])
    finally:
        LABELS_READY.set()


def train_physics(method, seed, path, label):
    if not LABELS_READY.is_set():
        status(f"DEPENDENCY {label} mask_data")
        LABELS_READY.wait()
    if not MASK_DATA.is_file():
        raise FileNotFoundError("Mask training data unavailable")
    kind = "fourier" if method == "physics" else "mlp"
    mask = path / f"mask/{kind}.pt"
    selector = path / "selector"
    execute(label + "_mask", TRAINER, ["fit-mask", "--dataset", MASK_DATA, "--out", mask.parent,
            "--kind", kind, "--model-seed", seed, "--device", "cuda:0", "--epochs", 20])
    execute(label + "_selector", TRAINER, ["selector", "--checkpoint-dir", ARCHIVE_ASSETS, "--kind",
            kind, "--model-seed", seed, "--proposer", mask, "--out", selector, "--device", "cuda:0",
            "--batch", 20, "--train-episodes", 80, "--slots", 150, "--stride", 15, "--epochs", 15,
            "--train-seed-base", 238000 + seed * 1000])
    return physics_options(method, path)


def physics_options(method, path):
    kind = "fourier" if method == "physics" else "mlp"
    rankers_flag = "--rankers" if method == "physics" else "--mlp-rankers"
    return ["--checkpoint-dir", ARCHIVE_ASSETS, f"--{kind}-proposer", path / f"mask/{kind}.pt",
            rankers_flag, path / "selector/rankers.pt"]


def train_hung(method, seed, path, label):
    training = path / "training"
    execute(label + "_train", HUNG[method], ["--experiment", "monet_fd", "--seed", seed,
            "--device", "cuda:0", "--set", f"algo={method}_orig", "--set", "system.N=6",
            "--set", f"runtime.results_root={training.as_posix()}",
            "--set", "eval.final_sweeps=[p_max]", "--set", "eval.n_eval_ep_final=2",
            "--set", "power.p_max_eval_dBm=[30]"])
    config, = training.glob(f"{method}_orig_ma/*/config.yaml")
    run = config.parent
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    checkpoint = meta["model_used"]
    if checkpoint == "last":
        checkpoint = "last.pt"
    if not (run / checkpoint).is_file():
        raise FileNotFoundError("Selected checkpoint is missing")
    destination = path / "training_metadata"
    destination.mkdir()
    for name in ("meta.json", "config.yaml", "train_log.csv", "eval_log.csv"):
        original = run / name
        if original.is_file():
            shutil.copy2(original, destination / name)
    (destination / "checkpoint.json").write_text(
        json.dumps(dict(run=run.as_posix(), checkpoint=checkpoint), indent=2) + "\n", encoding="utf-8")
    status(f"CHECKPOINT {label} {run.name}/{checkpoint}")
    return ["--ppo-run", run, "--ppo-checkpoint", checkpoint]


def options(method, path):
    if method in PHYSICS:
        return physics_options(method, path)
    if method in HUNG:
        saved = json.loads((path / "training_metadata/checkpoint.json").read_text(encoding="utf-8"))
        return ["--ppo-run", saved["run"], "--ppo-checkpoint", saved["checkpoint"]]
    return []


def solve(method, seed, timing=False):
    path = Path("runs") / f"seed_{seed}" / method
    label = f"{method}_s{seed}"
    base = ["evaluate", "--methods", method, "--train-seed", seed, "--seed-base", 200000 + seed * 1000]
    if timing:
        count = 3 if method == "mao_ma_pda" else 10
        execute(label + "_timing", EVALUATOR, [*base, *options(method, path), "--out", path / "timing",
                "--device", "cpu", "--nominal", "--timing", "--batch", 1, "--episodes", count])
        return
    if method in PHYSICS:
        extra = train_physics(method, seed, path, label)
    elif method in HUNG:
        extra = train_hung(method, seed, path, label)
    else:
        extra = []
    device = "cpu" if method == "mao_ma_pda" else "cuda:0"
    execute(label + "_eval", EVALUATOR, [*base, *extra, "--out", path / "eval", "--device", device,
            "--batch", 20, "--episodes", 100, "--mu", *GRID])


def run_lane(lane):
    completed, failures = [], 0
    for method, seed in lane:
        try:
            if method == "mask_data":
                prepare_masks()
            else:
                solve(method, seed)
                completed.append((method, seed))
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            status(f"METHOD_FAILED {method}_s{seed} {type(exc).__name__}")
            failures += 1
    return completed, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    args = parser.parse_args()
    plan = json.loads(Path("tools_runner/monet_aod_seed_plan.json").read_text())
    all_jobs = [tuple(job) for lanes in plan.values() for lane in lanes for job in lane]
    expected = {(method, seed) for method in METHODS for seed in range(1, 5)} | {("mask_data", 0)}
    if len(all_jobs) != len(expected) or set(all_jobs) != expected:
        raise ValueError("Plan must contain each method/seed exactly once")
    lanes = plan[args.host]
    Path("logs").mkdir(exist_ok=True)
    Path("run_tmp").mkdir(exist_ok=True)
    for name in ("TEMP", "TMP"):
        os.environ[name] = str(Path("run_tmp").resolve())
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    status(f"LAUNCH_PID={os.getpid()} HOST={args.host} LANES={len(lanes)}")
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        outcomes = list(pool.map(run_lane, lanes))
    failures = sum(result[1] for result in outcomes)
    for completed, _ in outcomes:
        for method, seed in completed:
            try:
                solve(method, seed, timing=True)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                status(f"TIMING_FAILED {method}_s{seed} {type(exc).__name__}")
                failures += 1
    status(f"ALL_DONE EXIT={failures}")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
