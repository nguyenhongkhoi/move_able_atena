"""Run assigned manuscript jobs, publishing each verified point as soon as it finishes."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

from monet_paper_plan import ARRAY_OWNER, HOSTS, HUNG, LEARNED, allocation


RL = Path("code/Rl_code")
TRAIN = RL / "train_fourier_array.py"
EVAL = RL / "evaluate_virtual_aod.py"
FIVE = Path("monet_aod_five_seeds_20261204204519/repo")
OLD_FD = Path("monet_fd_20261202_182256/results_monet_fd")
ASSETS = Path("monet_fourier_block_decisions_20261204161203/reference_artifacts/monet/fourier_cache_exact_2026-12-04")
SEED0_HUNG = {"hung_ppo": "20261203_181106_hung_ppo_orig_ma_monet_fd_N6_seed0",
              "hung_td3": "20261203_173813_hung_td3_orig_ma_monet_fd_N6_seed0"}
GUARD = Lock()


def point_key(row):
    return (int(row["N"]), float(row["p_max_dBm"]), float(row["P_J_dBm"]),
            row["method"], int(row["train_seed"]))


class Worker:
    def __init__(self, args):
        self.args = args
        self.root = args.out.resolve()
        self.workspace = self.root.parent
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        scratch = self.root / "tmp"
        scratch.mkdir(exist_ok=True)
        self.environment = dict(os.environ, TEMP=str(scratch), TMP=str(scratch), OMP_NUM_THREADS="1",
                                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                                PYTHONUTF8="1")
        self.points = self.root / "points.jsonl"
        self.previous = tuple(p.resolve() for p in args.resume_from)
        self.completed = self.read_previous()

    def read_previous(self):
        completed = {}
        expected = {point for group in allocation()[self.args.host].values() for point in group}
        for previous in self.previous:
            if previous == self.root:
                raise ValueError("Resume inputs must differ from the new output")
            index = previous / "points.jsonl"
            with index.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = point_key(row)
                    if (key not in expected or row["host"] != self.args.host
                            or float(row["mu"]) != .05 or int(row["episodes"]) != 100):
                        raise ValueError(f"Unexpected resume point {key}")
                    if key in completed:
                        raise ValueError(f"Duplicate completed point {key}")
                    folder = previous / row["data_dir"]
                    if not all((folder / name).is_file()
                               for name in ("summary.csv", "episodes.csv", "sum_rate_by_slot.csv")):
                        raise ValueError(f"Missing saved CSV for {key}")
                    completed[key] = (previous, row)
        return completed

    def find_saved_model(self, dest, files):
        relative = dest.relative_to(self.root)
        for root in self.previous:
            saved = root / relative
            if all((saved / name).is_file() for name in files):
                return saved
        return None

    def status(self, msg):
        with GUARD, (self.logs / "status.log").open("a", encoding="utf-8") as stream:
            print(datetime.now().astimezone().isoformat(timespec="seconds"), msg, file=stream, flush=True)

    def run(self, label, script, *args):
        self.status(f"START {label}")
        with (self.logs / f"{label}.log").open("wb") as stream:
            child = subprocess.Popen([sys.executable, "-B", str(script), *map(str, args)],
                                     stdout=stream, stderr=subprocess.STDOUT, env=self.environment,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            self.status(f"PID {label} {child.pid}")
            code = child.wait()
        self.status(f"DONE {label} EXIT={code}")
        if code:
            raise RuntimeError(f"{label} exited {code}")

    def prepare(self, n):
        dest = self.root / "arrays" / f"N{n}"
        saved = self.find_saved_model(dest, ("config.yaml", "finetuned_leakage_projected.pt", "w256.pt", "labels.pt"))
        if saved is not None:
            self.status(f"REUSE array_N{n} from={saved.parents[1].name}")
            return saved
        smoke = self.root / "smoke" / f"N{n}"
        self.run(f"smoke_assets_N{n}", TRAIN, "prepare", "--antennas", n, "--out", smoke,
                 "--batch", 2, "--slots", 8, "--stride", 3, "--beam-rollouts", 1, "--label-rollouts", 1)
        self.run(f"smoke_selector_N{n}", TRAIN, "fit", "--antennas", n, "--kind", "physics",
                 "--checkpoint-dir", smoke, "--out", smoke / "selector", "--batch", 2, "--slots", 8,
                 "--selector-episodes", 2)
        self.run(f"prepare_N{n}", TRAIN, "prepare", "--antennas", n, "--out", dest)
        return dest

    def hung_checkpoint(self, method, seed, n, dest):
        if n == 6:
            if seed == 0:
                run = self.workspace / OLD_FD / f"{method}_orig_ma" / SEED0_HUNG[method]
                checkpoint = "best_model_unconstrained.pt"
            else:
                root = self.workspace / FIVE
                metadata = root / f"runs/seed_{seed}/{method}/training_metadata/checkpoint.json"
                saved = json.loads(metadata.read_text(encoding="utf-8-sig"))
                run, checkpoint = root / saved["run"], saved["checkpoint"]
        else:
            for root in self.previous:
                old = root / dest.relative_to(self.root)
                for meta in old.glob(f"{method}_orig_ma/*/meta.json"):
                    saved = json.loads(meta.read_text(encoding="utf-8-sig")).get("model_used")
                    if saved == "last":
                        saved = "last.pt"
                    if saved and (meta.parent / saved).is_file():
                        self.status(f"REUSE {method}_N{n}_s{seed} from={root.name}")
                        return ["--ppo-run", meta.parent, "--ppo-checkpoint", saved]
            script = "run.py" if method == "hung_ppo" else "train.py"
            self.run(f"train_{method}_N{n}_s{seed}", Path("code/base_line_code") / method / script,
                     "--experiment", "monet_fd", "--seed", seed, "--device", "cuda:0",
                     "--set", f"algo={method}_orig", "--set", f"system.N={n}",
                     "--set", "system.K=3", "--set", f"runtime.results_root={dest.as_posix()}",
                     "--set", "eval.final_sweeps=[p_max]", "--set", "eval.n_eval_ep_final=2",
                     "--set", "power.p_max_eval_dBm=[30]")
            config, = dest.glob(f"{method}_orig_ma/*/config.yaml")
            run = config.parent
            checkpoint = json.loads((run / "meta.json").read_text(encoding="utf-8-sig"))["model_used"]
            if checkpoint == "last":
                checkpoint = "last.pt"
        if not (run / checkpoint).is_file():
            raise FileNotFoundError(f"{method} N={n} seed={seed} checkpoint missing")
        return ["--ppo-run", run, "--ppo-checkpoint", checkpoint]

    def fourier_checkpoint(self, method, seed, n, dest, preparations):
        kind = "fourier" if method == "physics" else "mlp"
        if n == 6:
            assets = self.workspace / ASSETS
            if seed == 0 and method == "physics":
                return ["--checkpoint-dir", assets, "--rankers", self.workspace /
                        "monet_fourier_physics_features_20261204152948/repo/full/rankers.pt"]
            if seed == 0:
                path = self.workspace / "monet_mlp_physics_ablation_20261204181656/repo/full"
            else:
                path = self.workspace / FIVE / f"runs/seed_{seed}/{method}"
            proposer, ranker = path / f"mask/{kind}.pt", path / "selector/rankers.pt"
        else:
            assets = preparations[n].result()
            saved = self.find_saved_model(dest, (f"{kind}.pt", "rankers.pt"))
            if saved is not None:
                self.status(f"REUSE {method}_N{n}_s{seed} from={saved.parents[3].name}")
                dest = saved
            else:
                self.run(f"train_{method}_N{n}_s{seed}", TRAIN, "fit", "--antennas", n,
                         "--kind", method, "--seed", seed, "--checkpoint-dir", assets, "--out", dest)
            proposer, ranker = dest / f"{kind}.pt", dest / "rankers.pt"
        ranker_arg = "--rankers" if method == "physics" else "--mlp-rankers"
        return ["--checkpoint-dir", assets, f"--{kind}-proposer", proposer, ranker_arg, ranker]

    def eval_point(self, point, model_args, device):
        n, p, jam, method, seed = point
        seed_base = 200000 + seed * 1000
        label = f"{method}_N{n}_s{seed}_P{p}_J{jam}"
        output = self.root / "points" / label
        self.run(label, EVAL, "evaluate", "--methods", method, "--antennas", n, "--train-seed", seed,
                 "--seed-base", seed_base, "--mu", ".05", "--power-dBm", p, "--jam-dBm", jam,
                 "--device", device, "--batch", 20, "--episodes", 100, "--out", output, *model_args)
        with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            row, = csv.DictReader(stream)
        signature = tuple(float(row[key]) for key in ("N", "p_max_dBm", "P_J_dBm", "train_seed", "seed_base", "episodes"))
        if signature != (n, p, jam, seed, seed_base, 100) or row["method"] != method or float(row["mu"]) != .05:
            raise ValueError(f"Invalid result signature for {label}")
        row.update(source_run=self.root.name, host=self.args.host, data_dir=output.relative_to(self.root).as_posix())
        with GUARD, self.points.open("a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)

    def group(self, points, preparations):
        n, _, _, method, seed = points[0]
        dest = self.root / "models" / f"N{n}" / method / f"seed_{seed}"
        if method in LEARNED:
            model_args = self.fourier_checkpoint(method, seed, n, dest, preparations)
        elif method in HUNG:
            model_args = self.hung_checkpoint(method, seed, n, dest)
        else:
            model_args = []
        device = "cpu" if self.is_cpu(points) else "cuda:0"
        failures = 0
        for point in points:
            try:
                self.eval_point(point, model_args, device)
            except (OSError, RuntimeError, ValueError) as exc:
                self.status(f"POINT_FAILED {point} {type(exc).__name__} {exc}")
                failures += 1
        return failures

    def is_cpu(self, points):
        n, _, _, method, _ = points[0]
        return method == "mao_ma_pda" or (n == 6 and method in HUNG and self.args.host in ("s3060", "s4060"))

    def package(self):
        points = list(self.completed.values())
        if self.points.is_file():
            points.extend((self.root, json.loads(line)) for line in self.points.read_text(encoding="utf-8").splitlines())
        if not points:
            return
        for basename in ("episodes.csv", "sum_rate_by_slot.csv"):
            path = self.root / (basename + ".gz")
            temp = path.with_suffix(".tmp")
            with gzip.open(temp, "wt", encoding="utf-8", newline="") as raw:
                writer = None
                for root, point in points:
                    source = root / point["data_dir"] / basename
                    with source.open(encoding="utf-8-sig", newline="") as stream:
                        data = csv.DictReader(stream)
                        headers = ("N", "p_max_dBm", "P_J_dBm", *data.fieldnames)
                        if writer is None:
                            writer = csv.DictWriter(raw, fieldnames=headers)
                            writer.writeheader()
                        for row in data:
                            writer.writerow({**{key: point[key] for key in headers[:3]}, **row})
            temp.replace(path)

    def launch(self):
        groups = [[point for point in group if point not in self.completed]
                  for group in allocation()[self.args.host].values()]
        groups = [group for group in groups if group]
        if self.args.only_array_learned:
            groups = [g for g in groups if g[0][0] != 6 and g[0][3] in LEARNED]
        cpu = [g for g in groups if self.is_cpu(g)]
        gpu = [g for g in groups if not self.is_cpu(g)]
        if gpu and not self.args.gpu_lanes:
            self.status(f"GPU_DISABLED groups={len(gpu)}")
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} POINTS={sum(map(len, groups))}"
                    f" ALREADY_SAVED={len(self.completed)}")
        failures = 0
        with ThreadPoolExecutor(max_workers=self.args.cpu_lanes) as cpu_pool:
            futures = {cpu_pool.submit(self.group, group, {}): group for group in cpu}
            if self.args.gpu_lanes:
                with ThreadPoolExecutor(max_workers=self.args.gpu_lanes) as gpu_pool:
                    prep = {n: gpu_pool.submit(self.prepare, n) for n, owner in ARRAY_OWNER.items()
                            if owner == self.args.host}
                    sweep = iter(group for group in gpu if group[0][0] == 6)
                    array = iter(group for group in gpu if group[0][0] != 6)
                    pending = []
                    while True:
                        both = [group for group in (next(sweep, None), next(array, None)) if group is not None]
                        if not both:
                            break
                        pending.extend(both)
                    for group in pending:
                        futures[gpu_pool.submit(self.group, group, prep)] = group
                    failures += self.finish(futures)
            else:
                failures += sum(map(len, gpu))
                failures += self.finish(futures)
        self.package()
        self.status(f"ALL_DONE FAILED={failures} EXIT={int(bool(failures))}")
        return int(bool(failures))

    def finish(self, futures):
        failures = 0
        for future in as_completed(futures):
            try:
                failures += future.result()
            except Exception as exc:
                group = futures[future]
                self.status(f"GROUP_FAILED {group[0]} {type(exc).__name__} {exc}")
                failures += len(group)
        return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=HOSTS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu-lanes", required=True, type=int)
    parser.add_argument("--gpu-lanes", required=True, type=int)
    parser.add_argument("--only-array-learned", action="store_true")
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.cpu_lanes < 1 or args.gpu_lanes < 0:
        parser.error("Need at least one CPU lane and nonnegative GPU lanes")
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
