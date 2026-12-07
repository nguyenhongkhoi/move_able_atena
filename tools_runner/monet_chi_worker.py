"""Chay lai 3 baseline yeu voi rescale chi (Cor. 2.3) tren dung luoi cua bai, 5 seed.

- mao_ma_pda_chi: BSUM-PDA giu nguyen, chi thu nho W sau solver (chi danh gia, khong train).
- hung_ppo_chi / hung_td3_chi: train lai Hung PPO / TD3 voi env.interface_overrides.rescale=true
  cho moi N = 4..8 va seed 0..4, roi danh gia (khong train lai) tai moi diem P_J va mu.
Luoi (giong hinh / bang cua bai, P_AP = 30 dBm):
  N in {4,5,7,8} tai P_J = 20, mu = 0.05;  N = 6: P_J in {-10,0,10,20,30} tai mu = 0.05
  va mu in {0.05,0.10,0.15,0.20,0.25} tai P_J = 20.
Seed danh gia = 200000 + 1000 * seed, 100 episode, batch 20 (giong cac phuong phap khac).
Chia viec giua cac may theo chi phi uoc luong (deterministic); moi may chay:
  python tools_runner/monet_chi_worker.py --host s5060 --out <dir> --lanes 10 [--smoke]
Diem da co summary.csv hop le trong --out se duoc bo qua (chay lai = tiep tuc).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

RL = Path("code/Rl_code")
EVAL = RL / "evaluate_virtual_aod.py"
HUNG_SCRIPT = {"hung_ppo_chi": Path("code/base_line_code/hung_ppo/run.py"),
               "hung_td3_chi": Path("code/base_line_code/hung_td3/train.py")}
METHODS = ("mao_ma_pda_chi", "hung_ppo_chi", "hung_td3_chi")
SEEDS = range(5)
MUS = (.05, .10, .15, .20, .25)
JAMS = (-10., 0., 10., 20., 30.)
HOSTS = {"s5060": 10, "s3060": 10}  # may -> so luong song song (chi dung de chia viec)
# Chi phi uoc luong (phut-luong), lay tu dot sweep 2026-12-05
TRAIN_COST = {"hung_ppo_chi": 20., "hung_td3_chi": 40.}
MAO_COST = 12.
GUARD = Lock()


def eval_calls(method, n):
    """Cac lenh danh gia (P_J, danh sach mu) cho mot model / mot N."""
    if n != 6:
        return [(20., (.05,))]
    calls = [(jam, (.05,)) for jam in JAMS if jam != 20.]
    if method == "mao_ma_pda_chi":
        # BSUM-PDA ton CPU: tach moi mu thanh mot lenh de chia luong deu
        return calls + [(20., (mu,)) for mu in MUS]
    return calls + [(20., MUS)]


def tasks():
    """Moi task = (method, N, seed, [lenh danh gia]); Hung train mot lan roi danh gia het."""
    out = []
    for method in METHODS:
        for n in (4, 5, 6, 7, 8):
            for seed in SEEDS:
                if method == "mao_ma_pda_chi":
                    out += [(method, n, seed, (call,), MAO_COST * len(call[1])) for call in eval_calls(method, n)]
                else:
                    calls = tuple(eval_calls(method, n))
                    out.append((method, n, seed, calls, TRAIN_COST[method] + len(calls)))
    return out


def allocation():
    """Chia tham lam: task nang nhat vao may dang nhe nhat (tinh theo chi phi / so luong)."""
    load = dict.fromkeys(HOSTS, 0.)
    jobs = {host: [] for host in HOSTS}
    for task in sorted(tasks(), key=lambda t: (-t[4], t[0], t[1], t[2], t[3])):
        host = min(HOSTS, key=lambda h: ((load[h] + task[4]) / HOSTS[h], h))
        load[host] += task[4]
        jobs[host].append(task)
    return jobs, load


class Worker:
    def __init__(self, args):
        self.args = args
        self.root = args.out.resolve()
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        scratch = self.root / "tmp"
        scratch.mkdir(exist_ok=True)
        self.environment = dict(os.environ, TEMP=str(scratch), TMP=str(scratch), OMP_NUM_THREADS="1",
                                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                                PYTHONUTF8="1")
        self.points = self.root / "points.jsonl"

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

    def checkpoint(self, method, n, seed):
        """Train Hung + chi (hoac dung lai run da train xong trong --out)."""
        dest = self.root / "models" / f"N{n}" / method / f"seed_{seed}"
        found = None
        for meta in sorted(dest.glob(f"{method}_ma/*/meta.json")):
            used = json.loads(meta.read_text(encoding="utf-8-sig")).get("model_used")
            used = "last.pt" if used == "last" else used
            if used and (meta.parent / used).is_file():
                found = (meta.parent, used)
        if found is not None:
            self.status(f"REUSE {method}_N{n}_s{seed} {found[0].name}")
            return found
        extra = ["--smoke_test"] if self.args.smoke else []
        self.run(f"train_{method}_N{n}_s{seed}", HUNG_SCRIPT[method],
                 "--experiment", "monet_fd", "--seed", seed, "--device", "cuda:0", *extra,
                 "--set", f"algo={method}", "--set", "env.interface_overrides.rescale=true",
                 "--set", f"system.N={n}", "--set", "system.K=3",
                 "--set", f"runtime.results_root={dest.as_posix()}",
                 "--set", "eval.final_sweeps=[p_max]", "--set", "eval.n_eval_ep_final=2",
                 "--set", "power.p_max_eval_dBm=[30]")
        metas = sorted(dest.glob(f"{method}_ma/*/meta.json"))
        if not metas:
            raise FileNotFoundError(f"{method} N={n} seed={seed}: no finished run")
        used = json.loads(metas[-1].read_text(encoding="utf-8-sig"))["model_used"]
        used = "last.pt" if used == "last" else used
        if not (metas[-1].parent / used).is_file():
            raise FileNotFoundError(f"{method} N={n} seed={seed}: checkpoint {used} missing")
        return metas[-1].parent, used

    def evaluate(self, method, n, seed, jam, mus, model_args):
        seed_base = 200000 + 1000 * seed
        tag = "mu" + "_".join(f"{mu:.2f}" for mu in mus)
        label = f"{method}_N{n}_s{seed}_J{jam:g}_{tag}"
        output = self.root / "points" / label
        summary = output / "summary.csv"
        if not summary.is_file():
            size = (["--episodes", 2, "--batch", 2, "--slots", 4] if self.args.smoke
                    else ["--episodes", 100, "--batch", 20])
            device = "cpu" if method == "mao_ma_pda_chi" else "cuda:0"
            self.run(label, EVAL, "evaluate", "--methods", method, "--antennas", n, "--train-seed", seed,
                     "--seed-base", seed_base, "--mu", *mus, "--power-dBm", 30, "--jam-dBm", jam,
                     "--device", device, "--out", output, *size, *model_args)
        else:
            self.status(f"SKIP {label} (summary exists)")
        with summary.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        episodes = 2 if self.args.smoke else 100
        got = sorted(round(float(row["mu"]), 3) for row in rows)
        if got != sorted(round(mu, 3) for mu in mus):
            raise ValueError(f"{label}: mu rows {got}")
        for row in rows:
            signature = tuple(float(row[key]) for key in ("N", "p_max_dBm", "P_J_dBm", "train_seed",
                                                          "seed_base", "episodes"))
            if signature != (n, 30., jam, seed, seed_base, episodes) or row["method"] != method:
                raise ValueError(f"{label}: bad signature {signature} {row['method']}")
            row.update(host=self.args.host, data_dir=output.relative_to(self.root).as_posix())
        with GUARD, self.points.open("a", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)

    def task(self, task):
        method, n, seed, calls, _ = task
        model_args = []
        if method in HUNG_SCRIPT:
            run, used = self.checkpoint(method, n, seed)
            model_args = ["--ppo-run", run, "--ppo-checkpoint", used]
        failures = 0
        for jam, mus in calls:
            try:
                self.evaluate(method, n, seed, jam, mus, model_args)
            except (OSError, RuntimeError, ValueError) as exc:
                self.status(f"POINT_FAILED {method} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
                failures += 1
        return failures

    def launch(self):
        jobs, load = allocation()
        mine = jobs[self.args.host]
        if self.args.smoke:
            # Mot task nho moi phuong phap, N = 4, seed 0 (kiem pipeline: train -> checkpoint -> danh gia)
            mine = [t for t in tasks() if t[1] == 4 and t[2] == 0]
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} TASKS={len(mine)} SMOKE={self.args.smoke}"
                    f" EST_HOURS={load[self.args.host] / HOSTS[self.args.host] / 60:.1f}")
        failures = 0
        with ThreadPoolExecutor(max_workers=self.args.lanes) as pool:
            futures = {pool.submit(self.task, task): task for task in mine}
            for future in as_completed(futures):
                try:
                    failures += future.result()
                except Exception as exc:
                    task = futures[future]
                    self.status(f"TASK_FAILED {task[:3]} {type(exc).__name__} {exc}")
                    failures += len(task[3])
        self.status(f"ALL_DONE FAILED={failures} EXIT={int(bool(failures))}")
        return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, choices=tuple(HOSTS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--smoke", action="store_true", help="2 episode, 4 slot, train --smoke_test")
    parser.add_argument("--plan", action="store_true", help="Chi in bang chia viec roi thoat")
    args = parser.parse_args()
    if args.plan:
        jobs, load = allocation()
        for host, items in jobs.items():
            print(host, len(items), "tasks", f"{load[host] / HOSTS[host] / 60:.1f} h")
        return 0
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
