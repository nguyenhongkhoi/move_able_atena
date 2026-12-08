"""PPO + WMMSE-init (Hung) va greedy-MRT tren dung luoi 5 seed cua hinh bai (giong monet_chi_worker).

Luoi (P_AP = 30 dBm):
  N in {4,5,7,8} tai P_J = 20, mu = 0.05;  N = 6: P_J in {-10,0,10,20,30} tai mu = 0.05
  va mu in {0.05,...,0.25} tai P_J = 20.  Seed 0..4.
- hung_ppo_wmmse: train mot lan moi (N, seed) tai P_J = 20 (bf_mode=wmmse_residual + co chi),
  roi danh gia (khong train lai) tai moi diem P_J va mu. Model seed 0 dung lai tu --reuse (neu co).
- greedy_mrt: khong train; moi diem (P_J, mu) mot lenh danh gia rieng (ton CPU).
Seed danh gia = 200000 + 1000 * seed, 100 episode, batch 20. Diem da co summary.csv thi bo qua.
    python tools_runner/monet_ppo_greedy_sweep_worker.py --out <dir> --lanes 12 [--reuse <old full dir>] [--smoke]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_hung_mmse_worker as hung  # noqa: E402

SEEDS = range(5)
ANTENNAS = (4, 5, 6, 7, 8)
MUS = (.05, .10, .15, .20, .25)
JAMS = (-10., 0., 10., 20., 30.)


def eval_calls(method, n):
    """Cac lenh danh gia (P_J, danh sach mu) cho mot (method, N, seed)."""
    if n != 6:
        return [(20., (.05,))]
    calls = [(jam, (.05,)) for jam in JAMS if jam != 20.]
    if method == "greedy_mrt":
        return calls + [(20., (mu,)) for mu in MUS]
    return calls + [(20., MUS)]


class Worker(hung.Worker):
    def checkpoint(self, method, n, seed):
        """Dung lai model da train (--out truoc, roi --reuse), neu khong co thi train."""
        roots = [self.root] + ([self.args.reuse.resolve()] if self.args.reuse else [])
        for root in roots:
            dest = root / "models" / f"N{n}" / method / f"seed_{seed}"
            for meta in sorted(dest.glob(f"{method}_ma/*/meta.json")):
                used = json.loads(meta.read_text(encoding="utf-8-sig")).get("model_used")
                used = "last.pt" if used == "last" else used
                if used and (meta.parent / used).is_file():
                    self.status(f"REUSE {method}_N{n}_s{seed} {meta.parent}")
                    return meta.parent, used
        return super().checkpoint(method, n, seed)

    def task(self, task):
        method, n, seed, calls = task
        model_args = []
        if method in hung.HUNG_SCRIPT:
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
        if self.args.smoke:
            mine = [("hung_ppo_wmmse", 4, 0, ((20., (.05,)),)), ("greedy_mrt", 4, 0, ((20., (.05,)),))]
        else:
            # PPO (train lau) xep truoc; greedy moi diem mot task de chia luong deu
            mine = [("hung_ppo_wmmse", n, s, tuple(eval_calls("hung_ppo_wmmse", n)))
                    for s in SEEDS for n in ANTENNAS]
            mine += [("greedy_mrt", n, s, (call,)) for n in ANTENNAS for s in SEEDS
                     for call in eval_calls("greedy_mrt", n)]
        self.status(f"LAUNCH_PID={os.getpid()} TASKS={len(mine)} SMOKE={self.args.smoke}")
        failures = 0
        with ThreadPoolExecutor(max_workers=self.args.lanes) as pool:
            futures = {pool.submit(self.task, t): t for t in mine}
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
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--reuse", type=Path, default=None, help="thu muc full/ cua run cu (co models/)")
    parser.add_argument("--smoke", action="store_true", help="N = 4, 2 episode, 4 slot, train --smoke_test")
    args = parser.parse_args()
    args.host = "busan"
    args.beam = "wmmse"
    if args.smoke:
        args.reuse = None
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
