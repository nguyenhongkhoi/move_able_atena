"""Thu xu huong (1 seed / N) cho 3 baseline moi, N = 4..8, P_J = 20 dBm, mu = 0.05, 30 dBm.

- greedy_mrt: tim kiem greedy theo toa do, beam MRT (khong ne warden), chi co chi robust.
- hung_ppo_mmse / hung_td3_mmse (--beam mmse) hoac hung_*_wmmse (--beam wmmse, beam khoi tao WMMSE):
  Hung PPO / TD3 train lai voi beam khoi tao MMSE robust
  (env.interface_overrides.bf_mode=mmse_residual: W = W_MMSE + phan du tu action) + co chi.
Seed danh gia = 200000 + 1000 * seed, 100 episode, batch 20 (giong bang 5 seed cua bai).
Dung lai Worker cua monet_chi_worker (log, train, danh gia, kiem chu ky summary).
    python tools_runner/monet_hung_mmse_worker.py --out <dir> --lanes 6 [--smoke] [--seeds 0]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_chi_worker as base  # noqa: E402

HUNG_SCRIPT = {f"hung_{algo}_{beam}": Path(f"code/base_line_code/hung_{algo}/" + ("run.py" if algo == "ppo" else "train.py"))
               for algo in ("ppo", "td3") for beam in ("mmse", "wmmse")}
ANTENNAS = (4, 5, 6, 7, 8)


class Worker(base.Worker):
    def checkpoint(self, method, n, seed):
        """Train Hung + MMSE (hoac dung lai run da xong trong --out)."""
        dest = self.root / "models" / f"N{n}" / method / f"seed_{seed}"
        for meta in sorted(dest.glob(f"{method}_ma/*/meta.json")):
            used = json.loads(meta.read_text(encoding="utf-8-sig")).get("model_used")
            used = "last.pt" if used == "last" else used
            if used and (meta.parent / used).is_file():
                self.status(f"REUSE {method}_N{n}_s{seed} {meta.parent.name}")
                return meta.parent, used
        extra = ["--smoke_test"] if self.args.smoke else []
        self.run(f"train_{method}_N{n}_s{seed}", HUNG_SCRIPT[method],
                 "--experiment", "monet_fd", "--seed", seed, "--device", "cuda:0", *extra,
                 "--set", f"algo={method}", "--set", "env.interface_overrides.rescale=true",
                 "--set", f"env.interface_overrides.bf_mode={method.rsplit('_', 1)[1]}_residual",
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

    def task(self, task):
        method, n, seed = task
        model_args = []
        if method in HUNG_SCRIPT:
            run, used = self.checkpoint(method, n, seed)
            model_args = ["--ppo-run", run, "--ppo-checkpoint", used]
        try:
            self.evaluate(method, n, seed, 20., (.05,), model_args)
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            self.status(f"POINT_FAILED {method} N={n} s={seed} {type(exc).__name__} {exc}")
            return 1

    def launch(self):
        antennas = (4,) if self.args.smoke else ANTENNAS
        # TD3 lau nhat -> xep truoc
        methods = ((f"hung_td3_{self.args.beam}", f"hung_ppo_{self.args.beam}")
                   + (("greedy_mrt",) if self.args.beam == "mmse" else ()))
        mine = [(m, n, s) for m in methods
                for n in antennas for s in self.args.seeds]
        self.status(f"LAUNCH TASKS={len(mine)} SMOKE={self.args.smoke}")
        failures = 0
        with ThreadPoolExecutor(max_workers=self.args.lanes) as pool:
            futures = {pool.submit(self.task, t): t for t in mine}
            for future in as_completed(futures):
                try:
                    failures += future.result()
                except Exception as exc:
                    self.status(f"TASK_FAILED {futures[future]} {type(exc).__name__} {exc}")
                    failures += 1
        self.status(f"ALL_DONE FAILED={failures} EXIT={int(bool(failures))}")
        return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--beam", choices=("mmse", "wmmse"), default="mmse",
                        help="beam khoi tao cua Hung PPO/TD3; mmse chay them greedy_mrt")
    parser.add_argument("--smoke", action="store_true", help="N = 4, 2 episode, 4 slot, train --smoke_test")
    args = parser.parse_args()
    args.host = "busan"
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
