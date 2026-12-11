"""Chay lai toan bo hinh/bang cua bai voi CAN LUOI (monet.chi_mode = aod_grid), user uoc luong, 5 seed.

Khac monet_seed_rerun_worker (can Taylor cu):
  - Moi lenh python chay qua run_with_overrides.py --chi-mode aod_grid (train, nhan, critic, danh gia).
    PPO them --set monet.chi_mode=aod_grid (config.yaml cua run luu can luoi).
  - QiRL train lai o TUNG (N, mu): arrays <arrays-dir>/arrays_N<n>_mu<mu> (dung chung moi seed),
    fit --seed s. N != 6: mu = 0.05. N = 6: model mu = 0.05 danh gia P_J in {-10,...,30} + ablation,
    model mu in {0.10,...,0.25} danh gia dung mu do tai P_J = 20.
  - PPO [Hung] + WMMSE-init + chi: train o mu = 0.05 cho moi N (nhu bai), danh gia ca sweep mu.
  - PGA-WMMSE, FPA-WMMSE, BSUM-PDA + chi: chi danh gia.
Seed test = 200000 + 1000 * seed, 100 episode, batch 20. Fit / ablation da co trong --reuse-dir
(fit_N<n>_mu<mu>_s<seed>, ablation_s<seed>) thi dung lai. Diem da co thi bo qua (chay lai = tiep tuc).
    python tools_runner/monet_grid_worker.py --host busan --units "6:2,6:3" --arrays-dir <dir> \
        --reuse-dir <dir> --out <dir> --lanes 8 [--smoke]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_seed_rerun_worker as rerun  # noqa: E402

WRAP = rerun.RL / "run_with_overrides.py"
MUS, JAMS = rerun.MUS, rerun.JAMS
QIRL, PPO, SOLVERS = rerun.QIRL, rerun.PPO, rerun.SOLVERS


def mu_tag(mu):
    return f"{mu:g}"


class Worker(rerun.Worker):
    def run(self, label, script, *args):
        """Nhu monet_chi_worker.Worker.run nhung boc script bang run_with_overrides --chi-mode aod_grid."""
        self.status(f"START {label}")
        with (self.logs / f"{label}.log").open("wb") as stream:
            child = subprocess.Popen([sys.executable, "-B", str(WRAP), "--chi-mode", "aod_grid", "--", str(script),
                                      *map(str, args)],
                                     stdout=stream, stderr=subprocess.STDOUT, env=self.environment,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            self.status(f"PID {label} {child.pid}")
            code = child.wait()
        self.status(f"DONE {label} EXIT={code}")
        if code:
            raise RuntimeError(f"{label} exited {code}")

    def arrays_mu(self, n, mu):
        dest = self.args.arrays_dir.resolve() / f"arrays_N{n}_mu{mu_tag(mu)}"
        if not (dest / "labels.pt").is_file():
            raise FileNotFoundError(f"Shared arrays missing: {dest}")
        return dest

    def fitted_mu(self, n, mu, seed, arrays):
        name = f"fit_N{n}_mu{mu_tag(mu)}_s{seed}"
        for dest in (self.args.reuse_dir.resolve() / name, self.root / "fit" / name):
            if (dest / "mps.pt").is_file() and (dest / "rankers.pt").is_file():
                self.status(f"REUSE {name} {dest.parent.name}")
                return dest
        dest = self.root / "fit" / name
        if dest.exists():
            raise RuntimeError(f"Incomplete fit at {dest}; remove it by hand after checking")
        small = ["--batch", 2, "--slots", 8, "--selector-episodes", 2] if self.args.smoke else []
        self.run(f"fit_N{n}_mu{mu_tag(mu)}_s{seed}", rerun.TRAIN, "fit", "--antennas", n, "--kind", "mps_physics",
                 "--bond", 4, "--seed", seed, "--virtual-mu", mu, "--checkpoint-dir", arrays, "--out", dest,
                 "--device", "cuda:0", *small)
        return dest

    def qirl_mu(self, n, mu, seed):
        """Mot model QiRL (N, mu, seed): fit roi danh gia cac diem cua no."""
        arrays = self.arrays_mu(n, mu)
        fit = self.fitted_mu(n, mu, seed, arrays)
        model_args = ["--checkpoint-dir", arrays, "--mps-proposer", fit / "mps.pt", "--mps-rankers", fit / "rankers.pt"]
        if self.args.smoke or n != 6:
            calls = [(20., (mu,))]
        elif mu == .05:
            calls = [(jam, (.05,)) for jam in JAMS]
        else:
            calls = [(20., (mu,))]
        failures = 0
        for jam, mus in calls:
            try:
                self.evaluate(QIRL, n, seed, jam, mus, model_args)
            except (OSError, RuntimeError, ValueError) as exc:
                self.status(f"POINT_FAILED {QIRL} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
                failures += 1
        if n == 6 and mu == .05:
            failures += self.ablation(seed, arrays, fit)
        return failures

    def ablation(self, seed, arrays, fit):
        for out in (self.args.reuse_dir.resolve() / f"ablation_s{seed}", self.root / f"ablation_s{seed}"):
            if (out / "composition.csv").is_file():
                self.status(f"SKIP ablation s{seed} ({out.parent.name})")
                return 0
        try:
            self.run(f"ablation_s{seed}", rerun.ABLATION, "--checkpoint-dir", arrays, "--mps", fit / "mps.pt",
                     "--critic", fit / "rankers.pt", "--seed", seed, "--virtual-mu", .05,
                     "--out", self.root / f"ablation_s{seed}", "--device", "cuda:0",
                     *(["--smoke"] if self.args.smoke else []))
            return 0
        except RuntimeError as exc:
            self.status(f"POINT_FAILED ablation s{seed} {exc}")
            return 1

    def checkpoint(self, method, n, seed):
        """PPO train o can luoi: --set monet.chi_mode=aod_grid (ghi vao config.yaml cua run)."""
        if method != PPO:
            raise ValueError(method)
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
        self.run(f"train_{method}_N{n}_s{seed}", rerun.hung.HUNG_SCRIPT[method],
                 "--experiment", "monet_fd", "--seed", seed, "--device", "cuda:0", *extra,
                 "--set", f"algo={method}", "--set", "env.interface_overrides.rescale=true",
                 "--set", "env.interface_overrides.bf_mode=wmmse_residual",
                 "--set", "monet.chi_mode=aod_grid",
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
        config = (metas[-1].parent / "config.yaml").read_text(encoding="utf-8-sig")
        if "chi_mode: aod_grid" not in config:
            raise ValueError(f"{method} N={n} seed={seed}: config.yaml has no chi_mode aod_grid")
        return metas[-1].parent, used

    def launch(self):
        units = [tuple(int(v) for v in u.split(":")) for u in self.args.units.split(",")]
        if self.args.smoke:
            units = units[:1]
        jobs = [(self.ppo, (n, s)) for n, s in units]                                 # PPO lau nhat -> xep truoc
        for n, s in units:
            mus = MUS if (n == 6 and not self.args.smoke) else (.05,)
            jobs += [(self.qirl_mu, (n, mu, s)) for mu in mus]
        jobs += [(self.solver, (m, n, s, call)) for m in SOLVERS for n, s in units
                 for call in rerun.eval_calls(m, n, self.args.smoke)]
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} UNITS={units} TASKS={len(jobs)} "
                    f"SMOKE={self.args.smoke} CHI=aod_grid")
        failures = 0
        with ThreadPoolExecutor(max_workers=self.args.lanes) as pool:
            futures = {pool.submit(fn, *a): (fn.__name__, a) for fn, a in jobs}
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
    parser.add_argument("--host", required=True)
    parser.add_argument("--units", required=True, help='cap N:seed, vd "6:2,6:3,7:2"')
    parser.add_argument("--arrays-dir", required=True, type=Path, help="chua arrays_N<n>_mu<mu> (dung chung moi seed)")
    parser.add_argument("--reuse-dir", required=True, type=Path, help="chua fit_N<n>_mu<mu>_s<seed>, ablation_s<seed> da co")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--smoke", action="store_true", help="unit dau, 2 episode, 4 slot, train rat ngan")
    args = parser.parse_args()
    args.beam = "wmmse"
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
