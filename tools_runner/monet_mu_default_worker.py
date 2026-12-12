"""Doi cau hinh mac dinh sang mot sai so AoD khac (vd mu = 0.10), can luoi, user uoc luong.

Chay lai hai sweep cua bai tai mu moi:
  - rate theo N: N in {4,...,8} tai P_J = 20 dBm;
  - rate theo P_J: N = 6, P_J in {-10, 0, 10, 20, 30} dBm.
QiRL train lai tai (N, mu): arrays_N<n>_mu<mu> (prepare, dung chung moi seed) -> fit --seed s
(luon train o P_J = 20, giong bai). Baseline chi danh gia. Moi lenh qua run_with_overrides --chi-mode aod_grid.
Seed test = 200000 + 1000 * seed, 100 episode, batch 20 (cung bo kenh voi dot 5 seed can luoi).
Arrays tim trong --arrays-dir roi <out>; fit tim trong --reuse-dir roi <out>/fit; thieu thi tu tao.
Diem da co summary.csv day du thi bo qua (chay lai = tiep tuc).
    python tools_runner/monet_mu_default_worker.py --host s4060 --mu 0.1 --units "4:4,5:4,6:4,7:4,8:4" \
        --methods qirl pga --arrays-dir <dir> --reuse-dir <dir> --out <dir> --lanes 5 [--smoke]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_grid_worker as grid  # noqa: E402
import monet_seed_rerun_worker as rerun  # noqa: E402

METHODS = {"qirl": rerun.QIRL, "pga": "pga_wmmse", "fpa": "fpa_wmmse", "bsum": "mao_ma_pda_chi"}


class Worker(grid.Worker):
    def arrays_mu(self, n, mu):
        """Arrays cua (N, mu): dung lai neu co, khong thi prepare (train o P_J = 20 nhu bai)."""
        name = f"arrays_N{n}_mu{grid.mu_tag(mu)}"
        for dest in (self.args.arrays_dir.resolve() / name, self.root / name):
            if (dest / "labels.pt").is_file() and (dest / "w256.pt").is_file():
                self.status(f"REUSE {name} {dest.parent.name}")
                return dest
        dest = self.root / name
        if dest.exists():
            raise RuntimeError(f"Incomplete arrays at {dest}; remove it by hand after checking")
        small = (["--batch", 2, "--slots", 8, "--stride", 3, "--beam-rollouts", 1, "--label-rollouts", 1]
                 if self.args.smoke else [])
        self.run(f"prepare_N{n}_mu{grid.mu_tag(mu)}", rerun.TRAIN, "prepare", "--antennas", n,
                 "--virtual-mu", mu, "--out", dest, "--device", "cuda:0", *small)
        return dest

    def calls(self, n):
        """(P_J, (mu,)) can danh gia: N = 6 quet P_J, N khac chi P_J = 20."""
        mu = self.args.mu
        if self.args.smoke or n != 6:
            return [(20., (mu,))]
        return [(jam, (mu,)) for jam in rerun.JAMS]

    def qirl_default(self, n, seed):
        mu = self.args.mu
        arrays = self.arrays_mu(n, mu)
        fit = self.fitted_mu(n, mu, seed, arrays)
        model_args = ["--checkpoint-dir", arrays, "--mps-proposer", fit / "mps.pt", "--mps-rankers", fit / "rankers.pt"]
        failures = 0
        for jam, mus in self.calls(n):
            try:
                self.evaluate(rerun.QIRL, n, seed, jam, mus, model_args)
            except (OSError, RuntimeError, ValueError) as exc:
                self.status(f"POINT_FAILED {rerun.QIRL} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
                failures += 1
        return failures

    def launch(self):
        units = [tuple(int(v) for v in u.split(":")) for u in self.args.units.split(",")]
        if self.args.smoke:
            units = units[:1]
        jobs = []
        if "qirl" in self.args.methods:
            jobs += [(self.qirl_default, (n, s)) for n, s in units]                  # train lau nhat -> xep truoc
        for key in self.args.methods:
            if key == "qirl":
                continue
            jobs += [(self.solver, (METHODS[key], n, s, call)) for n, s in units for call in self.calls(n)]
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} MU={self.args.mu} UNITS={units} "
                    f"METHODS={self.args.methods} TASKS={len(jobs)} SMOKE={self.args.smoke} CHI=aod_grid")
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
    parser.add_argument("--mu", required=True, type=float, help="sai so AoD cua cau hinh mac dinh moi")
    parser.add_argument("--units", required=True, help='cap N:seed, vd "4:4,6:4"')
    parser.add_argument("--methods", nargs="+", default=["qirl", "pga"], choices=sorted(METHODS))
    parser.add_argument("--arrays-dir", required=True, type=Path, help="chua arrays_N<n>_mu<mu> da co")
    parser.add_argument("--reuse-dir", required=True, type=Path, help="chua fit_N<n>_mu<mu>_s<seed> da co")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--smoke", action="store_true", help="unit dau, 2 episode, 4 slot, train rat ngan")
    args = parser.parse_args()
    if not 0 < args.mu <= .35:
        parser.error("--mu must be in (0, 0.35]")
    args.beam = "wmmse"
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
