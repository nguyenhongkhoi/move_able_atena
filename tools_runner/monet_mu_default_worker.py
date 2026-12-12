"""Doi cau hinh mac dinh sang mot sai so AoD khac (vd mu = 0.10), can luoi, user uoc luong.

Chay lai hai sweep cua bai tai mu moi:
  - rate theo N: N in {4,...,8} tai P_J = 20 dBm;
  - rate theo P_J: N = 6, P_J in --jams (mac dinh {-10, 0, 10, 20, 30} dBm).
QiRL train lai tai (N, mu): arrays_N<n>_mu<mu> (prepare, dung chung moi seed) -> fit --seed s.
--train-per-jam: QiRL train lai ca theo P_J (arrays_N<n>_mu<mu>_J<j>, P_J co dinh luc train qua
run_with_overrides --jam-dBm); khong co co nay thi model P_J = 20 dung cho moi P_J (nhu bai cu).
Baseline chi danh gia. Moi lenh qua run_with_overrides --chi-mode aod_grid.
Seed test = 200000 + 1000 * seed, 100 episode, batch 20 (cung bo kenh voi dot 5 seed can luoi).
Arrays tim trong --arrays-dir roi <out>; fit tim trong --reuse-dir roi <out>/fit; thieu thi tu tao.
Diem da co summary.csv day du thi bo qua (chay lai = tiep tuc).
--antenna-off K: buoc danh gia QiRL chay qua diag_antenna_off.py --min-keep K (cho phep tat bot anten o beam
WMMSE cuoi, giu >= K anten); baseline (PGA...) van danh gia nhu cu.
    python tools_runner/monet_mu_default_worker.py --host s4060 --mu 0.1 --units "4:4,5:4,6:4,7:4,8:4" \
        --methods qirl pga --arrays-dir <dir> --reuse-dir <dir> --out <dir> --lanes 5 [--train-per-jam] [--smoke]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_grid_worker as grid  # noqa: E402
import monet_seed_rerun_worker as rerun  # noqa: E402

METHODS = {"qirl": rerun.QIRL, "pga": "pga_wmmse", "fpa": "fpa_wmmse", "bsum": "mao_ma_pda_chi"}
DIAG_OFF = grid.rerun.RL / "diag_antenna_off.py"
TRAIN_JAM = 20.   # P_J khi train mac dinh (config monet.P_J_dBm)
LOCKS, LOCKS_GUARD = {}, Lock()


def lock_for(name):
    """Mot khoa cho moi thu muc train: hai job khong prepare / fit cung mot cho."""
    with LOCKS_GUARD:
        return LOCKS.setdefault(name, Lock())


def cond_tag(n, mu, jam):
    """Ten cau hinh train: giu ten cu khi P_J = 20 de dung lai arrays / fit da co."""
    tag = f"N{n}_mu{grid.mu_tag(mu)}"
    return tag if jam == TRAIN_JAM else f"{tag}_J{jam:g}"


class Worker(grid.Worker):
    def run(self, label, script, *args, jam=None):
        """Nhu grid.Worker.run; jam != None thi them --jam-dBm cho wrapper (P_J co dinh luc train)."""
        if (self.args.antenna_off and Path(script).name == "evaluate_virtual_aod.py"
                and label.startswith(rerun.QIRL + "_")):
            script, args = DIAG_OFF, ("--min-keep", self.args.antenna_off, *args)   # QiRL: cho tat anten
        self.status(f"START {label}")
        wrap = ["--chi-mode", "aod_grid"] + ([] if jam is None else ["--jam-dBm", f"{jam:g}"])
        with (self.logs / f"{label}.log").open("wb") as stream:
            child = subprocess.Popen([sys.executable, "-B", str(grid.WRAP), *wrap, "--", str(script),
                                      *map(str, args)],
                                     stdout=stream, stderr=subprocess.STDOUT, env=self.environment,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            self.status(f"PID {label} {child.pid}")
            code = child.wait()
        self.status(f"DONE {label} EXIT={code}")
        if code:
            raise RuntimeError(f"{label} exited {code}")

    def arrays_cond(self, n, mu, jam):
        """Arrays cua (N, mu, P_J train): dung lai neu co, khong thi prepare."""
        name = f"arrays_{cond_tag(n, mu, jam)}"
        for dest in (self.args.arrays_dir.resolve() / name, self.root / name):
            if (dest / "labels.pt").is_file() and (dest / "w256.pt").is_file():
                self.status(f"REUSE {name} {dest.parent.name}")
                break
        else:
            dest = self.root / name
            if dest.exists():
                raise RuntimeError(f"Incomplete arrays at {dest}; remove it by hand after checking")
            small = (["--batch", 2, "--slots", 8, "--stride", 3, "--beam-rollouts", 1, "--label-rollouts", 1]
                     if self.args.smoke else [])
            self.run(f"prepare_{cond_tag(n, mu, jam)}", rerun.TRAIN, "prepare", "--antennas", n,
                     "--virtual-mu", mu, "--out", dest, "--device", "cuda:0", *small, jam=jam)
        # config.yaml cua arrays ghi P_J luc train: phai dung muc yeu cau
        text = (dest / "config.yaml").read_text(encoding="utf-8-sig")
        line = next((ln for ln in text.splitlines() if ln.strip().startswith("jam_dBm:")), "")
        if not line or float(line.split(":", 1)[1]) != jam:
            raise ValueError(f"{dest}: training jam '{line.strip()}' != {jam:g}")
        return dest

    def fitted_cond(self, n, mu, jam, seed, arrays):
        name = f"fit_{cond_tag(n, mu, jam)}_s{seed}"
        for dest in (self.args.reuse_dir.resolve() / name, self.root / "fit" / name):
            if (dest / "mps.pt").is_file() and (dest / "rankers.pt").is_file():
                self.status(f"REUSE {name} {dest.parent.name}")
                return dest
        dest = self.root / "fit" / name
        if dest.exists():
            raise RuntimeError(f"Incomplete fit at {dest}; remove it by hand after checking")
        small = ["--batch", 2, "--slots", 8, "--selector-episodes", 2] if self.args.smoke else []
        self.run(name, rerun.TRAIN, "fit", "--antennas", n, "--kind", "mps_physics", "--bond", 4, "--seed", seed,
                 "--virtual-mu", mu, "--checkpoint-dir", arrays, "--out", dest, "--device", "cuda:0", *small, jam=jam)
        return dest

    def jams(self, n):
        """Cac muc P_J danh gia: N = 6 quet --jams, N khac chi P_J = 20."""
        if self.args.smoke:   # smoke thu ca nhanh train theo P_J (muc dau cua --jams)
            return [self.args.jams[0]] if self.args.train_per_jam else [TRAIN_JAM]
        if n != 6:
            return [TRAIN_JAM]
        return list(self.args.jams)

    def qirl_point(self, n, seed, jam):
        """Mot diem QiRL: train (theo P_J neu --train-per-jam) roi danh gia tai (N, mu, P_J)."""
        mu = self.args.mu
        train_jam = jam if self.args.train_per_jam else TRAIN_JAM
        with lock_for(cond_tag(n, mu, train_jam)):
            arrays = self.arrays_cond(n, mu, train_jam)
        with lock_for(f"{cond_tag(n, mu, train_jam)}_s{seed}"):
            fit = self.fitted_cond(n, mu, train_jam, seed, arrays)
        model_args = ["--checkpoint-dir", arrays, "--mps-proposer", fit / "mps.pt", "--mps-rankers", fit / "rankers.pt"]
        try:
            self.evaluate(rerun.QIRL, n, seed, jam, (mu,), model_args)
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            self.status(f"POINT_FAILED {rerun.QIRL} N={n} s={seed} J={jam} mu={mu} {type(exc).__name__} {exc}")
            return 1

    def launch(self):
        units = [tuple(int(v) for v in u.split(":")) for u in self.args.units.split(",")]
        if self.args.smoke:
            units = units[:1]
        jobs = []
        if "qirl" in self.args.methods:
            jobs += [(self.qirl_point, (n, s, jam)) for n, s in units for jam in self.jams(n)]  # train -> xep truoc
        for key in self.args.methods:
            if key == "qirl":
                continue
            jobs += [(self.solver, (METHODS[key], n, s, (jam, (self.args.mu,))))
                     for n, s in units for jam in self.jams(n)]
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} MU={self.args.mu} UNITS={units} "
                    f"JAMS={self.args.jams} PER_JAM={self.args.train_per_jam} METHODS={self.args.methods} "
                    f"TASKS={len(jobs)} SMOKE={self.args.smoke} CHI=aod_grid ANTENNA_OFF={self.args.antenna_off}")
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
    parser.add_argument("--jams", nargs="+", type=float, default=list(rerun.JAMS), help="P_J (dBm) cho N = 6")
    parser.add_argument("--train-per-jam", action="store_true", help="QiRL train lai tai tung P_J")
    parser.add_argument("--arrays-dir", required=True, type=Path, help="chua arrays_N<n>_mu<mu>[_J<j>] da co")
    parser.add_argument("--reuse-dir", required=True, type=Path, help="chua fit_N<n>_mu<mu>[_J<j>]_s<seed> da co")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--antenna-off", type=int, default=0,
                        help="K > 0: QiRL danh gia qua diag_antenna_off.py --min-keep K (tat bot anten o beam cuoi)")
    parser.add_argument("--smoke", action="store_true", help="unit dau, 2 episode, 4 slot, train rat ngan")
    args = parser.parse_args()
    if not 0 < args.mu <= .35:
        parser.error("--mu must be in (0, 0.35]")
    args.beam = "wmmse"
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
