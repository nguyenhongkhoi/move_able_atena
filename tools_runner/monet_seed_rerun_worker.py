"""Train lai toan bo cac hinh/bang cua bai voi seed moi (mac dinh 5), giu can Taylor cu va user bat dinh.

Moi may nhan tron cac N cua minh (HOST_N). Voi moi N:
  - QiRL: train_fourier_array prepare (arrays dung chung moi seed, mu = 0.05, ke ca N = 6)
          -> fit --kind mps_physics --seed s -> danh gia mps_own_wmmse; N = 6 them ablation 4 bien the.
  - PPO [Hung] + WMMSE-init + chi: train tai P_J = 20 roi danh gia.
  - PGA-WMMSE, FPA-WMMSE, BSUM-PDA + chi: chi danh gia.
Luoi (P_AP = 30 dBm): N != 6 tai P_J = 20, mu = 0.05; N = 6: P_J in {-10,0,10,20,30} @ mu 0.05 va
mu in {0.05,...,0.25} @ P_J 20. Seed test = 200000 + 1000 * seed, 100 episode, batch 20.
Diem / model da co thi bo qua (chay lai = tiep tuc). Bo MLP (thay chay rieng).
    python tools_runner/monet_seed_rerun_worker.py --host busan --out <dir> --lanes 8 --seeds 5 [--smoke]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monet_hung_mmse_worker as hung  # noqa: E402

RL = Path("code/Rl_code")
TRAIN = RL / "train_fourier_array.py"
ABLATION = RL / "study_qirl_components_seed.py"
HOST_N = {"busan": (6,), "s5060": (7,), "s4060": (8,), "s3060": (4, 5)}
MUS = (.05, .10, .15, .20, .25)
JAMS = (-10., 0., 10., 20., 30.)
QIRL, PPO = "mps_own_wmmse", "hung_ppo_wmmse"
SOLVERS = ("pga_wmmse", "fpa_wmmse", "mao_ma_pda_chi")


def eval_calls(method, n, smoke):
    """(P_J, danh sach mu) can danh gia cho mot (method, N)."""
    if smoke or n != 6:
        return [(20., (.05,))]
    calls = [(jam, (.05,)) for jam in JAMS if jam != 20.]
    if method == "mao_ma_pda_chi":
        return calls + [(20., (mu,)) for mu in MUS]   # BSUM ton CPU: moi mu mot lenh
    return calls + [(20., MUS)]


class Worker(hung.Worker):
    def arrays(self, n):
        base = self.args.arrays_dir.resolve() if self.args.arrays_dir else self.root / "arrays"
        dest = base / f"N{n}"
        if self.args.arrays_dir and not (dest / "labels.pt").is_file():
            raise FileNotFoundError(f"Shared arrays for N={n} missing in {base}")
        if (dest / "labels.pt").is_file() and (dest / "w256.pt").is_file():
            self.status(f"REUSE arrays N{n}")
            return dest
        if dest.exists():
            raise RuntimeError(f"Incomplete arrays at {dest}; remove it by hand after checking")
        small = (["--batch", 2, "--slots", 8, "--stride", 3, "--beam-rollouts", 1, "--label-rollouts", 1]
                 if self.args.smoke else [])
        self.run(f"prepare_N{n}", TRAIN, "prepare", "--antennas", n, "--out", dest, "--device", "cuda:0", *small)
        return dest

    def fitted(self, n, seed, arrays):
        dest = self.root / "fit" / f"N{n}_s{seed}"
        if (dest / "mps.pt").is_file() and (dest / "rankers.pt").is_file():
            self.status(f"REUSE fit N{n}_s{seed}")
            return dest
        if dest.exists():
            raise RuntimeError(f"Incomplete fit at {dest}; remove it by hand after checking")
        small = ["--batch", 2, "--slots", 8, "--selector-episodes", 2] if self.args.smoke else []
        self.run(f"fit_N{n}_s{seed}", TRAIN, "fit", "--antennas", n, "--kind", "mps_physics", "--bond", 4,
                 "--seed", seed, "--checkpoint-dir", arrays, "--out", dest, "--device", "cuda:0", *small)
        return dest

    def qirl(self, n, seeds):
        arrays = self.arrays(n)
        failures = 0
        for seed in seeds:
            fit = self.fitted(n, seed, arrays)
            model_args = ["--checkpoint-dir", arrays, "--mps-proposer", fit / "mps.pt", "--mps-rankers", fit / "rankers.pt"]
            for jam, mus in eval_calls(QIRL, n, self.args.smoke):
                try:
                    self.evaluate(QIRL, n, seed, jam, mus, model_args)
                except (OSError, RuntimeError, ValueError) as exc:
                    self.status(f"POINT_FAILED {QIRL} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
                    failures += 1
            if n == 6:
                out = self.root / f"ablation_s{seed}"
                if (out / "composition.csv").is_file():
                    self.status(f"SKIP ablation s{seed}")
                else:
                    try:
                        self.run(f"ablation_s{seed}", ABLATION, "--checkpoint-dir", arrays, "--mps", fit / "mps.pt",
                                 "--critic", fit / "rankers.pt", "--seed", seed, "--out", out, "--device", "cuda:0",
                                 *(["--smoke"] if self.args.smoke else []))
                    except RuntimeError as exc:
                        self.status(f"POINT_FAILED ablation s{seed} {exc}")
                        failures += 1
        return failures

    def ppo(self, n, seed):
        run, used = self.checkpoint(PPO, n, seed)
        failures = 0
        for jam, mus in eval_calls(PPO, n, self.args.smoke):
            try:
                self.evaluate(PPO, n, seed, jam, mus, ["--ppo-run", run, "--ppo-checkpoint", used])
            except (OSError, RuntimeError, ValueError) as exc:
                self.status(f"POINT_FAILED {PPO} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
                failures += 1
        return failures

    def solver(self, method, n, seed, call):
        jam, mus = call
        try:
            self.evaluate(method, n, seed, jam, mus, [])
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            self.status(f"POINT_FAILED {method} N={n} s={seed} J={jam} mu={mus} {type(exc).__name__} {exc}")
            return 1

    def launch(self):
        if self.args.units:
            # --units "6:6,7:6": cap (N, seed) cu the, chia lai viec giua cac may
            units = [tuple(int(v) for v in u.split(":")) for u in self.args.units.split(",")]
        else:
            antennas = HOST_N[self.args.host][:1] if self.args.smoke else HOST_N[self.args.host]
            units = [(n, s) for n in antennas for s in self.args.seeds]
        antennas = tuple(dict.fromkeys(n for n, _ in units))
        seeds = tuple(dict.fromkeys(s for _, s in units))
        jobs = [(self.ppo, (n, s)) for n, s in units]                          # PPO lau nhat -> xep truoc
        jobs += [(self.qirl, (n, [s for m, s in units if m == n])) for n in antennas]
        jobs += [(self.solver, (m, n, s, call)) for m in SOLVERS for n, s in units
                 for call in eval_calls(m, n, self.args.smoke)]
        self.status(f"LAUNCH_PID={os.getpid()} HOST={self.args.host} N={antennas} SEEDS={seeds} "
                    f"TASKS={len(jobs)} SMOKE={self.args.smoke}")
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
    parser.add_argument("--host", required=True, help="ten may (ghi vao points); khong co --units thi phai thuoc HOST_N")
    parser.add_argument("--units", help='cap N:seed, vd "6:6,6:7,7:6"; ghi de HOST_N va --seeds')
    parser.add_argument("--arrays-dir", type=Path, help="thu muc chua arrays N<n> dung chung (khong prepare lai)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lanes", required=True, type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5])
    parser.add_argument("--smoke", action="store_true", help="N dau cua may, 2 episode, 4 slot, train rat ngan")
    args = parser.parse_args()
    args.beam = "wmmse"
    if not args.units and args.host not in HOST_N:
        parser.error("--host must be in HOST_N without --units")
    return Worker(args).launch()


if __name__ == "__main__":
    sys.exit(main())
