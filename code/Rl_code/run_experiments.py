"""Chạy TOÀN BỘ kế hoạch thí nghiệm (07_experiment_plan.md): thuật toán × kịch bản × MA/FPA × seed.

    python code/Rl_code/run_experiments.py --dry_run                         # in danh sách lệnh
    python code/Rl_code/run_experiments.py --smoke_test                      # chạy thử MỌI job thật ngắn
    python code/Rl_code/run_experiments.py --parallel 3                      # chạy thật, 3 job song song
    python code/Rl_code/run_experiments.py --only lagppo,hung_ppo --experiments default --seeds 0 1 2
    python code/Rl_code/run_experiments.py --stage default                   # chỉ kịch bản default (chạy trước)

- Bỏ qua job đã xong (có summary.csv không phải smoke test, cùng algo_tag/experiment/seed) -> chạy lại
  lệnh này sau khi bị ngắt là tiếp tục được.
- Baseline không học (FPA-WMMSE, PGA, PGA-hold, PGA-oracle, BSUM-PDA) tất định -> chỉ seed 0.
- PGA vs PGA-hold: chạy cả hai ở 'default'; sau đó (select_pga) chỉ giữ bản thắng cho kịch bản khác.
- Log mỗi job: <results>/logs/<job>.log. Cuối cùng gọi plotter --compare.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.experiments import LEARNED_EXPERIMENTS  # noqa: E402
from common.logger import read_csv, write_csv  # noqa: E402
from common.paths import PROJECT_ROOT, resolve_path  # noqa: E402

RL = "code/Rl_code"
BL = "code/base_line_code"
EVAL_EXPS = list(LEARNED_EXPERIMENTS)          # baseline không học: đánh giá ở cùng các kịch bản

ALGOS: dict[str, dict] = {
    # ---- thuật toán đề xuất
    "lagppo": dict(script=f"{RL}/train.py", config=f"{RL}/configs/default.yaml",
                   modes=["ma", "fpa"], learned=True, exps=LEARNED_EXPERIMENTS),
    # ---- baseline có học (mô hình Hung, train lại)
    "hung_ppo": dict(script=f"{BL}/hung_ppo/run.py", config=f"{BL}/configs/hung_ppo.yaml",
                     modes=["ma", "fpa"], learned=True, exps=LEARNED_EXPERIMENTS),
    "hung_td3": dict(script=f"{BL}/hung_td3/train.py", config=f"{BL}/configs/hung_td3.yaml",
                     modes=["ma", "fpa"], learned=True, exps=LEARNED_EXPERIMENTS),
    # ---- ablation (chỉ MA, chỉ default)
    **{a: dict(script=f"{RL}/train.py", config=f"{RL}/configs/{a}.yaml", modes=["ma"], learned=True,
               exps=["default"]) for a in ("abl_no_rescale", "abl_no_margin", "abl_mmse", "abl_full_action")},
    # ---- baseline không học
    "fpa_wmmse": dict(script=f"{BL}/fpa_wmmse/run.py", config=f"{BL}/configs/fpa_wmmse.yaml",
                      modes=["fpa"], learned=False, exps=EVAL_EXPS),
    "pga": dict(script=f"{BL}/pga/run.py", config=f"{BL}/configs/pga.yaml",
                modes=["ma"], learned=False, exps=EVAL_EXPS, pga_variant="every_slot"),
    "pga_hold": dict(script=f"{BL}/pga/run.py", config=f"{BL}/configs/pga_hold.yaml",
                     modes=["ma"], learned=False, exps=EVAL_EXPS, pga_variant="hold"),
    "pga_oracle": dict(script=f"{BL}/pga_oracle/run.py", config=f"{BL}/configs/pga_oracle.yaml",
                       modes=["ma"], learned=False, exps=EVAL_EXPS),
    # cận tham chiếu thật (2026-12-01): PGA + WMMSE trên kênh thật (cùng beamformer với gs_full)
    "pga_oracle_wmmse": dict(script=f"{BL}/pga_oracle/run.py", config=f"{BL}/configs/pga_oracle_wmmse.yaml",
                             modes=["ma"], learned=False, exps=EVAL_EXPS),
    "pga_oracle_best": dict(script=f"{BL}/pga_oracle/run.py", config=f"{BL}/configs/pga_oracle_best.yaml",
                            modes=["ma"], learned=False, exps=EVAL_EXPS),
    # ablation không RL: vòng trong của agent (PGA + WMMSE + chi) với beta = 1, margin 0 (2026-11-07)
    "gs_full": dict(script=f"{BL}/gs_full/run.py", config=f"{BL}/configs/gs_full.yaml",
                    modes=["ma"], learned=False, exps=EVAL_EXPS),
    "bsum_pda": dict(script=f"{BL}/bsum_pda/run.py", config=f"{BL}/configs/bsum_pda.yaml",
                     modes=["ma", "fpa"], learned=False, exps=EVAL_EXPS + ["mao_repro"]),
}


def done_runs(results: Path) -> set[tuple]:
    out = set()
    for f in results.glob("*/*/summary.csv"):
        for r in read_csv(f):
            if r.get("is_smoke_test") in (True, "True"):
                continue
            out.add((r.get("algo_tag"), r.get("experiment"), int(r.get("seed", 0))))
    return out


def pga_choice(results: Path) -> str | None:
    """Đọc results/baseline_selection.csv (do select_pga tạo)."""
    rows = read_csv(results / "baseline_selection.csv")
    return rows[0]["chosen_mode"] if rows else None


def select_pga(results: Path) -> str | None:
    """So PGA vs PGA-hold ở kịch bản default (p_max = summary), giữ bản R_bar cao hơn."""
    best = {}
    for f in results.glob("*/*/summary.csv"):
        for r in read_csv(f):
            if r.get("is_smoke_test") in (True, "True") or r.get("experiment") != "default":
                continue
            if r.get("algo") in ("pga", "pga_hold"):
                best[r["algo"]] = float(r["R_bar"])
    if len(best) < 2:
        return None
    chosen = "every_slot" if best["pga"] >= best["pga_hold"] else "hold"
    write_csv(results / "baseline_selection.csv",
              [{"pga_R_bar": best["pga"], "pga_hold_R_bar": best["pga_hold"], "chosen_mode": chosen,
                "chosen_algo": "pga" if chosen == "every_slot" else "pga_hold"}])
    safe_print(f"[select_pga] PGA={best['pga']:.4f}, PGA-hold={best['pga_hold']:.4f} -> giữ {chosen}")
    return chosen


def build_jobs(args, results: Path) -> list[dict]:
    only = set(args.only.split(",")) if args.only else None
    exps_filter = set(args.experiments.split(",")) if args.experiments else None
    modes_filter = set(args.modes.split(",")) if args.modes else None
    done = set() if args.force else done_runs(results)
    choice = pga_choice(results)
    jobs = []
    for algo, spec in ALGOS.items():
        if only and algo not in only:
            continue
        for exp in spec["exps"]:
            if exps_filter and exp not in exps_filter:
                continue
            # PGA-oracle chạy SAU khi đã chọn PGA / PGA-hold (để dùng đúng chế độ thắng)
            if args.stage == "default" and (exp != "default" or algo == "pga_oracle"):
                continue
            if args.stage == "rest" and exp == "default" and algo != "pga_oracle":
                continue
            # PGA: ngoài default chỉ chạy bản đã chọn (nếu đã chọn)
            if "pga_variant" in spec and exp != "default" and choice and spec["pga_variant"] != choice:
                continue
            for mode in spec["modes"]:
                if modes_filter and mode not in modes_filter:
                    continue
                seeds = args.seeds if spec["learned"] else [0]
                for s in seeds:
                    tag = f"{algo}_{mode}"
                    if (tag, exp, int(s)) in done and not args.smoke_test:
                        continue
                    cmd = [sys.executable, spec["script"], "--config", spec["config"], "--seed", str(s),
                           "--experiment", exp, "--antenna_mode", mode]
                    if algo == "pga_oracle" and choice:
                        cmd += ["--set", f"pga.mode={choice}"]
                    if args.device:
                        cmd += ["--device", args.device]
                    if args.smoke_test:
                        cmd += ["--smoke_test"]
                    cmd += ["--set", f"runtime.results_root={args.results}"]
                    for o in args.set or []:
                        cmd += ["--set", o]
                    jobs.append({"name": f"{tag}__{exp}__seed{s}", "cmd": cmd, "learned": spec["learned"],
                                 "exp": exp})
    # kịch bản default chạy trước (để chọn PGA và kiểm tra hội tụ sớm)
    jobs.sort(key=lambda j: (j["exp"] != "default", not j["learned"]))
    return jobs


def run_job(job: dict, log_dir: Path) -> tuple[str, int, float]:
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_dir / f"{job['name']}.log", "w", encoding="utf-8") as f:
        f.write(" ".join(job["cmd"]) + "\n\n")
        f.flush()
        p = subprocess.run(job["cmd"], cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    return job["name"], p.returncode, time.time() - t0


def main() -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", type=str, default=None, help="vd lagppo,hung_ppo,bsum_pda")
    ap.add_argument("--experiments", type=str, default=None, help="vd default,N4,N8")
    ap.add_argument("--modes", type=str, default=None, help="ma,fpa")
    ap.add_argument("--stage", choices=["all", "default", "rest"], default="all")
    ap.add_argument("--parallel", type=int, default=1, help="số job chạy song song (cùng GPU)")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--results", type=str, default=None, help="mặc định results (smoke: results_smoke)")
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--force", action="store_true", help="chạy lại cả job đã xong")
    ap.add_argument("--set", action="append", default=[], help="override thêm cho mọi job")
    ap.add_argument("--no_plot", action="store_true")
    args = ap.parse_args()
    if args.results is None:
        args.results = "results_smoke" if args.smoke_test else "results"
    results = resolve_path(args.results)

    def execute(jobs: list[dict]) -> list[tuple]:
        if args.dry_run:
            for j in jobs:
                safe_print(" ".join(j["cmd"]))
            return []
        out = []
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
            futs = {ex.submit(run_job, j, results / "logs"): j for j in jobs}
            for k, fu in enumerate(as_completed(futs), 1):
                name, rc, dt = fu.result()
                status = "OK " if rc == 0 else f"LỖI({rc})"
                safe_print(f"[{k}/{len(jobs)}] {status} {name}  ({dt / 60:.1f} phút)  log: "
                           f"{results / 'logs' / (name + '.log')}")
                out.append((name, rc))
        return out

    # Giai đoạn 1: kịch bản default (gồm PGA vs PGA-hold) -> chọn PGA
    stage_default = args.stage in ("all", "default")
    all_res = []
    if stage_default:
        args_stage = argparse.Namespace(**{**vars(args), "stage": "default"})
        jobs = build_jobs(args_stage, results)
        safe_print(f"== Giai đoạn default: {len(jobs)} job")
        all_res += execute(jobs)
        if not args.dry_run:
            select_pga(results)
    if args.stage in ("all", "rest"):
        args_stage = argparse.Namespace(**{**vars(args), "stage": "rest"})
        jobs = build_jobs(args_stage, results)
        safe_print(f"== Giai đoạn còn lại: {len(jobs)} job")
        all_res += execute(jobs)

    if not args.dry_run:
        bad = [n for n, rc in all_res if rc != 0]
        safe_print(f"Xong: {len(all_res) - len(bad)} OK, {len(bad)} lỗi" + (f": {bad}" if bad else ""))
        if not args.no_plot:
            cmd = [sys.executable, f"{RL}/common/plotter.py", "--compare", "--results", str(results)]
            if args.smoke_test:
                cmd.append("--include_smoke")
            subprocess.run(cmd, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
