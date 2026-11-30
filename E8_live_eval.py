from __future__ import annotations

"""Evaluate saved E8/Hung checkpoints and project baselines; plot covert violations and live latency.

Run from anywhere inside the project, e.g.:
  python E8_live_eval.py --search results --search results_v6_lite/results --device cuda
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml

LEARNED_TAGS = ("lagppo_ma", "hung_ppo_ma", "hung_td3_ma")
BASELINE_ALGOS = "pga,pga_hold,pga_oracle,fpa_wmmse,bsum_pda,gs_full"


def find_project_root(hint: str | None = None) -> Path:
    """Locate either a normal project root or a versioned root such as code_v11/."""
    starts: list[Path] = []
    if hint:
        starts.append(Path(hint).expanduser().resolve())
    starts.extend([Path.cwd().resolve(), Path(__file__).resolve().parent,
                   *Path.cwd().resolve().parents, *Path(__file__).resolve().parents])
    seen: set[Path] = set()
    for start in starts:
        if not start.exists():
            continue
        # Try this folder and its ancestors first.
        for candidate in (start, *start.parents):
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "code" / "Rl_code" / "evaluate.py").is_file():
                return candidate
        # The versioned layout stores a complete checkout in code_vN/code/.
        # Search descendants while skipping virtual environments and dependency trees.
        try:
            for current, dirs, files in os.walk(start):
                dirs[:] = [d for d in dirs if d.lower() not in
                           {"venv", ".venv", "site-packages", "node_modules", ".git"}]
                if "evaluate.py" not in files:
                    continue
                evaluator = Path(current) / "evaluate.py"
                if evaluator.parent.name == "Rl_code" and evaluator.parent.parent.name == "code":
                    candidate = evaluator.parents[2].resolve()
                    if ((candidate / "code" / "Rl_code" / "common" / "config_manager.py").is_file()
                            and (candidate / "code" / "base_line_code" / "run_all_baselines.py").is_file()):
                        return candidate
        except (OSError, PermissionError):
            pass
    raise FileNotFoundError(
        "Khong tim thay checkout co code/Rl_code/evaluate.py va code/base_line_code. "
        "Hay dung --project-root tro vao thu muc code_vN hoac thu muc project day du."
    )


def resolve_search_path(value: str, project_root: Path) -> Path:
    raw = Path(value).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    candidates = (project_root / raw, project_root.parent / raw, Path.cwd() / raw)
    return next((candidate.resolve() for candidate in candidates if candidate.exists()),
                (project_root / raw).resolve())


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_config(path: Path) -> dict[str, Any] | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def parse_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def discover_runs(root: Path, search_dirs: list[Path], out_dir: Path, seed: int) -> dict[str, Path]:
    """Find the newest complete default MA checkpoint for each requested learned method."""
    candidates: dict[str, list[tuple[tuple[int, str], Path]]] = {tag: [] for tag in LEARNED_TAGS}
    seen: set[Path] = set()
    for search in search_dirs:
        if not search.exists():
            continue
        summaries = search.rglob("summary.csv") if search.is_dir() else []
        for summary_path in summaries:
            run_dir = summary_path.parent.resolve()
            if run_dir in seen or out_dir == run_dir or out_dir in run_dir.parents:
                continue
            seen.add(run_dir)
            config_path = run_dir / "config.yaml"
            cfg = parse_config(config_path)
            rows = read_csv(summary_path)
            if not cfg or not rows:
                continue
            row = rows[0]
            if is_true(row.get("is_smoke_test")):
                continue
            if str(row.get("experiment") or cfg.get("experiment", "default")) != "default":
                continue
            try:
                n_ant = int(row.get("N") or cfg.get("system", {}).get("N", -1))
            except (TypeError, ValueError):
                n_ant = -1
            if n_ant != 6:
                continue
            mode = str(row.get("antenna_mode") or cfg.get("env", {}).get("antenna_mode", "ma")).lower()
            if mode != "ma":
                continue
            tag = str(row.get("algo_tag") or "")
            if tag not in candidates:
                continue
            try:
                run_seed = int(row.get("seed", cfg.get("seed", -1)))
            except (TypeError, ValueError):
                run_seed = -1
            if run_seed != seed:
                continue
            chosen_model = str(row.get("model_used") or "")
            model_path = run_dir / chosen_model if chosen_model else None
            if not model_path or not model_path.is_file():
                model_path = next((run_dir / name for name in
                                   ("best_model.pt", "best_model_unconstrained.pt", "last.pt")
                                   if (run_dir / name).is_file()), None)
            if model_path is None:
                continue
            # Prefer the newest saved run; the seed filter makes comparisons reproducible.
            run_id = str(row.get("run_id") or run_dir.name)
            candidates[tag].append(((run_seed, run_id), run_dir))
    found: dict[str, Path] = {}
    for tag, matches in candidates.items():
        if matches:
            matches.sort(key=lambda pair: pair[0][1])
            found[tag] = matches[-1][1]
    return found


def chosen_checkpoint(run_dir: Path) -> str:
    rows = read_csv(run_dir / "summary.csv")
    if rows:
        name = str(rows[0].get("model_used") or "")
        if name and (run_dir / name).is_file():
            return name
    for name in ("best_model.pt", "best_model_unconstrained.pt", "last.pt"):
        if (run_dir / name).is_file():
            return name
    raise FileNotFoundError(f"Khong co checkpoint trong {run_dir}")


def run_command(command: list[str], root: Path, env: dict[str, str]) -> float:
    print("\n>>", subprocess.list2cmdline(command), flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=root, env=env, check=True)
    return time.perf_counter() - start


def eval_saved_model(root: Path, source: Path, target: Path, model: str,
                     pmax: list[float], episodes: int, batch: int, warmup: int,
                     device: str | None) -> float:
    target.mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "meta.json", model):
        src = source / name
        if src.is_file():
            shutil.copy2(src, target / name)
    (target / "summary.csv").unlink(missing_ok=True)
    (target / "eval_sweep.csv").unlink(missing_ok=True)
    overrides = [
        "eval.final_sweeps=[p_max]",
        f"eval.n_eval_ep_final={episodes}",
        f"eval.eval_batch={batch}",
        f"eval.timing_warmup_ep={warmup}",
        "eval.rate_metric=covert",
        "power.p_max_eval_dBm=[" + ",".join(f"{x:g}" for x in pmax) + "]",
        f"power.summary_p_max_dBm={pmax[-1]:g}",
        f"runtime.results_root={target.parent.parent.as_posix()}",
    ]
    command = [sys.executable, str(root / "code" / "Rl_code" / "evaluate.py"), "--run", str(target), "--model", model,
               "--sweeps", "p_max", "--n_ep", str(episodes)]
    for value in overrides:
        command += ["--set", value]
    if device:
        command += ["--device", device]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return run_command(command, root, env)


def run_baselines(root: Path, output: Path, algos: str, pmax: list[float], episodes: int,
                  batch: int, warmup: int, device: str | None) -> float:
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(root / "code" / "Rl_code" / "run_experiments.py"), "--only", algos,
               "--experiments", "default", "--seeds", "0", "--parallel", "1",
               "--results", str(output), "--no_plot", "--force"]
    overrides = [
        f"eval.n_eval_ep_final={episodes}", "eval.final_sweeps=[p_max]",
        f"eval.eval_batch={batch}", f"eval.timing_warmup_ep={warmup}", "eval.rate_metric=covert",
        "power.p_max_eval_dBm=[" + ",".join(f"{x:g}" for x in pmax) + "]",
        f"power.summary_p_max_dBm={pmax[-1]:g}",
    ]
    for value in overrides:
        command += ["--set", value]
    if device:
        command += ["--device", device]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return run_command(command, root, env)


def collect_sweeps(base: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not base.exists():
        return rows
    for path in base.rglob("eval_sweep.csv"):
        for row in read_csv(path):
            if not str(row.get("sweep", "")).startswith("p_max"):
                continue
            rows.append({
                "algo_tag": row.get("algo_tag") or row.get("algo") or path.parent.name,
                "p_max_dBm": parse_float(row.get("p_max_dBm")),
                "R_bar": parse_float(row.get("R_bar")),
                "viol_rate": parse_float(row.get("viol_rate")),
                "dep_mean": parse_float(row.get("dep_mean")),
                "inference_time_ms": parse_float(row.get("inference_time_ms")),
                "eval_time_s": parse_float(row.get("eval_time_s")),
                "run_id": row.get("run_id", path.parent.name),
            })
    return rows


def make_plots(accuracy_rows: list[dict[str, Any]], timing_rows: list[dict[str, Any]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tags = sorted({str(row["algo_tag"]) for row in accuracy_rows if row["algo_tag"]})
    fig, ax = plt.subplots(figsize=(10, 6))
    for tag in tags:
        values = [r for r in accuracy_rows if r["algo_tag"] == tag and
                  r["p_max_dBm"] == r["p_max_dBm"] and r["viol_rate"] == r["viol_rate"]]
        values.sort(key=lambda r: r["p_max_dBm"])
        if values:
            ax.plot([r["p_max_dBm"] for r in values],
                    [100.0 * r["viol_rate"] for r in values], marker="o", linewidth=2, label=tag)
    ax.set_xlabel("Maximum transmit power p_max (dBm)")
    ax.set_ylabel("Covert-threshold violation rate (%)")
    ax.set_title("Fraction of evaluated slots with true leakage above p_th")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "covert_violation_rate.png", dpi=300)
    fig.savefig(out / "covert_violation_rate.pdf")
    plt.close(fig)

    per_tag: dict[str, list[float]] = {}
    for row in timing_rows:
        ms = row["inference_time_ms"]
        if row["algo_tag"] and ms == ms:
            per_tag.setdefault(str(row["algo_tag"]), []).append(ms)
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(per_tag)), 5.5))
    names = sorted(per_tag)
    means = [sum(per_tag[name]) / len(per_tag[name]) for name in names]
    ax.bar(names, means, color="#6c9bd2")
    ax.set_ylabel("Decision latency (ms/slot, batch=1)")
    ax.set_title("Measured inference and model-based optimization time")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out / "decision_latency_ms_per_slot.png", dpi=300)
    fig.savefig(out / "decision_latency_ms_per_slot.pdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", default=None,
                        help="Project checkout root; supports code_vN roots, e.g. D:\\moveable_atena\\code_v11")
    parser.add_argument("--search", action="append", default=None,
                        help="Folder(s) containing trained runs; relative paths resolve from project/version root")
    parser.add_argument("--out", default="results_live_eval", help="Output directory")
    parser.add_argument("--seed", type=int, default=0, help="Learned model seed to auto-select")
    parser.add_argument("--pmax", type=float, nargs="+", default=[0, 5, 10, 15, 20, 25, 30])
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per p_max for violation chart")
    parser.add_argument("--batch", type=int, default=50, help="Vectorized batch for rate/violation evaluation")
    parser.add_argument("--time-episodes", type=int, default=20,
                        help="Single-instance episodes for latency measurement at max p_max")
    parser.add_argument("--warmup-episodes", type=int, default=1,
                        help="Warmup episodes excluded from latency measurement")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--baseline-algos", default=BASELINE_ALGOS,
                        help="Comma-separated non-learned baseline registry names; empty disables them")
    parser.add_argument("--skip-learned", action="store_true")
    args = parser.parse_args()
    if not args.pmax or args.episodes < 1 or args.time_episodes < 1 or args.batch < 1:
        parser.error("pmax, episodes, time-episodes, and batch must be positive")

    root = find_project_root(args.project_root)
    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = root / out
    out = out.resolve()
    searches = [resolve_search_path(p, root) for p in args.search] if args.search else [root]
    print(f"Project: {root}\nSearch folders: {', '.join(map(str, searches))}\nOutput: {out}")
    out.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()
    wall_by_tag: dict[str, float] = {}

    # E8 and trained RL baselines: discover config/checkpoint, then evaluate a copied run.
    accuracy_dir = out / "accuracy"
    timing_dir = out / "timing"
    if not args.skip_learned:
        found = discover_runs(root, searches, out, args.seed)
        for tag in LEARNED_TAGS:
            source = found.get(tag)
            if source is None:
                print(f"[skip] Khong tim thay run default MA seed={args.seed} co checkpoint cho {tag}.")
                continue
            model = chosen_checkpoint(source)
            print(f"\n[{tag}] Dung setup: {source} | checkpoint: {model}", flush=True)
            eval_target = accuracy_dir / tag / source.name
            wall_by_tag[tag] = eval_saved_model(root, source, eval_target, model,
                                                args.pmax, args.episodes, args.batch, 0, args.device)
            time_target = timing_dir / tag / source.name
            wall_by_tag[tag] += eval_saved_model(root, source, time_target, model,
                                                 [max(args.pmax)], args.time_episodes, 1,
                                                 args.warmup_episodes, args.device)

    # Deterministic / non-learned baselines use the project's canonical configs and shared environment.
    if args.baseline_algos.strip():
        print("\n[baseline] Chay cac baseline khong hoc theo config va env chung trong code/base_line_code.")
        wall_by_tag["baselines_accuracy"] = run_baselines(
            root, accuracy_dir / "baselines", args.baseline_algos, args.pmax,
            args.episodes, args.batch, 0, args.device)
        wall_by_tag["baselines_timing"] = run_baselines(
            root, timing_dir / "baselines", args.baseline_algos, [max(args.pmax)],
            args.time_episodes, 1, args.warmup_episodes, args.device)

    accuracy_rows = collect_sweeps(accuracy_dir)
    timing_rows = collect_sweeps(timing_dir)
    write_csv(out / "comparison_accuracy.csv", accuracy_rows)
    write_csv(out / "comparison_latency.csv", timing_rows)
    make_plots(accuracy_rows, timing_rows, out / "figures")

    # Merge violation at max power with single-instance latency for a concise terminal report.
    pmax_max = max(args.pmax)
    print("\nKET QUA DO THUC TE (khong bao gom thoi gian train)")
    print(f"p_max latency = {pmax_max:g} dBm | timing batch=1 | {args.time_episodes} episode(s)"
          f" + {args.warmup_episodes} warmup episode(s)")
    print(f"{'Model/baseline':24s} {'Violation @ max (%)':>21s} {'Latency (ms/slot)':>20s} {'Eval wall (s)':>15s}")
    print("-" * 84)
    all_tags = sorted({str(r["algo_tag"]) for r in accuracy_rows + timing_rows if r["algo_tag"]})
    for tag in all_tags:
        vrows = [r for r in accuracy_rows if r["algo_tag"] == tag and r["p_max_dBm"] == pmax_max]
        trows = [r for r in timing_rows if r["algo_tag"] == tag and r["p_max_dBm"] == pmax_max]
        viol = (sum(r["viol_rate"] for r in vrows) / len(vrows) * 100) if vrows else float("nan")
        latency = (sum(r["inference_time_ms"] for r in trows) / len(trows)) if trows else float("nan")
        wall = (sum(r["eval_time_s"] for r in trows) if trows else float("nan"))
        print(f"{tag:24s} {viol:21.4f} {latency:20.3f} {wall:15.1f}")
    print(f"\nTotal wall time for this evaluation run: {time.perf_counter()-total_start:.1f} s")
    print(f"Violation-rate plot: {out / 'figures' / 'covert_violation_rate.png'}")
    print(f"Latency plot:        {out / 'figures' / 'decision_latency_ms_per_slot.png'}")
    print(f"CSV files:           {out / 'comparison_accuracy.csv'} ; {out / 'comparison_latency.csv'}")
    if not accuracy_rows:
        print("[warning] Chua co ket qua accuracy. Hay kiem tra checkpoint va baseline logs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
