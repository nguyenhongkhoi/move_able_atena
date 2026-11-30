"""Train Hung-PPO and Hung-TD3 variants with robust chi rescaling for 3 seeds.

Run from the project root:
    python run_hung_robust_3seeds.py

The script uses the existing baseline trainers/configs. It overrides only
env.interface_overrides.rescale=true, preserving the Hung observation, action,
beamforming, and reward definitions. Jobs run sequentially so their live logs
remain readable in the terminal. Per-seed and mean/population-std results are
printed and written to the output folder.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
ALGORITHMS = {
    "hung_ppo": {
        "script": Path("code/base_line_code/hung_ppo/run.py"),
        "config": Path("code/base_line_code/configs/hung_ppo.yaml"),
    },
    "hung_td3": {
        "script": Path("code/base_line_code/hung_td3/train.py"),
        "config": Path("code/base_line_code/configs/hung_td3.yaml"),
    },
}
METRICS = (
    ("R_bar", "R_bar"),
    ("viol_rate", "viol_rate"),
    ("dep_min", "dep_min"),
    ("chi_mean", "chi_mean"),
    ("inference_time_ms", "inference_time_ms"),
)


def is_project_root(path: Path) -> bool:
    """Recognize a full project checkout containing both RL and baseline code."""
    return (
        (path / "code/Rl_code/train.py").is_file()
        and (path / "code/base_line_code/hung_ppo/run.py").is_file()
        and (path / "code/base_line_code/hung_td3/train.py").is_file()
    )


def find_project_root(hint: str | None = None) -> Path | None:
    """Find project checkout from an explicit path or nearby folders.

    Supports launching the extracted runner from a sibling directory, where
    the actual checkout may be nested under a folder such as ``code_v11``.
    """
    starts: list[Path] = []
    if hint:
        starts.append(Path(hint).expanduser().resolve())
    starts.extend((Path.cwd().resolve(), SCRIPT_DIR))
    starts = list(dict.fromkeys(path for path in starts if path.exists()))

    # First inspect each starting folder and its parents (common layout).
    seen: set[Path] = set()
    for start in starts:
        for candidate in (start, *start.parents):
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if is_project_root(candidate):
                return candidate

    # Then scan the nearby trees for a versioned checkout, e.g. ./code_v11.
    # Restrict this search to the supplied/current/script locations and prune
    # dependency and VCS folders so it stays bounded.
    walk_roots: list[Path] = []
    for start in starts:
        # Include nearby parents to find a checkout that is a sibling of the
        # extracted runner folder (the common Windows unzip layout).
        walk_roots.extend((start, *start.parents[:3]))
    walked: set[Path] = set()
    for start in walk_roots:
        if start in walked:
            continue
        walked.add(start)
        for current, dirs, _files in os.walk(start):
            dirs[:] = [name for name in dirs if name.lower() not in {
                ".git", "venv", ".venv", "site-packages", "node_modules", "__pycache__",
            }]
            folder = Path(current)
            if folder.name.lower() == "rl_code" and folder.parent.name.lower() == "code":
                candidate = folder.parent.parent.resolve()
                if is_project_root(candidate):
                    return candidate
    return None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summary_files(results_dir: Path) -> set[Path]:
    return {p.resolve() for p in results_dir.glob("*/*/summary.csv")}


def find_new_summary(results_dir: Path, before: set[Path], algo: str, seed: int) -> tuple[Path, dict[str, str]]:
    expected_tag = f"{algo}_ma"
    matches: list[tuple[float, Path, dict[str, str]]] = []
    for path in summary_files(results_dir) - before:
        rows = read_csv(path)
        for row in rows:
            try:
                row_seed = int(float(row.get("seed", "-1")))
            except (TypeError, ValueError):
                continue
            if row_seed != seed or row.get("algo_tag") != expected_tag:
                continue
            matches.append((path.stat().st_mtime, path, row))
    if not matches:
        raise FileNotFoundError(
            f"Không tìm thấy summary.csv mới cho {expected_tag}, seed={seed} "
            f"trong {results_dir}. Kiểm tra log của trainer ở phía trên."
        )
    _, path, row = max(matches, key=lambda item: item[0])
    return path, row


def as_float(row: dict[str, Any], name: str) -> float | None:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def mean_std(values: list[float]) -> tuple[float, float]:
    """Return arithmetic mean and population std across the requested seeds."""
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    return mean, std


def write_aggregate(path: Path, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for algo in ALGORITHMS:
        rows = [r for r in runs if r["algorithm"] == algo]
        if not rows:
            continue
        result: dict[str, Any] = {
            "algorithm": algo,
            "variant": "Hung + robust chi rescaling",
            "n_seeds": len(rows),
            "seeds": ",".join(str(r["seed"]) for r in rows),
        }
        for label, key in METRICS:
            vals = [r[key] for r in rows if r.get(key) is not None]
            if vals:
                result[f"{label}_mean"] = mean_std(vals)[0]
                result[f"{label}_std"] = mean_std(vals)[1]
            else:
                result[f"{label}_mean"] = ""
                result[f"{label}_std"] = ""
        output.append(result)

    path.parent.mkdir(parents=True, exist_ok=True)
    if output:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
    return output


def write_seed_results(path: Path, runs: list[dict[str, Any]]) -> None:
    """Save raw metrics and run locations for each successfully completed seed."""
    fields = ["algorithm", "seed", "run_id", "R_bar", "viol_rate", "dep_min",
              "chi_mean", "inference_time_ms", "elapsed_s", "run_dir"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)


def print_summary(runs: list[dict[str, Any]], aggregate: list[dict[str, Any]], failed: list[str]) -> None:
    print("\n" + "=" * 92)
    print("KẾT QUẢ HUNG-PPO / HUNG-TD3 CÓ ROBUST RESCALING (chi)")
    print("Mean và population std qua các seed chạy thành công")
    print("=" * 92)
    print(f"{'Thuật toán':<13} {'Seed':>4} {'R_bar':>12} {'Vi phạm':>12} {'DEP min':>12} {'chi':>10} {'ms/slot':>12}")
    for row in runs:
        show = lambda key, digits=4: "N/A" if row.get(key) is None else f"{row[key]:.{digits}f}"
        print(f"{row['algorithm']:<13} {row['seed']:>4} {show('R_bar'):>12} "
              f"{show('viol_rate'):>12} {show('dep_min'):>12} {show('chi_mean'):>10} "
              f"{show('inference_time_ms', 3):>12}")
    print("-" * 92)
    for row in aggregate:
        def fmt(metric: str, digits: int = 4) -> str:
            mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
            if mean == "" or mean is None:
                return "N/A"
            return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"

        print(f"{row['algorithm']:<13} n={row['n_seeds']} | "
              f"R_bar {fmt('R_bar')} | violation {fmt('viol_rate')} | "
              f"DEP min {fmt('dep_min')} | chi {fmt('chi_mean')} | "
              f"ms/slot {fmt('inference_time_ms', 3)}")
    if failed:
        print("\nCác lượt chạy lỗi:")
        for item in failed:
            print(f"  - {item}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                        help="Mặc định chạy đúng 3 seed: 0 1 2")
    parser.add_argument("--algorithms", nargs="+", choices=tuple(ALGORITHMS),
                        default=list(ALGORITHMS), help="Mặc định chạy cả Hung-PPO và Hung-TD3")
    parser.add_argument("--results", default="results_hung_robust",
                        help="Thư mục kết quả riêng (mặc định: results_hung_robust)")
    parser.add_argument("--project-root", default=None,
                        help="Đường dẫn checkout project nếu không tự tìm thấy")
    parser.add_argument("--device", default=None, help="auto/cpu/cuda hoặc cuda:0")
    parser.add_argument("--extra-set", action="append", default=[], metavar="KEY=VALUE",
                        help="Thêm override config, có thể truyền nhiều lần")
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Danh sách seed không được có phần tử trùng.")
    project_root = find_project_root(args.project_root)
    if project_root is None:
        parser.error(
            "Không tìm thấy project checkout (cần code/Rl_code và code/base_line_code). "
            "Đặt thư mục code cạnh thư mục script hoặc truyền --project-root <đường_dẫn_project>."
        )
    for name, spec in ALGORITHMS.items():
        if not (project_root / spec["script"]).is_file() or not (project_root / spec["config"]).is_file():
            parser.error(f"Thiếu trainer/config cho {name} trong checkout: {project_root}")
    print(f"Project checkout: {project_root}", flush=True)

    results_dir = Path(args.results).expanduser()
    if not results_dir.is_absolute():
        results_dir = (project_root / results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    failed: list[str] = []
    total = len(args.algorithms) * len(args.seeds)
    job_no = 0

    for algo in args.algorithms:
        spec = ALGORITHMS[algo]
        for seed in args.seeds:
            job_no += 1
            before = summary_files(results_dir)
            command = [
                sys.executable,
                str(project_root / spec["script"]),
                "--config", str(project_root / spec["config"]),
                "--seed", str(seed),
                "--experiment", "default",
                "--antenna_mode", "ma",
                "--set", "env.interface_overrides.rescale=true",
                "--set", f"runtime.results_root={results_dir.as_posix()}",
            ]
            if args.device:
                command.extend(["--device", args.device])
            for override in args.extra_set:
                command.extend(["--set", override])

            print(f"\n[{job_no}/{total}] {algo} | seed={seed} | robust chi rescaling bật", flush=True)
            print(">> " + subprocess.list2cmdline(command), flush=True)
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command,
                    cwd=project_root,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    check=False,
                )
                if completed.returncode != 0:
                    raise RuntimeError(f"trainer thoát với mã {completed.returncode}")
                summary_path, summary = find_new_summary(results_dir, before, algo, seed)
                record: dict[str, Any] = {
                    "algorithm": algo,
                    "seed": seed,
                    "run_id": summary.get("run_id", summary_path.parent.name),
                    "run_dir": str(summary_path.parent),
                    "elapsed_s": time.perf_counter() - started,
                }
                for _, key in METRICS:
                    record[key] = as_float(summary, key)
                runs.append(record)
                print(f"[xong] {algo} seed={seed} | R_bar={record['R_bar']} | "
                      f"viol_rate={record['viol_rate']} | summary: {summary_path}", flush=True)
            except Exception as exc:  # continue remaining seeds to report a useful partial aggregate
                message = f"{algo} seed={seed}: {exc}"
                failed.append(message)
                print(f"[LỖI] {message}", flush=True)

    write_seed_results(results_dir / "seed_results.csv", runs)
    aggregate = write_aggregate(results_dir / "aggregate_mean_std.csv", runs)
    print_summary(runs, aggregate, failed)
    print(f"\nCSV từng run: {results_dir}")
    print(f"CSV từng seed: {results_dir / 'seed_results.csv'}")
    print(f"CSV mean/std: {results_dir / 'aggregate_mean_std.csv'}")

    expected = len(args.algorithms) * len(args.seeds)
    return 1 if failed or len(runs) != expected else 0


if __name__ == "__main__":
    raise SystemExit(main())
