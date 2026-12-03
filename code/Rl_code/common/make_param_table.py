"""Bảng tham số và kết quả MONET theo seed, với CI t và kiểm định Welch."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.logger import read_csv, write_csv
    from common.qimarl_protocol import CONDITIONS, TEST_EPISODES, TEST_SEED, VALIDATION_SEED
else:
    from .logger import read_csv, write_csv
    from .qimarl_protocol import CONDITIONS, TEST_EPISODES, TEST_SEED, VALIDATION_SEED

MODELS = {
    "qppo_amplitude_mlp": "Hybrid",
    "lagppo": "MLP 256",
    "ppo_mlp_matched_amp": "MLP ghép tham số",
    "qppo_amplitude_all": "Hybrid 4 qubit, Z và mọi ZZ",
    "qppo_amplitude_6q": "Hybrid 6 qubit, ZZ vòng",
    "qppo_amplitude_6q_all": "Hybrid 6 qubit, Z và mọi ZZ",
    "qppo_amplitude_no_local": "Hybrid bỏ khối cục bộ",
}
CASE_LABELS = {
    "nominal": "Chuẩn",
    "unseen_pj": "Ngoài train: P_J = 35 dBm",
    "unseen_aod": "Ngoài train: sai số AoD lớn, AP biết cận",
    "fast_jam": "Ngoài train: jam_corr = 0.8",
}


def collect_runs(root: Path, split: str) -> dict:
    groups = defaultdict(dict)
    want_seed = TEST_SEED if split == "test" else VALIDATION_SEED
    for path in sorted(root.rglob("eval_sweep.csv")):
        metadata = None
        for row in read_csv(path):
            if (row.get("experiment") != "monet_fd" or row.get("qimarl_split") != split
                    or row.get("algo") not in MODELS or row.get("benchmark_id")
                    or row.get("is_smoke_test") in (True, "True")):
                continue
            n = int(row["N"])
            if n not in (6, 8) or row.get("p_max_dBm") != 30:
                continue
            if split == "test":
                case = row.get("x")
                if row.get("sweep") != "qimarl_conditions" or case not in CONDITIONS:
                    continue
            else:
                if row.get("sweep") != "p_max":
                    continue
                case = "nominal"
            if (row.get("channel_sampling") != "cpu" or row.get("eval_seed_base") != want_seed
                    or row.get("K") != 3 or row.get("eval_batch") != 50 or row.get("n_episodes") != TEST_EPISODES):
                raise ValueError(f"Bộ kênh hoặc giao thức đánh giá lệch chuẩn tại {path}")
            if metadata is None:
                metadata = json.loads(path.with_name("meta.json").read_text(encoding="utf-8-sig"))
            params = tuple(int(metadata[k]) for k in ("actor_params", "critic_params", "n_critics"))
            seed = int(row["seed"])
            pool = groups[n, case, row["algo"]]
            if seed in pool:
                raise ValueError(f"Trùng seed {seed} cho {n}/{case}/{row['algo']}: {path}")
            pool[seed] = {**row, "params": params, "source": row.get("source_run_id") or row["run_id"]}
    return groups


def collect_latency(root: Path | None, source_ids: set[str], profile: str | None) -> dict:
    samples = defaultdict(list)
    profiles = set()
    if root is None:
        return samples
    for path in sorted(root.rglob("summary.csv")):
        for row in read_csv(path):
            source = row.get("benchmark_source_run_id")
            if (source not in source_ids or not row.get("benchmark_id") or row.get("benchmark_batch") != 1
                    or row.get("p_max_dBm") != 30 or row.get("experiment") != "monet_fd"
                    or row.get("is_smoke_test") in (True, "True")):
                continue
            cohort = row.get("benchmark_profile")
            if profile is not None and cohort != profile:
                continue
            if not cohort or not row.get("benchmark_device"):
                raise ValueError(f"Thiếu profile hoặc thiết bị trong benchmark {path}")
            profiles.add((cohort, row["benchmark_device"]))
            samples[source].append((float(row["policy_time_ms"]), float(row["inference_time_ms"])))
    if len(profiles) > 1:
        raise ValueError("Benchmark batch 1 khác profile hoặc thiết bị; dùng --benchmark-profile để chọn một nhóm")
    return samples


def welch(values: list[float], reference: list[float]) -> float | None:
    if min(len(values), len(reference)) < 2:
        return None
    if statistics.variance(values) == statistics.variance(reference) == 0:
        return 1.0 if values[0] == reference[0] else 0.0
    return float(stats.ttest_ind(values, reference, equal_var=False).pvalue)


def make_table(groups: dict, latency: dict, split: str) -> list[dict]:
    cases = CONDITIONS if split == "test" else ("nominal",)
    rows = []
    for n, case in [(6, case) for case in cases] + [(8, "nominal")]:
        reference = [float(r["R_bar"]) for r in groups.get((n, case, "qppo_amplitude_mlp"), {}).values()]
        for algo, label in MODELS.items():
            found = groups.get((n, case, algo), {})
            runs = [found[k] for k in sorted(found)]
            values = [float(r["R_bar"]) for r in runs]
            count = len(values)
            mean = statistics.fmean(values) if count else None
            half = (float(stats.t.ppf(0.975, count - 1)) * statistics.stdev(values) / math.sqrt(count)
                    if count > 1 else None)
            p = welch(values, reference) if algo != "qppo_amplitude_mlp" else None
            params = {r["params"] for r in runs}
            if len(params) > 1:
                raise ValueError(f"Kích thước mạng thay đổi theo seed cho N={n}/{case}/{algo}")
            actor, critic, critics = next(iter(params), (None, None, None))
            # Benchmark nominal chỉ có nghĩa cho cùng checkpoint, cùng máy và batch 1.
            times = []
            if case == "nominal":
                for source in {r["source"] for r in runs}:
                    matches = latency.get(source)
                    if matches:
                        times.append(tuple(statistics.fmean(a) for a in zip(*matches)))
            rows.append({
                "split": split, "N": n, "condition": case, "algo": algo, "label": label,
                "n_seeds": count, "seeds": ",".join(map(str, sorted(found))), "actor_params": actor,
                "critic_params_each": critic, "n_critics": critics,
                "total_params": actor + critic * critics if actor is not None else None,
                "R_bar_mean": mean, "R_bar_ci95_half_width": half,
                "ci95_low": mean - half if half is not None else None,
                "ci95_high": mean + half if half is not None else None,
                "welch_p_vs_hybrid": p,
                "viol_rate_mean": statistics.fmean(float(r["viol_rate"]) for r in runs) if runs else None,
                "batch1_seeds": len(times),
                "actor_ms_slot_batch1": statistics.fmean(a[0] for a in times) if times else None,
                "ap_ms_slot_batch1": statistics.fmean(a[1] for a in times) if times else None,
                "run_ids": ",".join(r["run_id"] for r in runs),
                "source_run_ids": ",".join(r["source"] for r in runs),
            })
    return rows


def write_markdown(path: Path, rows: list[dict]) -> None:
    def fmt(value, digits: int = 4) -> str:
        return "—" if value is None else f"{value:.{digits}g}"

    lines = [
        f"# Bảng MONET kiểu QIMARL ({rows[0]['split']})",
        "",
        "| N | Điều kiện | Actor | Seed | Tham số actor | Tham số mỗi critic | R̄ ± CI 95% | p Welch | Vi phạm | Actor ms/slot | AP ms/slot |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ci = fmt(row["R_bar_mean"])
        if row["R_bar_ci95_half_width"] is not None:
            ci += f" ± {fmt(row['R_bar_ci95_half_width'])}"
        viol = row["viol_rate_mean"]
        lines.append(
            f"| {row['N']} | {CASE_LABELS[row['condition']]} | {row['label']} | {row['n_seeds']} | "
            f"{row['actor_params'] or '—'} | {row['critic_params_each'] or '—'} | {ci} | "
            f"{fmt(row['welch_p_vs_hybrid'])} | {'—' if viol is None else f'{viol:.2%}'} | "
            f"{fmt(row['actor_ms_slot_batch1'])} | {fmt(row['ap_ms_slot_batch1'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--timing-results", type=Path)
    parser.add_argument("--benchmark-profile")
    args = parser.parse_args()
    groups = collect_runs(args.results, args.split)
    if not groups:
        parser.error(f"Chưa có CSV {args.split} theo giao thức QIMARL dưới {args.results}")
    source_ids = {row["source"] for runs in groups.values() for row in runs.values()}
    latency = collect_latency(args.timing_results, source_ids, args.benchmark_profile)
    rows = make_table(groups, latency, args.split)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"param_table_{args.split}"
    write_csv(args.out_dir / f"{name}.csv", rows)
    write_markdown(args.out_dir / f"{name}.md", rows)


if __name__ == "__main__":
    main()
