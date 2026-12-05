"""Tổng hợp đường Pareto rate–độ trễ của PGA–WMMSE rút gọn so với Proposed (plan A).

Chỉ dùng thư viện chuẩn (chạy được trên máy code). Đầu vào là thư mục run `monet_pga_budget_*`
đã kéo về: `rate/<tag>/{summary,episodes}.csv` (GPU, 100 episode ghép cặp) và
`timing/<tag>/summary.csv` (CPU batch 1). Proposed: episodes Fourier + physics cùng seed base,
cùng AoD; thời gian lấy từ `timing/proposed_and_pga/summary.csv` của cùng run.

Ví dụ:
    python code/Rl_code/report_pga_pareto.py --run-dir <run> --proposed-episodes <episodes.csv> --out <dir>
"""
import argparse
import csv
import math
import random
from pathlib import Path


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def episode_map(rows, method, mu):
    out = {}
    for r in rows:
        if r["method"] == method and math.isclose(float(r["mu"]), mu):
            out[(int(r["seed"]), int(r["instance"]))] = float(r["mean_covert_sum_rate"])
    return out


def paired(first, second, draws=4000):
    if first.keys() != second.keys():
        raise ValueError("episodes differ")
    keys = sorted(first)
    diff = [first[k] - second[k] for k in keys]
    rng = random.Random(0)
    n = len(diff)
    boot = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return sum(diff) / n, boot[int(.025 * draws)], boot[int(.975 * draws) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--proposed-episodes", type=Path, required=True)
    ap.add_argument("--proposed-method", default="physics")
    ap.add_argument("--mu", type=float, default=.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    proposed = episode_map(read(args.proposed_episodes), args.proposed_method, args.mu)
    full_dir = args.run_dir / "rate" / "G10_s050_W8_H0"
    full = episode_map(read(full_dir / "episodes.csv"), "pga_wmmse", args.mu)
    timing_ref = {r["method"]: r for r in read(args.run_dir / "timing" / "proposed_and_pga" / "summary.csv")}

    rows = []
    p_rate = sum(proposed.values()) / len(proposed)
    pt = timing_ref[args.proposed_method]
    rows.append(dict(tag="Proposed", pga_iters="", pga_step="", wmmse_iters="", hold_slots="",
                     rate=p_rate, viol_rate="", ms_per_slot=float(pt["ms_per_slot"]), p95_ms=float(pt["p95_ms"]),
                     max_ms=float(pt.get("max_ms") or "nan"), delta_vs_proposed=0., ci_low="", ci_high="",
                     delta_vs_full_pga=paired(proposed, full)[0], proposed_dominates=""))
    for rate_dir in sorted((args.run_dir / "rate").iterdir()):
        tag = rate_dir.name
        summary = [r for r in read(rate_dir / "summary.csv") if r["method"] == "pga_budget"][0]
        eps = episode_map(read(rate_dir / "episodes.csv"), "pga_budget", args.mu)
        timing = [r for r in read(args.run_dir / "timing" / tag / "summary.csv") if r["method"] == "pga_budget"][0]
        d, lo, hi = paired(eps, proposed)
        rate, ms = float(summary["mean_covert_sum_rate"]), float(timing["ms_per_slot"])
        rows.append(dict(tag=tag, pga_iters=summary["pga_iters"], pga_step=summary["pga_step"],
                         wmmse_iters=summary["wmmse_iters"], hold_slots=summary["hold_slots"], rate=rate,
                         viol_rate=float(summary["viol_rate"]), ms_per_slot=ms, p95_ms=float(timing["p95_ms"]),
                         max_ms=float(timing["max_ms"]), delta_vs_proposed=d, ci_low=lo, ci_high=hi,
                         delta_vs_full_pga=paired(eps, full)[0],
                         # Proposed trội: rate không thấp hơn (CI của PGA − Proposed nằm dưới 0) và nhanh hơn
                         proposed_dominates=hi < 0 and float(pt["ms_per_slot"]) <= ms))
    with open(args.out / "pareto.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in sorted(rows, key=lambda r: r["ms_per_slot"]):
        print(f"{r['tag']:>16} rate={r['rate']:.4f} ms={r['ms_per_slot']:.2f} p95={r['p95_ms']:.2f} "
              f"d_vs_prop={r['delta_vs_proposed']:+.4f} [{r['ci_low'] if r['ci_low'] == '' else round(r['ci_low'], 4)}; "
              f"{r['ci_high'] if r['ci_high'] == '' else round(r['ci_high'], 4)}] dominated={r['proposed_dominates']}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # máy code thiếu matplotlib: chỉ xuất CSV
        print(f"Không vẽ hình: {exc}")
        return
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    pga = [r for r in rows if r["tag"] != "Proposed"]
    ax.scatter([r["ms_per_slot"] for r in pga], [r["rate"] for r in pga], marker="s", label="PGA–WMMSE (reduced budget)")
    ax.scatter([rows[0]["ms_per_slot"]], [rows[0]["rate"]], marker="*", s=160, label="Proposed")
    ax.set(xlabel="Decision latency per slot (ms, CPU)", ylabel="Covert sum rate (bit/s/Hz)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"rate_vs_latency.{ext}", dpi=300)


if __name__ == "__main__":
    main()
