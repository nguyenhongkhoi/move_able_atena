"""Extend the frozen virtual-AoD table with the matched MLP evaluation."""

import argparse
import csv
from pathlib import Path


GRID = (0., .05, .10, .15, .20)
PROTOCOL = ("episodes", "slots", "seed_base", "batch", "N", "K", "p_max_dBm", "P_J_dBm")
REFERENCES = ("physics", "pga_wmmse")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def render(args):
    reference = {(r["method"], float(r["mu"])): r for r in rows(args.reference / "summary.csv")
                 if r["method"] in REFERENCES}
    added = {} if args.mlp is None else {float(r["mu"]): r for r in rows(args.mlp / "summary.csv")}
    timings = {} if args.timing is None else {
        r["method"]: float(r["ms_per_slot"]) for r in rows(args.timing / "summary.csv")
    }
    if args.mlp is not None and (set(added) != set(GRID) or set(timings) != {"mlp_physics", *REFERENCES}):
        raise ValueError("Incomplete ablation grid or timing")

    if added:
        from evaluate_virtual_aod import paired_row

        histories = {}
        for path in (args.reference, args.mlp):
            for row in rows(path / "episodes.csv"):
                history = histories.setdefault((row["method"], float(row["mu"])), {})
                key = int(row["seed"]), int(row["instance"])
                if key in history:
                    raise ValueError("Duplicate episode row")
                history[key] = float(row["mean_covert_sum_rate"])
        pairs = [paired_row(histories, "mlp_physics", mu, method, mu)
                 for mu in GRID for method in REFERENCES]
        if any(p["episodes"] != int(added[p["mu"]]["episodes"]) for p in pairs):
            raise ValueError("Wrong number of paired episodes")
    else:
        pairs = []

    lines = ["# Ablation Fourier → MLP", "",
             f"[CSV] Bảng gốc `{args.reference_run}`. Ablation `{args.run_id}`.",
             "Covert sum rate của ba user theo slot, lấy trung bình trên 100 episode × 150 slot.",
             "N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot.", "",
             "| Virtual AoD μ | Fourier + physics | MLP + physics | PGA–WMMSE | Fourier − PGA | MLP − Fourier | "
             "ms/slot (Fourier / MLP / PGA) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    table = []
    for mu in GRID:
        fourier, pga = (reference[method, mu] for method in REFERENCES)
        mlp = added.get(mu)
        if mlp and (mlp["method"] != "mlp_physics"
                    or any(mlp[key] != fourier[key] or mlp[key] != pga[key] for key in PROTOCOL)):
            raise ValueError(f"Evaluation protocol differs at mu={mu}")
        a, b = (float(r["mean_covert_sum_rate"]) for r in (fourier, pga))
        c = float(mlp["mean_covert_sum_rate"]) if mlp else None
        table.append(dict(mu=mu, fourier_physics=a, mlp_physics=c, pga_wmmse=b,
                          delta_fourier_pga=a-b, delta_mlp_fourier=None if c is None else c-a,
                          viol_fourier=fourier["viol_rate"], viol_mlp=mlp["viol_rate"] if mlp else None,
                          viol_pga=pga["viol_rate"], ref_ms_fourier=13.76163153621989,
                          ref_ms_pga=36.985745800076984, measured_ms_fourier=timings.get("physics"),
                          measured_ms_mlp=timings.get("mlp_physics"), measured_ms_pga=timings.get("pga_wmmse")))
        c_text = "Đang chờ" if c is None else f"{c:.4f}"
        delta_text = "—" if c is None else f"{c-a:+.4f}"
        times_text = "13.76 / — / 36.99"
        if timings:
            times_text = " / ".join(f"{timings[method]:.2f}" for method in ("physics", "mlp_physics", "pga_wmmse"))
        lines.append(f"| {mu:.2f} | **{a:.4f}** | {c_text} | {b:.4f} | {a-b:+.4f} | {delta_text} | {times_text} |")
    lines.extend(["", "Thời gian tham chiếu CPU, batch 1, AoD danh định [CSV] "
                 "Fourier + physics 13,76 ms/slot, PGA–WMMSE 36,99 ms/slot."])
    if timings:
        lines.append("Đo cùng lượt [CSV], CPU một luồng, batch 1, AoD danh định, "
                     "gồm tạo quan sát, chọn vị trí và xử lý tại AP. "
                     f"Fourier + physics {timings['physics']:.2f}, MLP + physics {timings['mlp_physics']:.2f}, "
                     f"PGA–WMMSE {timings['pga_wmmse']:.2f} ms/slot.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, records in (("table.csv", table), ("paired.csv", pairs)):
        if records:
            with (args.out / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-run", default="monet_virtual_aod_review_grid_20261204174517")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mlp", type=Path)
    parser.add_argument("--timing", type=Path)
    render(parser.parse_args())
