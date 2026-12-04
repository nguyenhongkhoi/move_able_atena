"""Assemble all manuscript tables and draw figures from per-seed CSV data."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, stdev

from monet_paper_plan import METHODS, POWERS, JAMS


LABELS = dict(physics="Fourier + physics", mlp_physics="MLP + physics", pga_wmmse="PGA–WMMSE",
              fpa_wmmse="FPA–WMMSE", mao_ma_pda="Mao MA-PDA", hung_ppo="Hung-PPO", hung_td3="Hung-TD3")
REPORT_COLS = ("x", "method", "n_seeds", "mean_covert_sum_rate", "sd_covert_sum_rate",
               "mean_viol_rate", "sd_viol_rate", "mean_chi", "mean_eta_mov")


def write_csv(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_rows(source, pivot):
    with pivot.open(encoding="utf-8-sig", newline="") as stream:
        origin = [r for r in csv.DictReader(stream) if float(r["mu"]) == .05]
    if len(origin) != 35:
        raise ValueError("Expected seven methods and five seeds in the archived reference point")
    found = {}
    for row in [*origin, *(json.loads(line) for f in sorted(source.glob("*/points.jsonl"))
                           for line in f.read_text(encoding="utf-8-sig").splitlines() if line.strip())]:
        key = row["method"], int(row["train_seed"]), *(float(row[k]) for k in ("N", "p_max_dBm", "P_J_dBm"))
        if key in found:
            raise ValueError(f"Duplicate result {key}")
        if float(row["mu"]) != .05 or int(row["K"]) != 3 or int(row["episodes"]) != 100:
            raise ValueError(f"Unexpected simulation settings {key}")
        found[key] = row
    return list(found.values())


def table(records, select, axis, grid):
    groups = defaultdict(list)
    for row in records:
        if select(row):
            groups[float(row[axis]), row["method"]].append(row)
    rows = []
    for x in grid:
        for method in METHODS:
            data = groups[x, method]
            rates = [float(row["mean_covert_sum_rate"]) for row in data]
            violations = [float(row["viol_rate"]) for row in data]
            rows.append(dict(x=x, method=method, n_seeds=len(data),
                             mean_covert_sum_rate=fmean(rates) if rates else None,
                             sd_covert_sum_rate=stdev(rates) if len(rates) > 1 else None,
                             mean_viol_rate=fmean(violations) if violations else None,
                             sd_viol_rate=stdev(violations) if len(violations) > 1 else None,
                             mean_chi=fmean(float(row["chi_mean"]) for row in data) if data else None,
                             mean_eta_mov=fmean(float(row["eta_mov_mean"]) for row in data) if data else None))
    return rows


def plot(rows, dest, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for method, marker in zip(METHODS, ("o", "s", "^", "v", "D", "P", "X")):
        values = [r for r in rows if r["method"] == method and r["n_seeds"] == 5]
        if values:
            ax.errorbar([r["x"] for r in values], [r["mean_covert_sum_rate"] for r in values],
                        yerr=[r["sd_covert_sum_rate"] for r in values], marker=marker, capsize=2,
                        linewidth=1.4, markersize=4, label=LABELS[method])
    ax.set(xlabel=xlabel, ylabel="Mean covert sum rate (bit/s/Hz)",
           xticks=sorted({r["x"] for r in rows}))
    ax.grid(alpha=.2)
    ax.legend(ncol=2, fontsize=8)
    for extension in (".png", ".pdf"):
        fig.savefig(dest.with_suffix(extension), dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--pivot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = load_rows(args.source, args.pivot)
    fields = list(dict.fromkeys(key for row in records for key in row))
    write_csv(args.out / "by_seed.csv", records, fields)
    trials = (
        ("rate_vs_antennas", lambda r: float(r["p_max_dBm"]) == 30 and float(r["P_J_dBm"]) == 20,
         "N", range(3, 9), "Number of antennas"),
        ("rate_vs_ap_power", lambda r: int(r["N"]) == 6 and float(r["P_J_dBm"]) == 20,
         "p_max_dBm", POWERS, "Maximum AP transmit power (dBm)"),
        ("rate_vs_jammer_power", lambda r: int(r["N"]) == 6 and float(r["p_max_dBm"]) == 30,
         "P_J_dBm", JAMS, "Warden jamming power (dBm)"),
    )
    for name, select, axis, grid, xlabel in trials:
        rows = table(records, select, axis, grid)
        write_csv(args.out / f"{name}.csv", rows, REPORT_COLS)
        if not args.no_plot:
            plot(rows, args.out / name, xlabel)
        print(f"{name} groups={sum(row['n_seeds'] == 5 for row in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
