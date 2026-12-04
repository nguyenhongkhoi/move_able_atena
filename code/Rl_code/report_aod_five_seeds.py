"""Summarize the matched MONET AoD banks without pooling training seeds."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from report_aod_baselines import GRID, LABELS, PROTOCOL, read, summaries, write


def aggregate(seed0, runs, out, batch_id):
    records = read(seed0)
    if not records:
        raise ValueError("The frozen seed-0 table is missing")
    for path in sorted(runs.glob("seed_*/*/eval")):
        method = path.parent.name
        records.extend(summaries(path, batch_id, path.parent / "timing", (method,)))

    keys = {}
    groups = {}
    for row in records:
        mu, seed, method = float(row["mu"]), int(row["train_seed"]), row["method"]
        if mu not in GRID or method not in LABELS or seed not in range(5):
            raise ValueError(f"Unexpected result key {(mu, seed, method)}")
        if int(row["seed_base"]) != 200000 + seed * 1000:
            raise ValueError(f"Incorrect channel bank for seed {seed}")
        key = (mu, method, seed)
        if key in keys:
            raise ValueError(f"Duplicate result key {key}")
        keys[key] = row
        groups.setdefault((mu, method), []).append(row)
    protocol = {tuple(float(row[entry]) for entry in PROTOCOL if entry != "seed_base") for row in records}
    if len(protocol) != 1:
        raise ValueError("The AoD tables have different evaluation settings")

    combined, paired = [], []
    for mu in GRID:
        for method in LABELS:
            samples = groups.get((mu, method), [])
            if not samples:
                continue
            row = {"mu": mu, "method": method, "n_seeds": len(samples),
                   "seeds": ",".join(str(seed) for seed in sorted(int(sample["train_seed"]) for sample in samples))}
            for name in ("mean_covert_sum_rate", "viol_rate", "mean_raw_sum_rate"):
                values = [float(sample[name]) for sample in samples if sample.get(name) not in (None, "")]
                row[name + "_mean"] = mean(values) if values else None
                row[name + "_std"] = stdev(values) if len(values) > 1 else None
                row[name + "_n_seeds"] = len(values)
            combined.append(row)
            if method == "physics":
                continue
            deltas = [float(keys[(mu, "physics", seed)]["mean_covert_sum_rate"])
                      - float(keys[(mu, method, seed)]["mean_covert_sum_rate"])
                      for seed in range(5) if (mu, "physics", seed) in keys and (mu, method, seed) in keys]
            if deltas:
                paired.append(dict(mu=mu, reference=method, n_seeds=len(deltas), delta_mean=mean(deltas),
                                   delta_std=stdev(deltas) if len(deltas) > 1 else None))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "by_seed.csv", records)
    write(out / "mean_std.csv", combined)
    write(out / "paired_seed_differences.csv", paired)
    statistics = {(row["mu"], row["method"]): row for row in combined}
    headers = "| Virtual AoD μ | " + " | ".join(LABELS.values()) + " |"
    rule = "|---:|" + "---:|" * len(LABELS)
    lines = ["# MONET full-duplex — seed 0–4", "",
             f"Batch `{batch_id}` [CSV]. Đã thu {len(records)}/175 dòng phương pháp × seed × AoD.",
             "N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot. Mỗi seed có bộ kênh riêng, "
             "100 episode × 150 slot mỗi mốc, dùng chung giữa các phương pháp.",
             "Fourier và MLP dùng chung beamformer và ranker nền cố định. Bộ mask và bộ xếp hạng physics "
             "được huấn luyện lại theo seed. Hai bản Hùng được huấn luyện lại theo seed.",
             "Các ô ghi covert sum rate trung bình ± độ lệch chuẩn giữa các seed (bit/s/Hz). "
             "Số trong ngoặc là số seed đã có.", "", headers, rule]
    for mu in GRID:
        cells = []
        for method in LABELS:
            row = statistics.get((mu, method))
            if row is None:
                cells.append("—")
                continue
            spread = row["mean_covert_sum_rate_std"]
            value = f"{row['mean_covert_sum_rate_mean']:.4f}"
            if spread is not None:
                value += f" ± {spread:.4f}"
            cells.append(f"{value} ({row['n_seeds']})")
        lines.append(f"| {mu:.2f} | " + " | ".join(cells) + " |")
    write_report = out / "comparison.md"
    write_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    aggregate(args.seed0, args.runs, args.out, args.batch_id)


if __name__ == "__main__":
    main()
