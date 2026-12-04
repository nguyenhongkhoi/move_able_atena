"""Build a MONET AoD table and a tidy CSV retaining the training seed."""

import argparse
import csv
from pathlib import Path


GRID = (0., .05, .10, .15, .20)
LABELS = {
    "physics": "Fourier + physics",
    "mlp_physics": "MLP + physics",
    "pga_wmmse": "PGA–WMMSE",
    "ppo_mlp": "PPO-MLP",
    "mao_ma_pda": "Mao MA-PDA",
    "hung_ppo": "Hung-PPO",
    "hung_td3": "Hung-TD3",
    "fpa_wmmse": "FPA-WMMSE",
}
PROTOCOL = ("episodes", "slots", "seed_base", "batch", "N", "K", "p_max_dBm", "P_J_dBm")


def read(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    columns = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def summaries(root, source, timing, methods):
    timing_rows = {row["method"]: row for row in read(timing / "summary.csv")}
    available = []
    for row in read(root / "summary.csv"):
        method = row["method"]
        if method not in methods or float(row["mu"]) not in GRID:
            continue
        ms = timing_rows.get(method, {})
        available.append(dict(row, method=method, train_seed=int(row.get("train_seed") or 0),
                              source_run=row.get("source_run") or source, ms_per_slot=ms.get("ms_per_slot"),
                              timing_episodes=ms.get("episodes"), timing_batch=ms.get("batch")))
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "ablation", "ppo", "runs", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    records = summaries(args.reference / "full", args.reference.name, args.ablation / "full/timing",
                        ("physics", "pga_wmmse"))
    records += summaries(args.ablation / "full/eval", args.ablation.name, args.ablation / "full/timing", ("mlp_physics",))
    records += summaries(args.ppo / "full/eval", args.ppo.name, args.ppo / "full/timing", ("ppo_mlp",))
    for path in sorted(args.runs.glob("seed_*/*/eval")):
        method = path.parent.name
        samples = summaries(path, args.batch_id, path.parent / "timing", (method,))
        if any(f"seed_{row['train_seed']}" != path.parent.parent.name for row in samples):
            raise ValueError(f"Training seed does not agree with {path}")
        records.extend(samples)
    if not records:
        raise ValueError("No reference data")
    protocol = {tuple(float(row[column]) for column in PROTOCOL) for row in records}
    if len(protocol) != 1:
        raise ValueError("Summary data use different evaluation protocols")
    table = {(r["train_seed"], float(r["mu"]), r["method"]): r for r in records}
    if len(table) != len(records):
        raise ValueError("Duplicate method, training seed and AoD")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "by_seed.csv", records)
    header = "| Virtual AoD μ | " + " | ".join(LABELS.values()) + " |"
    separator = "|---:|" + "---:|" * len(LABELS)
    for seed in sorted({row["train_seed"] for row in records}):
        checks = [r for r in records if r["train_seed"] == seed]
        lines = [f"# MONET full-duplex — seed {seed}", "", f"Batch `{args.batch_id}` [CSV].",
                 "N = 6, K = 3, AP 30 dBm, warden jam 20 dBm trong mọi slot. "
                 "Mỗi mốc dùng 100 episode × 150 slot, seed base 200000.", "",
                 "## Covert sum rate mỗi slot (bit/s/Hz)", "", header, separator]
        for mu in GRID:
            values = [table.get((seed, mu, method), {}).get("mean_covert_sum_rate") for method in LABELS]
            lines.append(f"| {mu:.2f} | " + " | ".join(f"{float(value):.4f}" if value else "—" for value in values) + " |")
        lines.extend(["", "## Tỷ lệ slot vi phạm covert", "", header, separator])
        for mu in GRID:
            values = [table.get((seed, mu, method), {}).get("viol_rate") for method in LABELS]
            lines.append(f"| {mu:.2f} | " + " | ".join(f"{float(value):.2%}" if value else "—" for value in values) + " |")
        lines.extend(["", "## Thời gian xử lý mỗi slot", "",
                      "CPU một luồng, batch 1, AoD danh định. Các phương pháp có thể được đo trên CPU khác nhau.", "",
                      "| Phương pháp | ms/slot | Episode |", "|---|---:|---:|"])
        for method, label in LABELS.items():
            row = next((r for r in checks if r["method"] == method and r["ms_per_slot"]), None)
            if row is not None:
                lines.append(f"| {label} | {float(row['ms_per_slot']):.2f} | {row['timing_episodes']} |")
        (args.out / f"comparison_seed{seed}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
