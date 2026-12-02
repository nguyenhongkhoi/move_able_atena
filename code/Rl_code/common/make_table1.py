"""Bảng I của bài: R̄ theo p_max (+ TB) cho agent đề xuất và các baseline, kịch bản default.

    python code/Rl_code/common/make_table1.py --results ../code_v6/results
    python code/Rl_code/common/make_table1.py --results ../code_v6/results --no_oracle --n_cols

Mỗi dòng = một cặp (thuật toán, chế độ anten). Số lấy từ eval_sweep.csv (đánh giá cuối, 200 episode,
sweep p_max) của từng run. Thuật toán có học: mean ± std qua seed (std mẫu, ddof = 1). Thuật toán không
học: 1 seed (DEVIATIONS I7), không có ± . Cột "Avg." = trung bình R̄ trên các mức --p_points.
Cột "viol." = tỉ lệ slot vi phạm covert lớn nhất trên các mức p_max (Hung-PPO/TD3 gần 100 %).
--N chọn số anten dùng cho các cột công suất và thời gian. Với MONET, mặc định N = 6.
--n_cols thêm cột R̄ ở 30 dBm với N = 4 / 6 / 8.
--time_results: thư mục kết quả đo thời gian lúc máy rảnh -> thêm cột ms/slot (inference_time_ms).

Chọn run giống plot_convergence.py: bỏ smoke test, bỏ BSUM-PDA trước bản sửa PDA, bỏ --exclude.
Nếu một (thuật toán, chế độ, kịch bản, N, seed) có nhiều run hợp lệ -> lấy run MỚI NHẤT và in cảnh báo.
Theo quyết định tác giả (BAN_GIAO_PHIEN.md mục 2): mặc định KHÔNG có gs_full và PGA (bản đi mọi slot).

Đầu ra (trong <results>/tables/):
    table1_<experiment>.csv  số đầy đủ (mean, std, n_seeds, run_ids) để kiểm tra
    table1_<experiment>.tex  bảng LaTeX (booktabs), in đậm giá trị lớn nhất mỗi cột (không tính oracle)
    table1_<experiment>.md   bảng Markdown để xem nhanh
Chỉ dùng thư viện chuẩn (không cần matplotlib).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.console import safe_print, setup_utf8_stdout  # type: ignore
    from common.logger import read_csv, write_csv  # type: ignore
    from common.paths import DEFAULT_RESULTS_DIR, resolve_path  # type: ignore
else:
    from .console import safe_print, setup_utf8_stdout
    from .logger import read_csv, write_csv
    from .paths import DEFAULT_RESULTS_DIR, resolve_path

# Thứ tự dòng mặc định: agent (MA, FPA) -> PGA-hold -> WMMSE -> BSUM-PDA (MA, FPA) -> Hung -> oracle
DEFAULT_ROWS = ("lagppo:ma,lagppo:fpa,pga_hold:ma,fpa_wmmse:fpa,bsum_pda:ma,bsum_pda:fpa,"
                "hung_ppo:ma,hung_td3:ma,pga_oracle:ma")
# Nhãn trong bảng (tiếng Anh, đưa thẳng vào bài)
LABEL = {
    ("lagppo", "ma"): "Proposed (MA)",
    ("lagppo", "fpa"): "Proposed (FPA)",
    ("pga_hold", "ma"): "PGA-hold (MA)",
    ("pga", "ma"): "PGA (MA)",
    ("fpa_wmmse", "fpa"): "WMMSE (FPA)",
    ("bsum_pda", "ma"): "BSUM-PDA (MA) [Mao]",
    ("bsum_pda", "fpa"): "PDA (FPA) [Mao]",
    ("hung_ppo", "ma"): "PPO (MA) [Hung]",
    ("hung_td3", "ma"): "TD3 (MA) [Hung]",
    ("pga_oracle", "ma"): "PGA-oracle (perfect CSI)",
    ("gs_full", "ma"): "PGA-WMMSE (w/o RL)",
    ("qppo", "ma"): "Proposed (QPPO)",
    ("pga_oracle_best", "ma"): "Perfect-CSI PGA-WMMSE",
}
REFERENCE = {(algo, "ma") for algo in ("pga_oracle", "pga_oracle_best", "pga_oracle_wmmse")}
LEARNED = {"lagppo", "qppo", "qppo_boost", "qppo_scratch", "qppo_hybrid", "ppo_mlp_matched",
           "lagppo_boost", "lagppo_scratch", "hung_ppo", "hung_td3", "hung_ppo_orig", "hung_td3_orig"}
BSUM_VALID_FROM = "20261107_140000"           # BSUM-PDA trước bản sửa PDA bị loại (GHI_CHU_KET_QUA.txt)
DEFAULT_EXCLUDE = ("20261107_180002",)        # lagppo N4/N8 ghi chung thư mục (lỗi run_id v6)
N_EXPERIMENTS = (("N4", 4), ("default", 6), ("N8", 8))


def _collect(results: Path, exclude: tuple[str, ...]) -> dict[tuple, dict]:
    """{(algo, mode, experiment, N, seed): run} — mỗi khóa giữ run mới nhất."""
    found: dict[tuple, list[dict]] = defaultdict(list)
    for f in sorted(results.glob("*/*/summary.csv")):
        rows = read_csv(f)
        if not rows:
            continue
        s = rows[0]
        run_id = str(s.get("run_id", f.parent.name))
        if str(s.get("is_smoke_test")) == "True" or any(x in run_id for x in exclude):
            continue
        if s.get("algo") == "bsum_pda" and run_id[:15] < BSUM_VALID_FROM:
            continue
        exp = s.get("experiment") or "default"
        n = s.get("N") or dict(N_EXPERIMENTS).get(exp)
        key = (s.get("algo"), s.get("antenna_mode", "ma"), exp, int(n) if n else None, int(s.get("seed", 0)))
        found[key].append({"dir": f.parent, "run_id": run_id, "summary": s})
    out = {}
    for key, runs in found.items():
        runs.sort(key=lambda r: r["run_id"])
        if len(runs) > 1:
            safe_print(f"[make_table1] CẢNH BÁO: {key} có {len(runs)} run -> lấy {runs[-1]['run_id']}, "
                       f"bỏ {', '.join(r['run_id'] for r in runs[:-1])}")
        out[key] = runs[-1]
    return out


def _sweep_p(run_dir: Path) -> dict[float, dict]:
    """{p_max_dBm: dòng eval_sweep} của sweep p_max."""
    return {round(float(r["p_max_dBm"]), 3): r
            for r in read_csv(run_dir / "eval_sweep.csv") if r.get("sweep") == "p_max"}


def _ms(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def build(results: Path, rows_spec: list[tuple[str, str]] | None, experiment: str, p_points: list[float],
          n_cols: bool, time_runs: dict | None, exclude: tuple[str, ...], antennas: int | None = None,
          include_oracle: bool = True) -> tuple[list[dict], list[str]]:
    runs = _collect(results, exclude)
    is_monet = experiment.startswith("monet")
    selected_n = antennas if antennas is not None else (6 if is_monet else dict(N_EXPERIMENTS).get(experiment))
    sizes = {k[3] for k in runs if k[2] == experiment and k[3] is not None}
    if selected_n is None and len(sizes) > 1:
        raise ValueError(f"Kịch bản {experiment} có nhiều mức N, hãy chọn --N trong {sorted(sizes)}")
    if selected_n is None and sizes:
        selected_n = next(iter(sizes))
    if rows_spec is None:
        if is_monet:
            rows_spec = sorted({k[:2] for k in runs if k[2:4] == (experiment, selected_n)},
                               key=lambda pair: (pair[0] != "qppo", pair in REFERENCE, pair))
        else:
            rows_spec = [tuple(x.split(":")) for x in DEFAULT_ROWS.split(",")]
    table: list[dict] = []
    time_profiles = set()
    cols = [f"{p:g} dBm" for p in p_points] + ["Avg."]
    if n_cols:
        cols += [f"N={n}" for _, n in N_EXPERIMENTS]
    cols += ["viol."]
    if time_runs is not None:
        cols += ["ms/slot"]
    for algo, mode in rows_spec:
        if not include_oracle and (algo, mode) in REFERENCE:
            continue
        group = (algo, mode, experiment, selected_n)
        mine = sorted((k, r) for k, r in runs.items() if k[:4] == group)
        if not mine:
            safe_print(f"[make_table1] CHƯA CÓ: {algo}_{mode} ({experiment})")
            continue
        per_col: dict[str, list[float]] = defaultdict(list)
        viols: list[float] = []
        ids = []
        for _, r in mine:
            sw = _sweep_p(r["dir"])
            got = [sw.get(round(p, 3)) for p in p_points]
            if any(g is None for g in got):
                safe_print(f"[make_table1] CẢNH BÁO: {r['run_id']} thiếu mức p_max trong eval_sweep -> bỏ")
                continue
            vals = [float(g["R_bar"]) for g in got]
            for c, v in zip(cols, vals):
                per_col[c].append(v)
            per_col["Avg."].append(statistics.fmean(vals))
            viols.append(max(float(g["viol_rate"]) for g in got))
            ids.append(r["run_id"])
        if not ids:
            continue
        if n_cols:
            for exp_n, n in N_EXPERIMENTS:
                n_group = (algo, mode, experiment if is_monet else exp_n, n)
                for k, r in runs.items():
                    if k[:4] != n_group:
                        continue
                    summary = r["summary"]
                    p = summary.get("p_max_dBm")
                    point = summary if p in (None, "", 30) else _sweep_p(r["dir"]).get(30)
                    if point:
                        per_col[f"N={n}"].append(float(point["R_bar"]))
        if time_runs is not None:
            for k, r in time_runs.items():
                s = r["summary"]
                if k[:4] != group or (s.get("benchmark_source_run_id") and s["benchmark_source_run_id"] not in ids):
                    continue
                if is_monet and s.get("p_max_dBm") != p_points[-1]:
                    continue
                if is_monet and s.get("benchmark_profile"):
                    time_profiles.add((s["benchmark_profile"], s.get("benchmark_device")))
                per_col["ms/slot"].append(float(s["inference_time_ms"]))
        row = {"algo": algo, "mode": mode, "label": LABEL.get((algo, mode), f"{algo} ({mode})"),
               "experiment": experiment, "N": selected_n, "n_seeds": len(ids),
               "learned": algo in LEARNED, "reference": (algo, mode) in REFERENCE,
               "run_ids": ";".join(ids)}
        for c in cols:
            vals = viols if c == "viol." else per_col.get(c, [])
            m, s = _ms(vals)
            row[f"{c}|mean"], row[f"{c}|std"], row[f"{c}|n"] = m, s, len(vals)
        table.append(row)
    if len(time_profiles) > 1:
        raise ValueError("--time_results chứa kết quả từ nhiều cấu hình đo. Chọn thư mục của một lần benchmark.")
    return table, cols


def _fmt(row: dict, c: str, dec: int, latex: bool) -> str:
    m, s, n = row[f"{c}|mean"], row[f"{c}|std"], row[f"{c}|n"]
    if n == 0 or m != m:
        return "--" if latex else "—"
    if c == "viol.":
        return f"{100 * m:.1f}" + ("\\%" if latex else " %")
    txt = f"{m:.{dec}f}"
    if n > 1:
        txt += (f" $\\pm$ {s:.{dec}f}" if latex else f" ± {s:.{dec}f}")
    return txt


def _best(table: list[dict], cols: list[str], dec: int) -> dict[str, float]:
    """Giá trị lớn nhất mỗi cột rate (sau khi làm tròn), không tính dòng tham chiếu."""
    out = {}
    for c in cols:
        if c in ("viol.", "ms/slot"):
            continue
        vals = [round(r[f"{c}|mean"], dec) for r in table if not r["reference"] and r[f"{c}|n"] > 0]
        if vals:
            out[c] = max(vals)
    return out


def to_markdown(table: list[dict], cols: list[str], dec: int) -> str:
    lines = ["| Scheme | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for r in table:
        label = f"**{r['label']}**" if r["algo"] == "qppo" else r["label"]
        lines.append(f"| {label} | " + " | ".join(_fmt(r, c, dec, False) for c in cols) + " |")
    return "\n".join(lines)


def to_latex(table: list[dict], cols: list[str], dec: int, p_points: list[float]) -> str:
    best = _best(table, cols, dec)
    head = []
    for c in cols:
        if c.endswith("dBm"):
            head.append(c.replace(" dBm", ""))
        elif c.startswith("N="):
            head.append(f"$N={c[2:]}$")
        elif c == "viol.":
            head.append("Viol.")
        else:
            head.append(c)
    n_p = len(p_points)
    body = []
    for r in table:
        cells = []
        for c in cols:
            t = _fmt(r, c, dec, True)
            if c in best and r[f"{c}|n"] > 0 and not r["reference"] and round(r[f"{c}|mean"], dec) == best[c]:
                t = "\\textbf{" + t + "}"
            cells.append(t)
        if r["reference"]:
            body.append("\\midrule")
        label = r"\textbf{" + r["label"] + "}" if r["algo"] == "qppo" else r["label"].replace("_", r"\_")
        body.append(label + " & " + " & ".join(cells) + " \\\\")
    group = f"\\multicolumn{{{n_p}}}{{c}}{{$p_{{\\max}}$ (dBm)}}"
    rest = len(cols) - n_p
    exp = str(table[0]["experiment"]).replace("_", r"\_")
    context = f"{exp}, $N={table[0]['N']}$" if table[0]["N"] is not None else exp
    return "\n".join([
        "% Sinh tự động bởi code/Rl_code/common/make_table1.py — không sửa tay số liệu",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Sum covert rate $\\bar R$ (bit/s/Hz), {context}. "
        "Mean $\\pm$ std over seeds for learned schemes.}",
        "\\label{tab:main}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        "Scheme & " + group + (" & " + " & ".join(" " for _ in range(rest)) if rest else "") + " \\\\",
        f"\\cmidrule(lr){{2-{n_p + 1}}}",
        " & " + " & ".join(head) + " \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])


def main(argv: list[str] | None = None) -> list[dict]:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--experiment", default="default")
    ap.add_argument("--rows", help="danh sách algo:mode theo thứ tự dòng")
    ap.add_argument("--N", "--n", dest="antennas", type=int, help="số anten của bảng (MONET mặc định 6)")
    ap.add_argument("--no_oracle", action="store_true", help="bỏ dòng PGA-oracle")
    ap.add_argument("--p_points", default="0,10,20,30", help="mức p_max (dBm) làm cột")
    ap.add_argument("--n_cols", action="store_true", help="thêm cột N = 4 / 6 / 8 (30 dBm)")
    ap.add_argument("--time_results", default=None, help="thư mục kết quả đo thời gian lúc máy rảnh")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE), help="chuỗi con của run_id cần bỏ")
    ap.add_argument("--decimals", type=int, default=2)
    args = ap.parse_args(argv)

    results = resolve_path(args.results)
    rows_spec = [tuple(x.strip().split(":")) for x in args.rows.split(",") if x.strip()] if args.rows else None
    p_points = [float(p) for p in args.p_points.split(",")]
    exclude = tuple(x.strip() for x in args.exclude.split(",") if x.strip())
    time_runs = _collect(resolve_path(args.time_results), exclude) if args.time_results else None

    try:
        table, cols = build(results, rows_spec, args.experiment, p_points, args.n_cols, time_runs, exclude,
                            args.antennas, include_oracle=not args.no_oracle)
    except ValueError as exc:
        ap.error(str(exc))
    if not table:
        safe_print(f"[make_table1] không có run nào trong {results}")
        return []
    out_dir = results / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"table1_{args.experiment}"
    if args.experiment.startswith("monet") or args.antennas is not None:
        stem += f"_N{table[0]['N']}"
    write_csv(out_dir / f"{stem}.csv", table)
    md = to_markdown(table, cols, args.decimals)
    (out_dir / f"{stem}.md").write_text(md + "\n", encoding="utf-8")
    (out_dir / f"{stem}.tex").write_text(to_latex(table, cols, args.decimals, p_points) + "\n", encoding="utf-8")
    safe_print(md)
    safe_print("")
    for r in table:
        safe_print(f"  {r['label']:28s} {r['n_seeds']} seed: {r['run_ids']}")
    safe_print(f"[make_table1] -> {out_dir / stem}.(csv|tex|md)")
    return table


if __name__ == "__main__":
    main()
