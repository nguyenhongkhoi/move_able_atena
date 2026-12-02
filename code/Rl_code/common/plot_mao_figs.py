"""Hình kết quả kiểu [Gốc-Mao, Fig. 2]: sum covert rate theo tham số hệ thống, KHÔNG có Hung-PPO/TD3.

    python code/Rl_code/common/plot_mao_figs.py --results ..\\code_v6\\results
    python code/Rl_code/common/plot_mao_figs.py --results ..\\code_v6\\results --no_oracle

Mao Fig. 2 có 4 hình con: (a) theo p_max, (b) theo N, (c) theo sai số virtual AoD mu, (d) theo vùng A.
Bài này chỉ vẽ (a) và (b): (c) để bài sau (tác giả chốt), (d) chưa có số (sweep A đã bỏ, DEVIATIONS P5).
Các đường (quyết định BAN_GIAO_PHIEN.md mục 2): cặp MA (nét liền) / FPA (nét đứt) CÙNG màu
    Proposed (MA / FPA) | BSUM-PDA (MA) / PDA (FPA) [Mao] | PGA-hold (MA) / WMMSE (FPA)  + PGA-oracle (chấm, tùy chọn)
Không có gs_full, PGA (đi mọi slot), Hung-PPO, Hung-TD3.
Số liệu: (a) eval_sweep.csv (đánh giá cuối 200 episode, sweep p_max); (b) summary.csv của kịch bản N4, default, N8
(30 dBm). Thuật toán học: mean ± std qua seed (error bar); không học: 1 seed. Chọn run giống make_table1.py.
Điểm CHƯA CÓ số thì KHÔNG vẽ (không nội suy) và in ra console.
Đầu ra (<results>/figures/): F5_rate_vs_pmax, F6_rate_vs_N, F_mao_ab (2 hình con) — .png 300 dpi + .pdf;
mao_figs_data.csv (số đã vẽ).
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logger import write_csv  # noqa: E402
from common.make_table1 import DEFAULT_EXCLUDE, LABEL, _collect, _sweep_p  # noqa: E402
from common.paths import DEFAULT_RESULTS_DIR, resolve_path  # noqa: E402
from common.plotter import AXIS_LABEL, RATE_LABEL, STYLE, plt, save_fig  # noqa: E402

ROWS = [("lagppo", "ma"), ("lagppo", "fpa"), ("bsum_pda", "ma"), ("bsum_pda", "fpa"),
        ("pga_hold", "ma"), ("fpa_wmmse", "fpa"), ("pga_oracle", "ma")]
# màu theo CẶP (quyết định 5): WMMSE (FPA) dùng màu của PGA-hold
PAIR_COLOR = {"lagppo": STYLE["lagppo"]["color"], "bsum_pda": STYLE["bsum_pda"]["color"],
              "pga_hold": "#ff7f0e", "fpa_wmmse": "#ff7f0e", "pga_oracle": STYLE["pga_oracle"]["color"]}
MARKER = {("lagppo", "ma"): "D", ("lagppo", "fpa"): "d", ("bsum_pda", "ma"): "^", ("bsum_pda", "fpa"): "v",
          ("pga_hold", "ma"): "o", ("fpa_wmmse", "fpa"): "s", ("pga_oracle", "ma"): "*"}
N_EXP = (("N4", 4), ("default", 6), ("N8", 8))


def _ms(v: list[float]) -> tuple[float, float]:
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def collect(results: Path, rows, exclude):
    runs = _collect(results, exclude)
    data = {}                                                   # (algo, mode) -> {"p": {x: [..]}, "N": {x: [..]}}
    for algo, mode in rows:
        d = {"p": defaultdict(list), "N": defaultdict(list)}
        for (a, m, e, run_n, _), r in runs.items():
            if (a, m) != (algo, mode):
                continue
            if e == "default" and run_n == 6:
                for p, row in _sweep_p(r["dir"]).items():
                    d["p"][p].append(float(row["R_bar"]))
            for exp_n, n in N_EXP:
                if (e, run_n) == (exp_n, n):
                    d["N"][n].append(float(r["summary"]["R_bar"]))
        data[(algo, mode)] = d
    return data


def draw(ax, data, key, xs_all):
    table = []
    for (algo, mode), d in data.items():
        pts = sorted(d[key].items())
        if not pts:
            print(f"  CHƯA CÓ {algo}_{mode} ({key}) -> không vẽ đường này")
            continue
        x = [p for p, _ in pts]
        m = [_ms(v)[0] for _, v in pts]
        s = [_ms(v)[1] for _, v in pts]
        nseed = max(len(v) for _, v in pts)
        ls = ":" if algo == "pga_oracle" else ("--" if mode == "fpa" else "-")
        lab = LABEL.get((algo, mode), f"{algo} ({mode})") + (f", {nseed} seeds" if nseed > 1 else "")
        ax.errorbar(x, m, yerr=s if nseed > 1 else None, color=PAIR_COLOR.get(algo, "k"), ls=ls,
                    marker=MARKER.get((algo, mode), "."), ms=6, lw=1.6, capsize=3,
                    mfc="white" if mode == "fpa" else PAIR_COLOR.get(algo, "k"), label=lab)
        miss = [v for v in xs_all if v not in d[key]]
        if miss:
            print(f"  CHƯA CÓ {algo}_{mode} ({key}) tại {miss} -> không vẽ điểm đó")
        for xi, mi, si in zip(x, m, s):
            table.append({"panel": key, "algo": algo, "mode": mode, "x": xi, "R_bar_mean": mi, "R_bar_std": si,
                          "n_seeds": len(d[key][xi])})
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--no_oracle", action="store_true", help="bỏ đường PGA-oracle")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE))
    args = ap.parse_args()
    res = resolve_path(args.results)
    rows = [r for r in ROWS if not (args.no_oracle and r[0] == "pga_oracle")]
    data = collect(res, rows, tuple(x for x in args.exclude.split(",") if x))
    p_all = sorted({p for d in data.values() for p in d["p"]})
    n_all = [n for _, n in N_EXP]
    fig_dir = res / "figures"
    table = []

    for key, xs, xlabel, name in (("p", p_all, AXIS_LABEL["p_max"], "F5_rate_vs_pmax"),
                                   ("N", n_all, AXIS_LABEL["N"], "F6_rate_vs_N")):
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        table += draw(ax, data, key, xs)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(RATE_LABEL)
        if key == "N":
            ax.set_xticks(n_all)
        ax.legend(fontsize=8, loc="upper left")
        print("->", ", ".join(str(p) for p in save_fig(fig, fig_dir, name)))

    # bản 2 hình con như Mao Fig. 2(a)(b), chung chú thích
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, key, xs, xlabel, tag in ((axes[0], "p", p_all, AXIS_LABEL["p_max"], "(a)"),
                                     (axes[1], "N", n_all, AXIS_LABEL["N"], "(b)")):
        draw(ax, data, key, xs)
        ax.set_xlabel(f"{xlabel}\n{tag}")
        ax.set_ylabel(RATE_LABEL)
        if key == "N":
            ax.set_xticks(n_all)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, fontsize=8, frameon=False)
    print("->", ", ".join(str(p) for p in save_fig(fig, fig_dir, "F_mao_ab")))
    write_csv(fig_dir / "mao_figs_data.csv", table)
    print(f"-> {fig_dir / 'mao_figs_data.csv'}  ({len(table)} điểm)")


if __name__ == "__main__":
    main()
