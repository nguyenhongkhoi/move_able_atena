"""Vẽ hình kết quả — CLAUDE.md mục 5.5.

Hai chế độ:
    python code/Rl_code/common/plotter.py --run results/<algo_tag>/<run_id>
    python code/Rl_code/common/plotter.py --compare [--results results] [--include_smoke]

Định dạng file đầu vào (do train/evaluate/baseline ghi):
- train_log.csv : iteration, episode, env_steps, reward, ep_return, ... (mỗi dòng 1 iteration)
- summary.csv   : 1 dòng/run: run_id, algo, algo_tag, antenna_mode, experiment, seed,
                  N, L, mu_a, R_bar, R_bar_std, viol_rate, dep_mean, dep_min, chi_mean,
                  train_time_s, eval_time_s, inference_time_ms, is_smoke_test
- eval_sweep.csv: nhiều dòng: algo, algo_tag, antenna_mode, seed, run_id, sweep, x,
                  R_bar, R_bar_std, viol_rate, dep_mean, dep_min, margin_dB, ...

Đầu ra: results/figures/*.png (300 dpi) + *.pdf, results/comparison.csv,
results/comparison_sweeps.csv.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.experiments import L_VALUES, N_VALUES  # type: ignore
    from common.logger import read_csv, write_csv  # type: ignore
    from common.paths import DEFAULT_RESULTS_DIR  # type: ignore
else:
    from .experiments import L_VALUES, N_VALUES
    from .logger import read_csv, write_csv
    from .paths import DEFAULT_RESULTS_DIR

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------
# Quy ước vẽ thống nhất: mỗi thuật toán 1 màu + 1 marker; MA nét liền, FPA nét đứt
# --------------------------------------------------------------------------
STYLE = {
    "qppo":       {"color": "#1f4e9c", "marker": "D", "label": "Proposed (QPPO)"},
    "qppo_boost": {"color": "#168475", "marker": "o", "label": "QPPO Boost"},
    "qppo_scratch": {"color": "#9366b3", "marker": "v", "label": "QPPO Scratch"},
    "lagppo":     {"color": "#1f4e9c", "marker": "D", "label": "LagPPO (proposed)"},
    "hung_ppo":   {"color": "#3a9e3a", "marker": "s", "label": "Hung-PPO"},
    "hung_td3":   {"color": "#8e44ad", "marker": "v", "label": "Hung-TD3"},
    "bsum_pda":   {"color": "#d62728", "marker": "^", "label": "BSUM-PDA"},
    "fpa_wmmse":  {"color": "#ff7f0e", "marker": "o", "label": "WMMSE"},
    "pga":        {"color": "#17becf", "marker": "P", "label": "PGA"},
    "pga_hold":   {"color": "#17becf", "marker": "X", "label": "PGA-hold"},
    "pga_oracle": {"color": "#555555", "marker": "*", "label": "PGA-oracle"},
    "pga_oracle_wmmse": {"color": "#000000", "marker": "*", "label": "PGA-WMMSE perfect CSI, fixed mu"},
    "pga_oracle_best": {"color": "#000000", "marker": "*", "label": "Perfect-CSI PGA–WMMSE"},
    "gs_full":    {"color": "#bcbd22", "marker": "h", "label": "PGA-WMMSE (w/o RL)"},
    "abl_no_rescale":  {"color": "#9467bd", "marker": "1", "label": "w/o rescaling"},
    "abl_no_margin":   {"color": "#8c564b", "marker": "2", "label": "w/o margin"},
    "abl_mmse":        {"color": "#e377c2", "marker": "3", "label": "MMSE precoder"},
    "abl_full_action": {"color": "#7f7f7f", "marker": "4", "label": "full action"},
}
STYLE["bsum_pda"]["label"] = "BSUM-PDA"   # bản FPA hiển thị "FPA-BSUM-PDA" (= FPA-PDA của Mao)
AXIS_LABEL = {
    "p_max": "Maximum transmit power $p_{\\max}$ (dBm)",
    "N": "Number of antennas $N$",
    "L": "Number of channel paths $L$",
    "mu_a": "Maximum virtual AoD error $\\mu$",
    "eps_a": "AoD error cap $\\varepsilon_a^{\\max}$ (rad)",
    "P_J": "Jamming power $P_J$ (dBm)",
}
RATE_LABEL = "Sum covert rate $\\bar R$ (bit/s/Hz)"

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "legend.fontsize": 9,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100,
})


def _style(algo: str, mode: str = "ma") -> dict:
    s = dict(STYLE.get(algo, {"color": "black", "marker": ".", "label": algo}))
    ls = "-"
    if mode == "fpa":
        ls = "--"
    if algo in ("pga_oracle", "pga_oracle_wmmse", "pga_oracle_best"):
        ls = ":"
    prefix = "FPA-" if mode == "fpa" else ("MA-" if algo not in ("fpa_wmmse", "pga_oracle", "pga_oracle_wmmse", "pga_oracle_best") else "")
    if algo == "fpa_wmmse":
        prefix = "FPA-"
    s["label"] = prefix + s["label"]
    s["linestyle"] = ls
    return s


def save_fig(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def smooth(y: np.ndarray, frac: float = 0.05) -> np.ndarray:
    """Trung bình trượt (cửa sổ = frac * độ dài, tối thiểu 1)."""
    y = np.asarray(y, dtype=float)
    w = max(1, int(round(frac * len(y))))
    if w <= 1 or len(y) < 3:
        return y
    kernel = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def _xcol(rows: list[dict]) -> str:
    for c in ("env_steps", "episode", "iteration"):
        if rows and c in rows[0] and rows[0][c] not in ("", None):
            return c
    return "iteration"


# --------------------------------------------------------------------------
# Hình 1 run
# --------------------------------------------------------------------------
def plot_run(run_dir: str | Path, figures_dir: str | Path | None = None) -> list[Path]:
    """Learning curve của 1 run (reward theo bước, có đường làm mượt)."""
    run_dir = Path(run_dir)
    rows = read_csv(run_dir / "train_log.csv")
    out: list[Path] = []
    if not rows:
        return out
    figures_dir = Path(figures_dir) if figures_dir else run_dir.parents[1] / "figures" / "runs"
    xc = _xcol(rows)
    x = np.array([r[xc] for r in rows], dtype=float)
    y = np.array([r.get("reward", np.nan) for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, alpha=0.3, lw=1, color="#1f4e9c", label="raw")
    ax.plot(x, smooth(y), lw=2, color="#1f4e9c", label="smoothed")
    ax.set_xlabel({"env_steps": "Environment steps", "episode": "Episodes"}.get(xc, "Iteration"))
    ax.set_ylabel("Mean reward per slot (bit/s/Hz)")
    ax.set_title(run_dir.name, fontsize=9)
    ax.legend()
    out += save_fig(fig, figures_dir, f"{run_dir.name}_learning_curve")

    ev = read_csv(run_dir / "eval_log.csv")
    if ev and "R_bar" in ev[0]:
        xe = np.array([r.get(xc, r.get("iteration")) for r in ev], dtype=float)
        ye = np.array([r["R_bar"] for r in ev], dtype=float)
        se = np.array([r.get("R_bar_std", 0.0) or 0.0 for r in ev], dtype=float)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xe, ye, marker="o", color="#d62728")
        ax.fill_between(xe, ye - se, ye + se, alpha=0.2, color="#d62728")
        ax.set_xlabel("Environment steps" if xc == "env_steps" else xc)
        ax.set_ylabel(RATE_LABEL)
        ax.set_title(run_dir.name + " (eval)", fontsize=9)
        out += save_fig(fig, figures_dir, f"{run_dir.name}_eval_curve")
    return out


# --------------------------------------------------------------------------
# So sánh toàn bộ
# --------------------------------------------------------------------------
def _collect(results: Path, include_smoke: bool) -> tuple[list[dict], list[dict], dict]:
    summaries, sweeps, train_logs = [], [], {}
    by_dir = {}
    for sfile in sorted(results.glob("*/*/summary.csv")):
        for r in read_csv(sfile):
            if not include_smoke and r.get("is_smoke_test") in (True, "True"):
                continue
            r["_run_dir"] = str(sfile.parent)
            summaries.append(r)
            by_dir[sfile.parent] = r
            tl = read_csv(sfile.parent / "train_log.csv")
            if tl:
                train_logs[r.get("run_id")] = tl
    for wfile in sorted(results.glob("*/*/eval_sweep.csv")):
        summary = by_dir.get(wfile.parent, {})
        for r in read_csv(wfile):
            if not include_smoke and r.get("is_smoke_test") in (True, "True"):
                continue
            for field in ("experiment", "N"):
                if r.get(field) in (None, "") and field in summary:
                    r[field] = summary[field]
            sweeps.append(r)
    return summaries, sweeps, train_logs


def _mean_std(vals: list) -> tuple[float, float]:
    a = np.array([float(v) for v in vals if v not in (None, "") and not
                  (isinstance(v, float) and math.isnan(v))], dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


METRICS = ["R_bar", "R_bar_raw", "R_end_block", "viol_rate", "dep_mean", "dep_min", "chi_mean",
           "margin_dB", "data_inr_true_mean", "data_inr_est_mean", "train_time_s", "eval_time_s", "inference_time_ms"]
LEGACY_SWEEP_EXPS = {"N": {f"N{n}" for n in N_VALUES}, "L": {f"L{l}" for l in L_VALUES}}


def _latest_per_seed(rows: list[dict]) -> list[dict]:
    return list({r.get("seed"): r for r in sorted(rows, key=lambda r: str(r.get("run_id", "")))}.values())


def build_comparison(summaries: list[dict], out_path: Path) -> list[dict]:
    """Gộp mọi thuật toán × seed -> mean ± std (bảng dùng trực tiếp trong bài)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in summaries:
        key = (r.get("experiment", "default"), r.get("algo_tag"), r.get("algo"),
               r.get("antenna_mode", "ma"), r.get("N"), r.get("L"), r.get("mu_a"))
        groups[key].append(r)
    rows = []
    for (exp, tag, algo, mode, N, L, mu), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rs = _latest_per_seed(rs)
        row = {"experiment": exp, "algo_tag": tag, "algo": algo, "antenna_mode": mode,
               "N": N, "L": L, "mu_a": mu, "n_seeds": len(rs)}
        for m in METRICS:
            if any(m in r for r in rs):
                mu_, sd = _mean_std([r.get(m) for r in rs])
                row[f"{m}_mean"], row[f"{m}_std"] = mu_, sd
                row[f"{m}_pm"] = f"{mu_:.3f} ± {sd:.3f}" if not math.isnan(mu_) else ""
        rows.append(row)
    write_csv(out_path, rows)
    return rows


def build_sweep_table(sweeps: list[dict], out_path: Path) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in sweeps:
        sw, exp = r.get("sweep"), r.get("experiment") or "default"
        if exp in LEGACY_SWEEP_EXPS.get(sw, ()):
            exp = "default"                   # các job của lưới hội nghị cũ dùng tên kịch bản riêng
        fixed_n = None if sw == "N" else (r.get("N") or None)
        groups[(sw, exp, fixed_n, r.get("algo_tag"), r.get("algo"), r.get("antenna_mode", "ma"),
                float(r.get("x")))].append(r)
    rows = []
    for (sw, exp, n, tag, algo, mode, x), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rs = _latest_per_seed(rs)
        n_seeds = len(rs)
        row = {"sweep": sw, "experiment": exp, "N": n, "algo_tag": tag, "algo": algo, "antenna_mode": mode, "x": x,
               "n_seeds": n_seeds}
        for m in ("R_bar", "R_bar_raw", "R_end_block", "viol_rate", "dep_mean", "dep_min",
                  "margin_dB", "chi_mean", "data_inr_true_mean", "data_inr_est_mean"):
            if any(m in r for r in rs):
                row[f"{m}_mean"], row[f"{m}_std"] = _mean_std([r.get(m) for r in rs])
                # 1 seed (baseline không học, tất định) -> error bar = std giữa các episode
                if n_seeds == 1 and f"{m}_std" in rs[0] and rs[0][f"{m}_std"] not in ("", None):
                    row[f"{m}_std"] = float(rs[0][f"{m}_std"])
        rows.append(row)
    write_csv(out_path, rows)
    return rows


def plot_learning_compare(summaries: list[dict], train_logs: dict, fig_dir: Path,
                          experiment: str = "default", name: str | None = None) -> list[Path]:
    """Learning curve mean ± std qua seed (vùng tô), mỗi algo_tag 1 đường."""
    by_tag: dict[str, list[list[dict]]] = defaultdict(list)
    meta: dict[str, tuple[str, str]] = {}
    grouped = defaultdict(list)
    for r in summaries:
        if r.get("experiment", "default") == experiment and r.get("run_id") in train_logs:
            grouped[r["algo_tag"]].append(r)
    for tag, rs in grouped.items():
        for r in _latest_per_seed(rs):
            by_tag[tag].append(train_logs[r["run_id"]])
            meta[tag] = (r.get("algo"), r.get("antenna_mode", "ma"))
    if not by_tag:
        return []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for tag, logs in sorted(by_tag.items()):
        xc = _xcol(logs[0])
        n = min(len(l) for l in logs)
        x = np.array([logs[0][i][xc] for i in range(n)], dtype=float)
        Y = np.array([[l[i].get("reward", np.nan) for i in range(n)] for l in logs], dtype=float)
        Y = np.vstack([smooth(y) for y in Y])
        m, s = np.nanmean(Y, 0), (np.nanstd(Y, 0, ddof=1) if len(Y) > 1 else np.zeros(n))
        st = _style(*meta[tag])
        ax.plot(x, m, color=st["color"], ls=st["linestyle"], lw=2, label=f"{st['label']} ({len(Y)} seeds)")
        ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.15)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean reward per slot (bit/s/Hz)")
    ax.legend(loc="lower right")
    return save_fig(fig, fig_dir, f"F2_convergence_{name or experiment}")


def plot_bar(comparison: list[dict], fig_dir: Path, metric: str = "R_bar",
             experiment: str = "default", name: str | None = None) -> list[Path]:
    rows = [r for r in comparison if r.get("experiment") == experiment and f"{metric}_mean" in r
            and not math.isnan(float(r[f"{metric}_mean"]))]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(rows) + 2), 4))
    for i, r in enumerate(rows):
        st = _style(r["algo"], r.get("antenna_mode", "ma"))
        ax.bar(i, r[f"{metric}_mean"], yerr=r[f"{metric}_std"], capsize=4, color=st["color"],
               hatch="//" if r.get("antenna_mode") == "fpa" else None, edgecolor="black", alpha=0.85)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([_style(r["algo"], r.get("antenna_mode", "ma"))["label"] for r in rows],
                       rotation=30, ha="right")
    ax.set_ylabel(RATE_LABEL if metric == "R_bar" else metric)
    return save_fig(fig, fig_dir, f"F3_bar_{metric}_{name or experiment}")


def plot_time(comparison: list[dict], fig_dir: Path, experiment: str = "default",
              name: str | None = None) -> list[Path]:
    rows = [r for r in comparison if r.get("experiment") == experiment]
    if not any("train_time_s_mean" in r or "inference_time_ms_mean" in r for r in rows):
        return []
    labels = [_style(r["algo"], r.get("antenna_mode", "ma"))["label"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m, yl in ((axes[0], "train_time_s", "Training time (s)"),
                      (axes[1], "inference_time_ms", "Decision time per slot (ms)")):
        vals = [float(r.get(f"{m}_mean", float("nan"))) for r in rows]
        errs = [float(r.get(f"{m}_std", 0.0) or 0.0) for r in rows]
        cols = [_style(r["algo"], r.get("antenna_mode", "ma"))["color"] for r in rows]
        ax.bar(range(len(rows)), vals, yerr=errs, color=cols, capsize=3, edgecolor="black")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(yl)
        if m == "inference_time_ms" and any(math.isfinite(v) and v > 0 for v in vals):
            ax.set_yscale("log")
    return save_fig(fig, fig_dir, f"F4_time_{name or experiment}")


SWEEP_FIG = {"p_max": "F5_rate_vs_pmax", "N": "F6_rate_vs_N", "L": "F7_rate_vs_L",
             "mu_a": "F8_rate_vs_mu", "p_max_mao": "F12_mao_repro_rate_vs_pmax"}
AXIS_LABEL["p_max_mao"] = AXIS_LABEL["p_max"]


def plot_sweeps(sweep_rows: list[dict], fig_dir: Path) -> list[Path]:
    out: list[Path] = []
    by_sweep = defaultdict(list)
    sizes = defaultdict(set)
    for r in sweep_rows:
        sw, exp, n = r["sweep"], r.get("experiment") or "default", r.get("N")
        by_sweep[sw, exp, n].append(r)
        sizes[sw, exp].add(n)
    for (sw, exp, n), rows in by_sweep.items():
        context = "" if exp == "default" or sw == "p_max_mao" else f"_{exp}"
        if n is not None and (exp.startswith("monet") or len(sizes[sw, exp]) > 1):
            context += f"_N{n}"
        for metric, ylabel, suffix in (("R_bar", RATE_LABEL, ""),
                                       ("viol_rate", "Violation rate $\\Pr(P_w>p_{th})$", "_viol")):
            if not any(f"{metric}_mean" in r for r in rows):
                continue
            if metric == "viol_rate" and sw != "mu_a" and not exp.startswith("monet"):
                continue
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            by_tag: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_tag[r["algo_tag"]].append(r)
            for tag, rs in sorted(by_tag.items()):
                rs = sorted(rs, key=lambda r: r["x"])
                st = _style(rs[0]["algo"], rs[0].get("antenna_mode", "ma"))
                x = np.array([r["x"] for r in rs], dtype=float)
                y = np.array([r.get(f"{metric}_mean", np.nan) for r in rs], dtype=float)
                e = np.array([r.get(f"{metric}_std", 0.0) or 0.0 for r in rs], dtype=float)
                ax.errorbar(x, y, yerr=e, color=st["color"], ls=st["linestyle"], marker=st["marker"],
                            capsize=3, lw=1.6, ms=6, mfc="white" if rs[0].get("antenna_mode") == "fpa" else None,
                            label=st["label"])
            ax.set_xlabel(AXIS_LABEL.get(sw, sw))
            ax.set_ylabel(ylabel)
            ax.legend(ncol=2, fontsize=8)
            out += save_fig(fig, fig_dir, SWEEP_FIG.get(sw, f"sweep_{sw}") + context + suffix)
    return out


def compare(results: str | Path = DEFAULT_RESULTS_DIR, include_smoke: bool = False) -> dict:
    results = Path(results)
    fig_dir = results / "figures"
    summaries, sweeps, train_logs = _collect(results, include_smoke)
    comp = build_comparison(summaries, results / "comparison.csv")
    sw_rows = build_sweep_table(sweeps, results / "comparison_sweeps.csv") if sweeps else []
    figs = []
    experiments = sorted({r.get("experiment", "default") for r in summaries}) or ["default"]
    for exp in experiments:
        by_n = defaultdict(list)
        for r in summaries:
            if r.get("experiment", "default") == exp:
                by_n[r.get("N")].append(r)
        for n, rs in by_n.items():
            name = f"{exp}_N{n}" if n is not None and (exp.startswith("monet") or len(by_n) > 1) else exp
            rows = [r for r in comp if r.get("N") == n]
            figs += plot_learning_compare(rs, train_logs, fig_dir, exp, name)
            figs += plot_bar(rows, fig_dir, "R_bar", exp, name)
            figs += plot_time(rows, fig_dir, exp, name)
    figs += plot_sweeps(sw_rows, fig_dir)
    print(f"[plotter] {len(summaries)} run, {len(sweeps)} dòng sweep -> {len(figs)} file hình trong {fig_dir}")
    return {"comparison": comp, "sweeps": sw_rows, "figures": figs}


def main() -> None:
    try:
        from common.console import setup_utf8_stdout  # type: ignore
    except ImportError:
        from .console import setup_utf8_stdout
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=str, default=None, help="Vẽ hình cho 1 thư mục run")
    ap.add_argument("--compare", action="store_true", help="Vẽ so sánh toàn bộ results/")
    ap.add_argument("--results", type=str, default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--include_smoke", action="store_true")
    args = ap.parse_args()
    if args.run:
        for p in plot_run(args.run):
            print(p)
    if args.compare:
        compare(args.results, args.include_smoke)
    if not args.run and not args.compare:
        ap.print_help()


if __name__ == "__main__":
    main()
