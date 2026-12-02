"""Hình hội tụ: agent đề xuất (E8) so với baseline, bản MA (nét liền) và FPA (nét đứt) — CLAUDE.md 5.5 (hình 2).

    python code/Rl_code/common/plot_convergence.py
    python code/Rl_code/common/plot_convergence.py --results results --experiment default \
        --algos lagppo,hung_ppo,hung_td3,pga_hold,fpa_wmmse,bsum_pda --exclude 20261107_180002

Trục x: số bước môi trường (×10^6) — PPO và TD3 có nhịp cập nhật khác nhau nên không dùng iteration.
Trục y: R̄ trung bình trên các mức p_max đánh giá trong lúc train (mặc định 0/10/20/30 dBm, 32 episode,
        eval_log.csv). Thuật toán có học: mean ± std qua các seed (vùng tô). Thuật toán KHÔNG học
        (PGA-hold, FPA-WMMSE, BSUM-PDA, FPA-PDA): đường ngang = R̄ trung bình cùng các mức p_max lấy từ
        eval_sweep.csv. CÙNG GIAO THỨC: eval_log dùng 32 episode ĐẦU của tập đánh giá, còn đánh giá cuối
        dùng 200 -> nên chạy baseline với eval.n_eval_ep_final=32 vào một thư mục riêng rồi trỏ
        --flat_results tới đó (lệnh trong GHI_CHU_KET_QUA.txt). Không có --flat_results -> dùng 200 episode
        (lệch giao thức, chỉ để xem nhanh).
Mặc định KHÔNG vẽ gs_full, PGA (bản đi mọi slot) và PGA-oracle (tác giả chốt 2026-11-08: chỉ giữ PGA-hold).
Đầu ra: results/figures/F2_convergence_<experiment>.png (300 dpi) + .pdf và convergence_<experiment>.csv
(số liệu đã vẽ, để dựng lại hình).
Với MONET, --N chọn số anten (mặc định 6). Nếu dùng --flat_results, các đường ngang phải
được đo trên cùng tập validation của agent, gồm cùng seed base và cùng số episode.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.logger import read_csv, write_csv  # type: ignore
    from common.make_table1 import DEFAULT_EXCLUDE, LEARNED, N_EXPERIMENTS, _collect  # type: ignore
    from common.paths import DEFAULT_RESULTS_DIR, resolve_path  # type: ignore
    from common.plotter import RATE_LABEL, _style, plt, save_fig, smooth  # type: ignore
else:
    from .logger import read_csv, write_csv
    from .make_table1 import DEFAULT_EXCLUDE, LEARNED, N_EXPERIMENTS, _collect
    from .paths import DEFAULT_RESULTS_DIR, resolve_path
    from .plotter import RATE_LABEL, _style, plt, save_fig, smooth

DEFAULT_ALGOS = "lagppo,hung_ppo,hung_td3,pga_hold,fpa_wmmse,bsum_pda"


def _runs(results: Path, experiment: str, antennas: int | None, exclude: tuple[str, ...]) -> list[dict]:
    selected = [({"algo": a, "mode": m, "N": n, **r})
                for (a, m, exp, n, _), r in _collect(results, exclude).items()
                if exp == experiment and (antennas is None or n == antennas)]
    if antennas is None and len({r["N"] for r in selected}) > 1:
        raise ValueError(f"Kịch bản {experiment} có nhiều mức N, hãy chọn --N")
    return selected


def _curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    rows = read_csv(run_dir / "eval_log.csv")
    if not rows:
        return None
    x = np.array([float(r["env_steps"]) for r in rows])
    y = np.array([float(r["R_bar"]) for r in rows])
    return x, y


def _flat(run_dir: Path, p_points: list[float]) -> float | None:
    """R̄ trung bình trên các mức p_max của eval_log, lấy từ eval_sweep (thuật toán không học)."""
    rows = [r for r in read_csv(run_dir / "eval_sweep.csv") if r.get("sweep") == "p_max"]
    vals = {round(float(r["p_max_dBm"]), 3): float(r["R_bar"]) for r in rows}
    got = [vals[round(p, 3)] for p in p_points if round(p, 3) in vals]
    return float(np.mean(got)) if len(got) == len(p_points) else None


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--experiment", default="default")
    ap.add_argument("--N", "--n", dest="antennas", type=int, help="số anten (MONET mặc định 6)")
    ap.add_argument("--algos", help="danh sách thuật toán, phân cách bằng dấu phẩy")
    ap.add_argument("--modes", default="ma,fpa")
    ap.add_argument("--flat_results", default=None,
                    help="thư mục results chứa baseline KHÔNG học đánh giá 32 episode (cùng giao thức eval_log)")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE), help="chuỗi con của run_id cần bỏ")
    ap.add_argument("--p_points", default="0,10,20,30", help="mức p_max của eval_log (dBm)")
    ap.add_argument("--smooth", type=float, default=0.0, help="cửa sổ làm mượt (tỉ lệ độ dài), 0 = tắt")
    ap.add_argument("--legend", choices=["bottom", "right", "inside"], default="bottom")
    args = ap.parse_args(argv)

    results = resolve_path(args.results)
    is_monet = args.experiment.startswith("monet")
    antennas = args.antennas if args.antennas is not None else (6 if is_monet else dict(N_EXPERIMENTS).get(args.experiment))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    exclude = tuple(x.strip() for x in args.exclude.split(",") if x.strip())
    p_points = [float(p) for p in args.p_points.split(",")]
    try:
        runs = _runs(results, args.experiment, antennas, exclude)
        flat = _runs(resolve_path(args.flat_results), args.experiment, antennas, exclude) if args.flat_results else []
    except ValueError as exc:
        ap.error(str(exc))
    if args.algos is None and is_monet:
        algos = {r["algo"] for r in runs + flat}
    else:
        algos = {a.strip() for a in (args.algos or DEFAULT_ALGOS).split(",") if a.strip()}
    if args.flat_results:
        runs = [r for r in runs if r["algo"] in LEARNED] + [r for r in flat if r["algo"] not in LEARNED]
    else:
        print("[plot_convergence] CẢNH BÁO: đường ngang baseline lấy từ đánh giá 200 episode, còn đường "
              "học lấy 32 episode (eval_log) -> lệch giao thức. Dùng --flat_results.")

    runs = [r for r in runs if r["algo"] in algos and r["mode"] in modes]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["algo"], r["mode"])].append(r)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    table: list[dict] = []
    x_max = 0.0
    flats: list[tuple[tuple[str, str], float, list[str]]] = []
    order = [a for a in DEFAULT_ALGOS.split(",") if a in algos] + sorted(algos - set(DEFAULT_ALGOS.split(",")),
                                                                         key=lambda a: (a != "qppo", a))
    for algo in order:
        for mode in modes:
            g = groups.get((algo, mode))
            if not g:
                continue
            st = _style(algo, mode)
            if algo in LEARNED:
                curves = [c for c in (_curve(r["dir"]) for r in g) if c is not None]
                if not curves:
                    continue
                n = min(len(c[0]) for c in curves)                     # cắt về độ dài chung
                x = curves[0][0][:n]
                Y = np.stack([c[1][:n] for c in curves])
                if args.smooth > 0:
                    Y = np.stack([smooth(y, args.smooth) for y in Y])
                m, s = Y.mean(0), (Y.std(0, ddof=1) if len(Y) > 1 else np.zeros(n))
                lab = st["label"] + (f" ({len(Y)} seeds)" if len(Y) > 1 else "")
                ax.plot(x / 1e6, m, color=st["color"], ls=st["linestyle"], marker=st["marker"],
                        markevery=max(1, n // 6), ms=5, lw=1.8, label=lab)
                if len(Y) > 1:
                    ax.fill_between(x / 1e6, m - s, m + s, color=st["color"], alpha=0.18, lw=0)
                x_max = max(x_max, float(x[-1]))
                for i in range(n):
                    table.append({"algo": algo, "mode": mode, "env_steps": x[i], "R_bar_mean": m[i],
                                  "R_bar_std": s[i], "n_seeds": len(Y),
                                  "run_ids": ";".join(r["run_id"] for r in g)})
            else:
                vals = [v for v in (_flat(r["dir"], p_points) for r in g) if v is not None]
                if vals:
                    flats.append(((algo, mode), float(np.mean(vals)), [r["run_id"] for r in g]))
    for (algo, mode), v, ids in flats:
        st = _style(algo, mode)
        ax.axhline(v, color=st["color"], ls=st["linestyle"], lw=1.4, label=st["label"])
        table.append({"algo": algo, "mode": mode, "env_steps": "", "R_bar_mean": v, "R_bar_std": "",
                      "n_seeds": len(ids), "run_ids": ";".join(ids)})

    if not table:
        print(f"[plot_convergence] không có run nào cho experiment={args.experiment} trong {results}")
        return []
    ax.set_xlabel("Environment steps ($\\times 10^6$)")
    ax.set_ylabel(RATE_LABEL.replace("$\\bar R$", "$\\bar R$ (avg. over $p_{\\max}$)"))
    if x_max > 0:
        ax.set_xlim(0, x_max / 1e6 * 1.02)
    ax.set_ylim(bottom=0)
    if args.legend == "bottom":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    elif args.legend == "right":
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    else:
        ax.legend(loc="best")
    fig_dir = results / "figures"
    context = args.experiment
    if is_monet or args.antennas is not None:
        context += f"_N{antennas}"
    for row in table:
        row.update(experiment=args.experiment, N=antennas if antennas is not None else runs[0]["N"])
    prefix = "F2_validation_convergence" if is_monet else "F2_convergence"
    paths = save_fig(fig, fig_dir, f"{prefix}_{context}")
    write_csv(fig_dir / f"convergence_{context}.csv", table)

    # báo thiếu cặp MA/FPA để người dùng biết cần chạy thêm gì
    have = {(t["algo"], t["mode"]) for t in table}
    expect = {("lagppo", "ma"), ("lagppo", "fpa"), ("pga_hold", "ma"), ("fpa_wmmse", "fpa"),
              ("bsum_pda", "ma"), ("bsum_pda", "fpa"), ("hung_ppo", "ma"), ("hung_td3", "ma")}
    missing = sorted(e for e in expect if e[0] in algos and e[1] in modes and e not in have)
    for (algo, mode), v, ids in flats:
        print(f"  {algo}_{mode:3s} (không học): R̄ TB = {v:.3f}  [{', '.join(ids)}]")
    for (algo, mode), g in sorted(groups.items()):
        if algo in LEARNED:
            last = [t for t in table if t["algo"] == algo and t["mode"] == mode and t["env_steps"] != ""]
            if last:
                print(f"  {algo}_{mode:3s} (học, {last[-1]['n_seeds']} seed): R̄ TB cuối = "
                      f"{last[-1]['R_bar_mean']:.3f} ± {float(last[-1]['R_bar_std']):.3f}")
    print(f"[plot_convergence] {len(runs)} run -> {', '.join(str(p) for p in paths)}")
    if missing:
        print(f"[plot_convergence] CHƯA CÓ: {', '.join(a + '_' + m for a, m in missing)}")
    return paths


if __name__ == "__main__":
    main()
