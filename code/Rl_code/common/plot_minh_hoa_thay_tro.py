"""HÌNH MINH HỌA (không phải kết quả): hướng thầy–trò LÝ TƯỞNG so với E8 và baseline.

    python code/Rl_code/common/plot_minh_hoa_thay_tro.py --results ..\\code_v6\\results --flat_results results_conv32

Đường THẬT (đọc từ file):
  - E8 (LagPPO-MA, PGA tích hợp): eval_log.csv của các run lagppo_ma kịch bản default trong --results
    (bỏ 20261107_180002), mean ± std qua seed. TB 0/10/20/30 dBm, 32 episode.
  - Baseline không học (đường ngang): eval_sweep.csv trong --flat_results (32 episode, cùng giao thức eval_log).
    Thiếu --flat_results -> lấy từ --results (200 episode, LỆCH giao thức, có ghi trên chú thích).
  - BC thật (run 20261108_001134_bc_ma_seed0, code_v9): 4 điểm TB4 32 ep, gõ sẵn (GHI_CHU_KET_QUA.txt).
ĐƯỜNG GIẢ ĐỊNH (công thức, KHÔNG đọc file nào):
  - Thầy (gs_full) ≈ trung bình 5 điểm eval cuối của E8 (ở 200 ep gs_full = E8: 8.06 / 8.05).
  - Pha BC (0 -> --bc_steps M bước): R tăng từ --start lên --bc_end theo 1 - e^(-3s/S).
  - Pha PPO (--ppo_steps M bước): R = (thầy - gap) - (thầy - gap - bc_end)·e^(-(x - bc_steps)/tau).
  Mọi tham số in ra console và ghi vào chú thích hình.
Đầu ra: results_minh_hoa/MINH_HOA_thay_tro.(png|pdf). Hung-PPO/TD3 (≈ 0) không vẽ để giữ thang trục.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logger import read_csv  # noqa: E402
from common.paths import resolve_path  # noqa: E402
from common.plotter import _style, plt, save_fig  # noqa: E402

EXCLUDE = ("20261107_180002",)
BSUM_VALID_FROM = "20261107_140000"
FLAT = (("pga_hold", "ma"), ("fpa_wmmse", "fpa"), ("bsum_pda", "ma"), ("bsum_pda", "fpa"))
BC_REAL = [(0.0768, 5.27), (0.1536, 5.43), (0.2304, 5.58), (0.3072, 5.74)]   # (M bước, TB4 32 ep) — THẬT
P_POINTS = (0.0, 10.0, 20.0, 30.0)


def summaries(root: Path):
    for f in sorted(root.glob("*/*/summary.csv")):
        rows = read_csv(f)
        if not rows:
            continue
        s = rows[0]
        rid = str(s.get("run_id", f.parent.name))
        if str(s.get("is_smoke_test")) == "True" or (s.get("experiment") or "default") != "default":
            continue
        if any(x in rid for x in EXCLUDE) or (s.get("algo") == "bsum_pda" and rid[:15] < BSUM_VALID_FROM):
            continue
        yield f.parent, s


def e8_curve(root: Path):
    curves = []
    for d, s in summaries(root):
        if s.get("algo") == "lagppo" and s.get("antenna_mode") == "ma":
            rows = read_csv(d / "eval_log.csv")
            if rows:
                curves.append((np.array([float(r["env_steps"]) for r in rows]) / 1e6,
                               np.array([float(r["R_bar"]) for r in rows])))
    if not curves:
        raise SystemExit(f"không thấy run lagppo_ma default trong {root}")
    n = min(len(c[0]) for c in curves)
    Y = np.stack([c[1][:n] for c in curves])
    return curves[0][0][:n], Y.mean(0), (Y.std(0, ddof=1) if len(Y) > 1 else np.zeros(n)), len(Y)


def flat_level(root: Path, algo: str, mode: str):
    vals = []
    for d, s in summaries(root):
        if s.get("algo") == algo and s.get("antenna_mode") == mode:
            sw = {round(float(r["p_max_dBm"]), 3): float(r["R_bar"])
                  for r in read_csv(d / "eval_sweep.csv") if r.get("sweep") == "p_max"}
            if all(p in sw for p in P_POINTS):
                vals.append(float(np.mean([sw[p] for p in P_POINTS])))
    return vals[-1] if vals else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="../code_v6/results")
    ap.add_argument("--flat_results", default=None, help="baseline đánh giá 32 ep (results_conv32)")
    ap.add_argument("--out", default="results_minh_hoa")
    ap.add_argument("--start", type=float, default=4.0, help="[GIẢ ĐỊNH] R lúc bắt đầu BC")
    ap.add_argument("--bc_end", type=float, default=6.6, help="[GIẢ ĐỊNH] R cuối pha BC (thật: 5.74)")
    ap.add_argument("--bc_steps", type=float, default=0.3072, help="M bước pha BC (thật: 4 vòng × 76 800)")
    ap.add_argument("--ppo_steps", type=float, default=2.88, help="M bước pha PPO (= E8)")
    ap.add_argument("--tau", type=float, default=0.55, help="[GIẢ ĐỊNH] hằng số thời gian pha PPO (M bước)")
    ap.add_argument("--gap", type=float, default=0.03, help="[GIẢ ĐỊNH] khoảng hở cuối so với thầy")
    args = ap.parse_args()

    res = resolve_path(args.results)
    x8, m8, s8, n8 = e8_curve(res)
    teacher = float(m8[-5:].mean())
    flat_root = resolve_path(args.flat_results) if args.flat_results else res
    proto = "32 ep" if args.flat_results else "200 ep, lệch giao thức"

    # đường giả định
    xb = np.linspace(0, args.bc_steps, 30)
    yb = args.start + (args.bc_end - args.start) * (1 - np.exp(-3 * xb / args.bc_steps)) / (1 - math.exp(-3))
    xp = np.linspace(args.bc_steps, args.bc_steps + args.ppo_steps, 200)
    tgt = teacher - args.gap
    yp = tgt - (tgt - args.bc_end) * np.exp(-(xp - args.bc_steps) / args.tau)
    xi, yi = np.concatenate([xb, xp]), np.concatenate([yb, yp])

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.axvspan(0, args.bc_steps, color="#f3e8c8", alpha=0.6, lw=0)
    ax.text(args.bc_steps / 2, 0.97, "BC", transform=ax.get_xaxis_transform(), ha="center", va="top")
    st = _style("lagppo", "ma")
    ax.plot(x8, m8, color=st["color"], marker="D", ms=4, lw=2, label=f"E8, PGA tích hợp (THẬT, {n8} seed)")
    if n8 > 1:
        ax.fill_between(x8, m8 - s8, m8 + s8, color=st["color"], alpha=0.18, lw=0)
    ax.axhline(teacher, color="#bcbd22", ls=(0, (6, 3)), lw=1.6,
               label=f"Thầy gs_full ≈ {teacher:.2f} (xấp xỉ = E8)")
    for algo, mode in FLAT:
        v = flat_level(flat_root, algo, mode)
        if v is None:
            print(f"  thiếu {algo}_{mode} trong {flat_root}")
            continue
        sb = _style(algo, mode)
        ax.axhline(v, color=sb["color"], ls=sb["linestyle"], lw=1.3, label=f"{sb['label']} {v:.2f} (THẬT, {proto})")
        print(f"  {algo}_{mode}: {v:.3f}")
    bx, by = zip(*BC_REAL)
    ax.plot(bx, by, color="#d62728", marker="o", ms=5, lw=1.8, label="BC thực tế, 4 vòng (THẬT)")
    ax.plot(xi, yi, color="#777777", ls=(0, (5, 3)), lw=2.2, label="Thầy–trò LÝ TƯỞNG (GIẢ ĐỊNH)")
    ax.set_xlabel("Environment steps ($\\times 10^6$)")
    ax.set_ylabel("$\\bar R$ avg. over 0/10/20/30 dBm (bit/s/Hz)")
    ax.set_xlim(0, args.bc_steps + args.ppo_steps)
    ax.set_title("MINH HỌA – KHÔNG PHẢI KẾT QUẢ (đường xám là giả định)", color="#c00000", fontsize=11)
    ax.text(0.99, 0.02, f"giả định: start {args.start}, bc_end {args.bc_end}, tau {args.tau} M, gap {args.gap}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8)
    paths = save_fig(fig, resolve_path(args.out), "MINH_HOA_thay_tro")
    print(f"thầy ≈ {teacher:.3f} | E8 cuối {m8[-1]:.3f} | lý tưởng cuối {yi[-1]:.3f} | BC thật cuối 5.74")
    print("->", ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
