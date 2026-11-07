"""Chẩn đoán BSUM-PDA (2026-11-07) — vì sao R_bar thấp bất thường (0.21 @0 dBm vs FPA-WMMSE 0.62) và
anten gần như không di chuyển (eta_mov = 1.00). KHÔNG ghi leaderboard, chỉ in bảng + CSV.

Phần A — chất lượng BEAMFORMER tại vị trí cố định (lưới FPA, block đầu, cùng kênh với đánh giá chính):
    ZF_init        : khởi tạo của Mao (ZF, giảm công suất tới leakage ước lượng = p_th)
    PDA_1          : 1 lần Alg. 1 (phi, beta lấy từ ZF) — đúng như mỗi slot của policy dùng
    PDA_M          : M_max vòng (phi, beta) <-> Alg. 1 = FPA-PDA của Mao
    PDA_noCovert   : PDA_M với p_th = vô cùng -> kiểm tra riêng phần tối ưu rate của PDA
    WMMSE_nonrob   : WMMSE của env nhưng Sigma = 0 (không robust CSI người dùng)
    WMMSE_env      : WMMSE của env (= FPA-WMMSE / agent, mu_w = mu_ref)
  Mỗi dòng: công suất/p_max, leakage ước lượng/p_th, leakage robust/p_th, chi, rate ước lượng,
  rate thật trước chi, rate thật sau chi, rate covert (slot vi phạm = 0), tỉ lệ vi phạm.
  Đọc: PDA_noCovert << WMMSE_nonrob ở 0 dBm -> lỗi/thiếu hội tụ trong PDA;
       PDA_M ≈ WMMSE_nonrob nhưng << WMMSE_env -> do thiết kế không robust của Mao (không phải lỗi).

Phần B — bước SCA vị trí (Alg. 2) trong solve_block tại block đầu:
    độ dịch mỗi lần gọi SCA (lambda), thay đổi f (hàm con (19a), âm = tốt), leakage sau bước / p_th,
    độ dịch tổng ||T* - T0|| so với đích PGA của env ||T^PGA - T0||, rate ước lượng trước/sau.
    Thêm: bước Newton dự đoán |grad f| / lambda_max(H_f) với cận Mao (mao=True) và cận chặt (mao=False).
  Đọc: bước SCA ~1e-3 lambda trong khi PGA đi ~0.25 lambda -> cận độ cong Mao quá lỏng -> anten đứng yên.

Chạy (máy chạy, từ thư mục gốc dự án):
    python code/base_line_code/bsum_pda/diag_bsum.py                                  # 0,10,30 dBm, 8 ep, cvxpy
    python code/base_line_code/bsum_pda/diag_bsum.py --p_list 0,30 --n_ep 4 --solver dykstra
    python code/base_line_code/bsum_pda/diag_bsum.py --skip_sca                       # chỉ phần A (nhanh)
Kết quả: console + results/diag/bsum_<YYYYmmdd_HHMMSS>.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402

import torch  # noqa: E402

import bsum_pda.policy as pol_mod  # noqa: E402
import bsum_pda.sca as sca_mod  # noqa: E402
from bsum_pda.pda import pda_beamformer, phi_beta, zf_covert_init  # noqa: E402
from bsum_pda.policy import BSUMPDAPolicy  # noqa: E402
from common.config_manager import load_config  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import write_csv  # noqa: E402
from common.run_manager import results_root  # noqa: E402
from common.seed import resolve_device, set_global_seed  # noqa: E402
from envs import CovertMAEnv  # noqa: E402
from envs.beamforming import project_power, sinr, wmmse  # noqa: E402
from envs.covert import leakage_true, rescale_chi, robust_leakage_amp  # noqa: E402


def _rate(Hc: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return torch.log2(1.0 + sinr(Hc, W)).sum(-1)


def eval_W(env, est: dict, tr: dict, W: torch.Tensor) -> dict:
    """Đánh giá một beamformer giống hệt bước 2–4 của env.step_controls (margin 0)."""
    p_th = env.p_th
    W = project_power(W.to(torch.complex128), env.p_max)
    pw = (W.abs() ** 2).sum((-1, -2)) / env.p_max
    leak_est = leakage_true(W, est["h0"]) / p_th
    leak_rob = robust_leakage_amp(W, est["h0"], est["F0"], est["eps_g"]) ** 2 / p_th
    Wc, chi = rescale_chi(W, est["h0"], est["F0"], est["eps_g"], torch.full_like(env.p_max, p_th))
    r_true_chi = _rate(tr["Hc"], Wc)
    viol = leakage_true(Wc, tr["h0"]) > p_th * (1 + 1e-9)
    r_cov = torch.where(viol, torch.zeros_like(r_true_chi), r_true_chi)
    f = lambda x: float(x.double().mean())  # noqa: E731
    return {"pow_ratio": f(pw), "leak_est_ratio": f(leak_est), "leak_rob_ratio": f(leak_rob),
            "chi": f(chi), "rate_est": f(_rate(est["Hc"], W)), "rate_true": f(_rate(tr["Hc"], W)),
            "rate_true_chi": f(r_true_chi), "rate_covert": f(r_cov), "viol": f(viol)}


def pda_outer(pol: BSUMPDAPolicy, env, Hc, h0, W, p_th: float, M: int) -> torch.Tensor:
    """M vòng (phi, beta) <-> Alg. 1 tại vị trí cố định (FPA-PDA của Mao)."""
    for _ in range(M):
        phi, beta = phi_beta(Hc, W)
        W = pda_beamformer(Hc, h0, W, phi, beta, env.p_max, p_th, pol.rho0, pol.kappa, pol.S_max, pol.tol)
    return W


def part_a(cfg, env, pol, p) -> list[dict]:
    est, tr = env.estimates(), env.truth()
    Hc, h0 = est["Hc"], est["h0"]
    W_zf = zf_covert_init(Hc, h0, env.p_max, env.p_th)
    phi, beta = phi_beta(Hc, W_zf)
    W_pda1 = pda_beamformer(Hc, h0, W_zf, phi, beta, env.p_max, env.p_th, pol.rho0, pol.kappa, pol.S_max, pol.tol)
    W_pdaM = pda_outer(pol, env, Hc, h0, W_zf, env.p_th, pol.M_max)
    W_zf_free = zf_covert_init(Hc, h0, env.p_max, 1e30)
    W_free = pda_outer(pol, env, Hc, h0, W_zf_free, 1e30, pol.M_max)
    zeros = torch.zeros_like(est["Sigma_k"])
    W_wn = wmmse(est["H"], zeros, est["G0"], est["mu_ref"], env.p_max, env.wmmse_iters, env.bisection_steps)
    W_we = wmmse(est["H"], est["Sigma_k"], est["G0"], est["mu_ref"], env.p_max, env.wmmse_iters,
                 env.bisection_steps)
    rows = []
    for name, W in [("ZF_init", W_zf), ("PDA_1", W_pda1), ("PDA_M", W_pdaM), ("PDA_noCovert", W_free),
                    ("WMMSE_nonrob", W_wn), ("WMMSE_env", W_we)]:
        rows.append({"part": "A_beamformer", "p_max_dBm": p, "name": name, **eval_W(env, est, tr, W)})
    return rows


def part_b(cfg, env, pol, p) -> list[dict]:
    calls: list[dict] = []
    orig = pol_mod.sca_update_antenna

    def wrapped(T, n, W, phi, beta, rho, g, mask, p_th, A, d_min, n_dykstra=50, solver="dykstra"):
        Tn = orig(T, n, W, phi, beta, rho, g, mask, p_th, A, d_min, n_dykstra, solver=solver)
        d = torch.linalg.vector_norm(Tn[:, n] - T[:, n], dim=-1)
        f0, _ = sca_mod.f_and_g(T, W, phi, beta, rho, g, mask)
        f1, g1 = sca_mod.f_and_g(Tn, W, phi, beta, rho, g, mask)
        calls.append({"step_mean": float(d.mean()), "step_max": float(d.max()),
                      "df_mean": float((f1 - f0).mean()), "g_after_max": float((g1 / p_th).max())})
        return Tn

    T0 = env.T.detach().clone()
    est = env.estimates()
    # bước Newton dự đoán tại T0 cho anten 0, W = PDA_M (như vòng đầu của Alg. 2)
    W = pda_outer(pol, env, est["Hc"], est["h0"], zf_covert_init(est["Hc"], est["h0"], env.p_max, env.p_th),
                  env.p_th, 1)
    phi, beta = phi_beta(est["Hc"], W)
    b = env.block_idx
    rho, g, mask = env.geo.rho_hat, env.blocks.g_hat[:, b], env.geo.path_mask
    gf, _, _, _ = sca_mod._grads(T0, 0, W, phi, beta, rho, g, mask)
    pred = {}
    for tag, mao in (("mao", True), ("tight", False)):
        Hf, _ = sca_mod.curvature_matrices(T0, 0, W, phi, beta, rho, g, mask, mao=mao)
        lam = torch.linalg.eigvalsh(Hf)[..., -1].clamp_min(1e-300)
        pred[f"newton_step_{tag}"] = float((torch.linalg.vector_norm(gf, dim=-1) / lam).mean())
    pred["grad_f_norm"] = float(torch.linalg.vector_norm(gf, dim=-1).mean())

    pol_mod.sca_update_antenna = wrapped
    t0 = time.perf_counter()
    try:
        T_star, W_star = pol.solve_block(env)
    finally:
        pol_mod.sca_update_antenna = orig
    t_solve = time.perf_counter() - t0
    disp = torch.linalg.vector_norm(T_star - T0, dim=-1)                        # [B,N]
    tpga = getattr(env, "_tpga", None)
    d_pga = float(torch.linalg.vector_norm(tpga - T0, dim=-1).mean()) if tpga is not None else float("nan")
    Hc_s, _ = pol._est(env, T_star)
    rows = [{"part": "B_sca", "p_max_dBm": p, "name": f"call{i:02d}", **c} for i, c in enumerate(calls)]
    rows.append({"part": "B_summary", "p_max_dBm": p, "name": "solve_block",
                 "n_sca_calls": len(calls), "solve_time_s": t_solve,
                 "disp_Tstar_mean": float(disp.mean()), "disp_Tstar_max": float(disp.max()),
                 "disp_pga_target_mean": d_pga,
                 "rate_est_T0": float(_rate(est["Hc"], project_power(W, env.p_max)).mean()),
                 "rate_est_Tstar": float(_rate(Hc_s, project_power(W_star, env.p_max)).mean()), **pred})
    return rows


def main(argv: list[str] | None = None) -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(_paths.CONFIG_DIR / "bsum_pda.yaml"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--p_list", default="0,10,30")
    ap.add_argument("--n_ep", type=int, default=8, help="số instance song song (cùng kênh eval_seed_base)")
    ap.add_argument("--solver", default=None, help="cvxpy | dykstra (mặc định theo config)")
    ap.add_argument("--skip_sca", action="store_true", help="bỏ phần B (nhanh)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    if args.solver:
        cfg.setdefault("bsum", {})["solver"] = args.solver
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    set_global_seed(0)
    seed_base = int(cfg["eval"].get("eval_seed_base", 100000))
    ps = [float(x) for x in args.p_list.split(",")]
    safe_print(f"== diag_bsum | device={device} | B={args.n_ep} | p={ps} | solver={cfg['bsum'].get('solver')}")

    rows: list[dict] = []
    for p in ps:
        env = CovertMAEnv(cfg, n_envs=args.n_ep, device=device, seed=0)
        env.reset(seed=seed_base, p_max_dBm=p, mu_a=0.0)
        pol = BSUMPDAPolicy(cfg, device)
        ra = part_a(cfg, env, pol, p)
        rows += ra
        safe_print(f"\n-- A: beamformer tại lưới FPA, p_max = {p:g} dBm --")
        safe_print(f"  {'name':<13} {'P/pmax':>7} {'Lest/pth':>9} {'Lrob/pth':>9} {'chi':>6} {'R_est':>7} "
                   f"{'R_true':>7} {'R_chi':>7} {'R_cov':>7} {'viol':>5}")
        for r in ra:
            safe_print(f"  {r['name']:<13} {r['pow_ratio']:7.3f} {r['leak_est_ratio']:9.3g} "
                       f"{r['leak_rob_ratio']:9.3g} {r['chi']:6.3f} {r['rate_est']:7.3f} {r['rate_true']:7.3f} "
                       f"{r['rate_true_chi']:7.3f} {r['rate_covert']:7.3f} {r['viol']:5.2f}")
        if args.skip_sca:
            continue
        rb = part_b(cfg, env, pol, p)
        rows += rb
        s = rb[-1]
        st = [r for r in rb if r["part"] == "B_sca"]
        safe_print(f"-- B: SCA vị trí (solve_block), p_max = {p:g} dBm --")
        safe_print(f"  {s['n_sca_calls']} lần gọi SCA trong {s['solve_time_s']:.1f} s | bước TB/lần "
                   f"{sum(r['step_mean'] for r in st) / max(1, len(st)):.2e} λ, lớn nhất "
                   f"{max((r['step_max'] for r in st), default=0.0):.2e} λ | Δf TB "
                   f"{sum(r['df_mean'] for r in st) / max(1, len(st)):.3e} | leakage sau bước max "
                   f"{max((r['g_after_max'] for r in st), default=0.0):.3g}·p_th")
        safe_print(f"  ||T*-T0|| TB {s['disp_Tstar_mean']:.3e} λ (max {s['disp_Tstar_max']:.3e}) | "
                   f"đích PGA ||T^PGA-T0|| TB {s['disp_pga_target_mean']:.3e} λ")
        safe_print(f"  bước Newton dự đoán: cận Mao {s['newton_step_mao']:.2e} λ | cận chặt "
                   f"{s['newton_step_tight']:.2e} λ | ||grad f|| {s['grad_f_norm']:.3e}")
        safe_print(f"  rate ước lượng: T0 {s['rate_est_T0']:.3f} -> T* {s['rate_est_Tstar']:.3f}")

    out = results_root(cfg) / "diag" / f"bsum_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)
    safe_print(f"\n-> {out}")


if __name__ == "__main__":
    main()
