"""Đánh giá DÙNG CHUNG cho model đề xuất và mọi baseline (cùng kịch bản, cùng realization kênh).

Giao thức (07_experiment_plan.md mục 3):
- Mỗi điểm (p_max, mu_a): `eval_batch` instance song song × ceil(n_ep / eval_batch) episode NỐI TIẾP;
  episode j dùng reset(seed = eval_seed_base + j) -> mọi thuật toán gặp CÙNG kênh.
- Episode đầu của mỗi điểm bắt đầu từ lưới FPA; các episode sau giữ vị trí (keep_positions).
- Metric chính R_bar: trung bình sum rate hiệu dụng; với eval.rate_metric = covert, slot vi phạm
  covert thật (P_w^true > p_th) được tính rate = 0 (xem DEVIATIONS); R_bar_raw = không trừ.

Policy là object có:
    act(env, obs) -> Tensor action [B, act_dim]  hoặc  dict điều khiển cho env.step_controls(...)
    (tùy chọn) begin_point(env, point), reset_episode(env), tune(cfg, point, device)
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Callable

import torch

from common.best_tracker import update_leaderboard
from common.config_manager import add_common_args, config_from_args, get_by_dotted, set_by_dotted
from common.console import safe_print, setup_utf8_stdout
from common.logger import write_csv
from common.plotter import plot_run
from common.run_manager import RunDir, algo_tag, results_root
from common.seed import resolve_device, set_global_seed
from common.timer import Timer, fmt_hms
from envs import CovertMAEnv


class NetPolicy:
    """Bọc một hàm obs -> action (mạng đã train)."""

    def __init__(self, act_fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.act_fn = act_fn

    def act(self, env, obs):
        return self.act_fn(obs)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_point(cfg: dict, policy, p_max_dBm: float, mu_a: float, n_episodes: int,
                   device: torch.device, seed_base: int | None = None, timing: bool = True,
                   do_tune: bool = True) -> dict:
    """Chạy n_episodes ở một điểm (p_max, mu_a). Trả về dict metric."""
    ev = cfg["eval"]
    seed_base = int(ev.get("eval_seed_base", 100000)) if seed_base is None else int(seed_base)
    B = max(1, min(int(ev.get("eval_batch", 50)), int(n_episodes)))
    n_seq = int(math.ceil(n_episodes / B))
    point = {"p_max_dBm": float(p_max_dBm), "mu_a": float(mu_a)}
    if do_tune and hasattr(policy, "tune"):
        policy.tune(cfg, point, device)
    sampling = ev.get("channel_sampling", "native")
    if sampling not in ("native", "cpu"):
        raise ValueError("eval.channel_sampling phải là native hoặc cpu")
    env = CovertMAEnv(cfg, n_envs=B, device=device, seed=0,
                      sampling_device="cpu" if sampling == "cpu" else None)
    env.timing = timing
    env.profile_stages = timing and bool(ev.get("profile_stages", False))
    robust_diagnostics = bool(ev.get("robust_diagnostics", False))
    env.record_unscaled_rate = robust_diagnostics
    # baseline không đọc obs (PGA, BSUM, FPA-WMMSE): không tính gradient/đích PGA trong state
    # -> không làm chậm và không cộng oan vào inference_time_ms (v4)
    env.skip_obs_features = not getattr(policy, "needs_obs", True)
    if hasattr(policy, "begin_point"):
        policy.begin_point(env, point)
    covert_metric = ev.get("rate_metric", "covert") == "covert"

    # eval.timing_warmup_ep (mặc định 0): số lượt batch chạy TRƯỚC (seed seed_base-1, -2, ...) rồi bỏ toàn bộ
    # số đo -> loại thời gian khởi động CUDA/cvxpy khỏi inference_time_ms. Chỉ dùng cho lần đo thời gian
    # (measure_inference.py); rate của lần đo đó không dùng cho bảng.
    n_warm = int(ev.get("timing_warmup_ep", 0)) if timing else 0
    for j in range(-n_warm, n_seq):
        if j == -n_warm or j == 0:                               # (khởi tạo lại) mọi bộ cộng dồn
            t_start = time.perf_counter()
            pol_time, bf_time, n_inst_steps = 0.0, 0.0, 0
            pga_time, wmmse_time, chi_time = 0.0, 0.0, 0.0
            ep_R, ep_Rraw = [], []
            chi_samples = []
            sums = {k: torch.zeros((), dtype=torch.float64, device=device) for k in
                    ("viol", "cost", "chi", "margin", "eta", "rep", "muw", "dep", "dep_n", "end", "end_n", "n",
                     "inr_true", "inr_est", "chi_rate_loss")}
            dep_min = torch.full((), float("inf"), dtype=torch.float64, device=device)
        active = min(B, n_episodes - j * B)
        s = slice(0, active)
        obs = env.reset(seed=seed_base + j, p_max_dBm=p_max_dBm, mu_a=mu_a)
        if hasattr(policy, "reset_episode"):
            policy.reset_episode(env)
        accR = torch.zeros(B, dtype=torch.float64, device=device)
        accRraw = torch.zeros(B, dtype=torch.float64, device=device)
        for _ in range(env.N_s):
            if env.profile_stages:
                # Đích PGA của slot này đã được tính khi tạo observation hiện tại.
                pga_time += env.last_pga_target_time
                current_grad_time = env.last_grad_time
            if timing:
                _sync(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                ctrl = policy.act(env, obs)
            if timing:
                _sync(device)
            pol_time += time.perf_counter() - t0
            with torch.no_grad():
                if isinstance(ctrl, dict):
                    obs, r, c, done, info = env.step_controls(**ctrl)
                else:
                    obs, r, c, done, info = env.step(ctrl)
            if env.profile_stages:
                # Thay thời gian gradient của observation kế tiếp bằng gradient vừa dùng.
                bf_time += (env.last_bf_time - env.last_grad_time) + current_grad_time
                wmmse_time += env.last_wmmse_time
                chi_time += env.last_chi_time
            elif timing:
                bf_time += env.last_bf_time
            n_inst_steps += B
            Rc = info["R_sum_covert"] if covert_metric else info["R_sum"]
            accR += Rc
            accRraw += info["R_sum"]
            sums["viol"] += info["viol"][s].double().sum()
            sums["cost"] += c[s].double().sum()
            sums["chi"] += info["chi"][s].sum()
            if robust_diagnostics:
                chi_samples.append(info["chi"][s])
                sums["chi_rate_loss"] += (info["R_sum_before_chi"][s] - info["R_sum"][s]).sum()
            sums["margin"] += info["margin_dB"][s].sum()
            sums["eta"] += info["eta_mov"][s].sum()
            sums["rep"] += info["rep_frac"][s].sum()
            sums["muw"] += info["mu_w_log10_rel"][s].sum()
            sums["n"] += active
            if env.data_jamming:
                sums["inr_true"] += (info["data_noise_true"][s].mean(-1) - 1.0).sum()
                sums["inr_est"] += (info["data_noise_est"][s].mean(-1) - 1.0).sum()
            valid = info["dep_valid"][s]
            dep = info["dep"][s]
            sums["dep"] += torch.where(valid, dep, torch.zeros_like(dep)).sum()
            sums["dep_n"] += valid.double().sum()
            if valid.any():
                dep_min = torch.minimum(dep_min, dep[valid].min())
            if info["block_end"]:
                sums["end"] += Rc[s].sum()
                sums["end_n"] += active
        ep_R.append(accR / env.N_s)
        ep_Rraw.append(accRraw / env.N_s)
    R = torch.cat(ep_R)[:n_episodes]
    Rraw = torch.cat(ep_Rraw)[:n_episodes]
    n = sums["n"].clamp_min(1)
    out = {
        "R_bar": R.mean().item(), "R_bar_std": R.std(unbiased=True).item() if R.numel() > 1 else 0.0,
        "R_bar_raw": Rraw.mean().item(),
        "R_end_block": (sums["end"] / sums["end_n"].clamp_min(1)).item(),
        "viol_rate": (sums["viol"] / n).item(), "cost_mean": (sums["cost"] / n).item(),
        "dep_mean": (sums["dep"] / sums["dep_n"].clamp_min(1)).item() if sums["dep_n"] > 0 else float("nan"),
        "dep_min": dep_min.item() if torch.isfinite(dep_min) else float("nan"),
        "chi_mean": (sums["chi"] / n).item(), "margin_dB": (sums["margin"] / n).item(),
        "eta_mov_mean": (sums["eta"] / n).item(), "rep_frac": (sums["rep"] / n).item(),
        "mu_w_log10_rel": (sums["muw"] / n).item(),
        "policy_time_ms": 1000.0 * pol_time / max(1, n_inst_steps),
        "inference_time_ms": 1000.0 * (pol_time + bf_time) / max(1, n_inst_steps),
        "eval_time_s": time.perf_counter() - t_start, "n_episodes": int(R.numel()),
    }
    if env.data_jamming:
        out["data_inr_true_mean"] = (sums["inr_true"] / n).item()
        out["data_inr_est_mean"] = (sums["inr_est"] / n).item()
    if env.profile_stages:
        ms_per_slot = 1000.0 / max(1, n_inst_steps)
        out.update(pga_target_time_ms=ms_per_slot * pga_time,
                   wmmse_time_ms=ms_per_slot * wmmse_time,
                   chi_time_ms=ms_per_slot * chi_time)
    if robust_diagnostics:
        chi = torch.cat(chi_samples)
        contracted = chi[chi < 1.0 - 1e-9]
        out.update(chi_rate_loss=(sums["chi_rate_loss"] / n).item(),
                   chi_active_frac=contracted.numel() / chi.numel(),
                   chi_p10=chi.quantile(0.1).item(), chi_min=chi.min().item())
        out.update(chi_active_mean=contracted.mean().item() if contracted.numel() else None,
                   chi_active_p10=contracted.quantile(0.1).item() if contracted.numel() else None,
                   chi_active_min=contracted.min().item() if contracted.numel() else None)
    return out


# sweep MONET: tên -> (khóa cấu hình, khóa danh sách giá trị trong `sweeps`)
MONET_SWEEPS = {
    "eps_a": ("monet.eps_a_max", "eps_a_values"),
    "P_J": ("monet.P_J_dBm", "P_J_dBm_values"),
    "jam_corr": ("monet.data_fading_corr", "jam_corr_values"),
}   # sweep v_w đã bỏ 2026-12-01 (warden đứng yên)


def _point_key(p: dict) -> tuple:
    return (p["p_max_dBm"], p["mu_a"], tuple(sorted((p.get("set") or {}).items())))


def _cfg_for(cfg: dict, sets: tuple) -> dict:
    if not sets:
        return cfg
    import copy
    c = copy.deepcopy(cfg)
    for k, v in sets:
        set_by_dotted(c, k, v)
    return c


def _points(cfg: dict) -> tuple[list[dict], tuple[float, float]]:
    """Danh sách điểm cần ghi ra eval_sweep.csv theo eval.final_sweeps."""
    ev, sw = cfg["eval"], cfg.get("sweeps", {})
    eval_p = float(sw.get("eval_p_max_dBm", 30))
    mu0 = float(cfg["csi"].get("mu_a", 0.0))
    suffix = "_mao" if cfg.get("experiment") == "mao_repro" else ""
    pts: list[dict] = []
    for s in ev.get("final_sweeps", ["p_max"]):
        if s == "p_max":
            for p in cfg["power"]["p_max_eval_dBm"]:
                pts.append({"sweep": "p_max" + suffix, "x": float(p), "p_max_dBm": float(p), "mu_a": mu0})
        elif s == "N":
            pts.append({"sweep": "N", "x": float(cfg["system"]["N"]), "p_max_dBm": eval_p, "mu_a": mu0})
        elif s == "L":
            pts.append({"sweep": "L", "x": float(cfg["system"]["L_users"]), "p_max_dBm": eval_p, "mu_a": mu0})
        elif s == "mu_a":
            for mu in sw.get("mu_a_values", [0.0]):
                pts.append({"sweep": "mu_a", "x": float(mu), "p_max_dBm": eval_p, "mu_a": float(mu)})
        elif s == "qimarl_conditions":
            from common.qimarl_protocol import CONDITIONS
            for case, overrides in CONDITIONS.items():
                if cfg["system"]["N"] == 8 and case != "nominal":
                    continue
                pts.append({"sweep": s, "x": case, "p_max_dBm": eval_p, "mu_a": mu0, "set": overrides})
        elif s in MONET_SWEEPS:
            # MONET: H1/H2 eps_a, H5 P_J — mỗi điểm đặt một khóa cấu hình
            key, values_key = MONET_SWEEPS[s]
            if s == "jam_corr" and not get_by_dotted(cfg, "monet.data_jamming", False):
                raise ValueError("jam_corr cần monet.data_jamming=true")
            values = sw.get(values_key, [1.0, 0.95, 0.8] if s == "jam_corr" else [])
            for v in map(float, values):
                overrides = {} if s == "jam_corr" and v == get_by_dotted(cfg, key, 1.0) else {key: v}
                pts.append({"sweep": s, "x": v, "p_max_dBm": eval_p, "mu_a": mu0, "set": overrides})
        else:
            raise ValueError(f"sweep không hỗ trợ: {s}")
    summary_key = (float(cfg["power"].get("summary_p_max_dBm", eval_p)), mu0)
    return pts, summary_key


def run_info(cfg: dict, run: RunDir) -> dict:
    info = {
        "run_id": run.run_id, "algo": cfg.get("algo"), "algo_tag": algo_tag(cfg),
        "antenna_mode": cfg["env"].get("antenna_mode", "ma"), "experiment": cfg.get("experiment", "default"),
        "seed": int(cfg.get("seed", 0)), "N": int(cfg["system"]["N"]), "K": int(cfg["system"]["K"]),
        "L": int(cfg["system"]["L_users"]), "mu_a": float(cfg["csi"].get("mu_a", 0.0)),
        "mu_a_train_range": str(cfg["csi"].get("mu_a_train_range")),
        "interface": cfg["env"].get("interface"),
        "is_smoke_test": bool(get_by_dotted(cfg, "runtime.is_smoke_test", False)),
    }
    if get_by_dotted(cfg, "monet.data_jamming", False):
        info.update(data_jamming=True, data_jam_feedback=bool(get_by_dotted(cfg, "monet.data_jam_feedback", True)),
                    jam_measurement_samples=int(get_by_dotted(cfg, "monet.jam_measurement_samples", 64)))
    if get_by_dotted(cfg, "runtime.benchmark_id"):
        info.update(benchmark_id=cfg["runtime"]["benchmark_id"],
                    benchmark_profile=cfg["runtime"].get("benchmark_profile", ""),
                    benchmark_source_run_id=cfg["runtime"].get("benchmark_source_run_id", ""),
                    benchmark_batch=cfg["eval"]["eval_batch"])
    ev = cfg["eval"]
    if "qimarl_split" in ev:
        info.update(qimarl_split=ev["qimarl_split"], eval_seed_base=ev["eval_seed_base"],
                    channel_sampling=ev["channel_sampling"], eval_batch=ev["eval_batch"])
    return info


def final_evaluation(cfg: dict, policy, run: RunDir, device: torch.device,
                     train_time_s: float = 0.0, extra: dict | None = None) -> dict:
    """Đánh giá cuối: ghi eval_sweep.csv + summary.csv, cập nhật leaderboard, vẽ hình run."""
    pts, skey = _points(cfg)
    n_ep = int(cfg["eval"].get("n_eval_ep_final", 200))
    skey = (skey[0], skey[1], ())
    keys = list(dict.fromkeys([_point_key(p) for p in pts] + [skey]))
    res: dict = {}
    t0 = time.perf_counter()
    for i, key in enumerate(keys):
        p, mu, sets = key
        res[key] = evaluate_point(_cfg_for(cfg, sets), policy, p, mu, n_ep, device)
        m = res[key]
        tag = "".join(f", {k.split('.')[-1]}={v:g}" for k, v in sets)
        safe_print(f"  [eval {i + 1}/{len(keys)}] p_max={p:g} dBm, mu={mu:g}{tag}: R_bar={m['R_bar']:.4f} "
                   f"(raw {m['R_bar_raw']:.4f}) viol={m['viol_rate']:.4f} chi={m['chi_mean']:.4f} "
                   f"t={m['inference_time_ms']:.3f} ms/slot")
    eval_time = time.perf_counter() - t0
    info = run_info(cfg, run)
    if "benchmark_id" in info:
        info["benchmark_device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    rows = []
    for p in pts:
        m = res[_point_key(p)]
        rows.append({**info, **(extra or {}), "sweep": p["sweep"], "x": p["x"], "p_max_dBm": p["p_max_dBm"],
                     "mu_a_eval": p["mu_a"], **m})
    write_csv(run.path / "eval_sweep.csv", rows)
    sm = res[skey]
    summary = {**info, **sm, "p_max_dBm": skey[0], "train_time_s": float(train_time_s),
               "eval_time_s": eval_time, **(extra or {})}
    write_csv(run.path / "summary.csv", [summary])
    metric = cfg["eval"].get("best_metric", "R_bar")
    update_leaderboard(results_root(cfg), summary, metric, cfg["eval"].get("best_mode", "max"))
    try:
        plot_run(run.path, results_root(cfg) / "figures" / "runs")
    except Exception as e:  # vẽ hình không được làm hỏng run
        safe_print(f"[cảnh báo] plot_run lỗi: {e}")
    return summary


def run_nonlearning_cli(policy_factory: Callable[[dict, torch.device], object],
                        description: str, argv: list[str] | None = None) -> dict:
    """CLI chung cho baseline KHÔNG học: tạo run dir -> đánh giá cuối -> leaderboard -> hình."""
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=description))
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if cfg["eval"].get("qimarl_split") == "test":
        from common.qimarl_protocol import configure_test
        if args.resume or args.smoke_test:
            parser.error("Test QIMARL chính thức cần một lượt đánh giá riêng")
        configure_test(cfg)
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    set_global_seed(int(cfg.get("seed", 0)))
    run = RunDir(cfg, str(device))
    safe_print(f"== {algo_tag(cfg)} | experiment={cfg.get('experiment')} | device={device} | run={run.run_id}")
    timer = Timer().start()
    policy = policy_factory(cfg, device)
    summary = final_evaluation(cfg, policy, run, device, train_time_s=0.0)
    total = timer.stop()
    run.finish(total_time_s=total)
    safe_print(f"Tổng thời gian: {fmt_hms(total)}  ->  {run.path}")
    return summary
