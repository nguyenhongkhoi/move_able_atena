"""Huấn luyện họ PPO: Lagrangian PPO (đề xuất), Hung-PPO (ppo.lagrangian=false, interface hung), ablation.

    python code/Rl_code/train.py --config code/Rl_code/configs/default.yaml --seed 0
    python code/Rl_code/train.py --seed 0 --experiment N8 --antenna_mode fpa
    python code/Rl_code/train.py --seed 0 --smoke_test
    python code/Rl_code/train.py --resume results/lagppo_ma/<run_id>

Đầu ra: results/<algo>_<ma|fpa>/<run_id>/{config.yaml, meta.json, train_log.csv, eval_log.csv,
        best_model.pt, last.pt, eval_sweep.csv, summary.csv} + leaderboard + hình.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from agents import LagPPO, compute_gae  # noqa: E402
from common.best_tracker import BestTracker  # noqa: E402
from common.config_manager import add_common_args, config_from_args, save_yaml  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import CSVLogger  # noqa: E402
from common.run_manager import RunDir, algo_tag  # noqa: E402
from common.seed import resolve_device, restore_torch_rng, set_global_seed, torch_rng_state  # noqa: E402
from common.timer import Timer, fmt_hms  # noqa: E402
from envs import CovertMAEnv  # noqa: E402
from evaluation import NetPolicy, evaluate_point, final_evaluation  # noqa: E402


def train_eval_points(cfg: dict) -> list[tuple[float, float]]:
    """Điểm đánh giá trong lúc train (chọn best_model)."""
    ps = [float(p) for p in cfg["eval"].get("eval_p_max_during_train_dBm", [0, 10, 20, 30])]
    rng = cfg["csi"].get("mu_a_train_range")
    mus = [float(cfg["csi"].get("mu_a", 0.0))] if not rng else [float(rng[0]), 0.5 * (rng[0] + rng[1]), float(rng[1])]
    if cfg["eval"].get("eval_mu_a_during_train"):                      # F3: lưới mu_a riêng khi train
        mus = [float(m) for m in cfg["eval"]["eval_mu_a_during_train"]]
    return [(p, m) for p in ps for m in mus]


def evaluate_during_train(cfg, agent, device, policy=None) -> dict:
    pol = NetPolicy(agent.inference_action()) if policy is None else policy
    n = int(cfg["eval"].get("n_eval_ep_during_train", 32))
    val_seed = cfg["eval"].get("validation_seed_base")
    # evaluate_point dùng eval.channel_sampling của cùng config khi tạo môi trường validation.
    ms = [evaluate_point(cfg, pol, p, m, n, device, seed_base=val_seed, timing=False)
          for p, m in train_eval_points(cfg)]
    keys = ("R_bar", "R_bar_std", "R_bar_raw", "viol_rate", "dep_min", "chi_mean", "margin_dB")
    out = {k: sum(m[k] for m in ms) / len(ms) for k in keys}
    out["dep_min"] = min(m["dep_min"] for m in ms)
    # F3: viol_aggregate = max -> chọn best_model chỉ khi MỌI điểm (p_max, mu_a) có viol <= ngưỡng
    if str(cfg["eval"].get("viol_aggregate", "mean")) == "max":
        out["viol_rate"] = max(m["viol_rate"] for m in ms)
    return out


def save_ckpt(path: Path, **obj) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> dict:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if cfg["eval"].get("qimarl_split") == "test":
        parser.error("Train QIMARL chỉ dùng validation; chạy evaluate.py --qimarl-test sau khi chốt")
    p = cfg["ppo"]
    motion_scales = tuple(map(float, p.get("motion_step_scales", ())))
    delta_weight = float(p.get("motion_counterfactual_weight", 0.0))
    covert_motion = bool(p.get("optimize_covert_motion", False))
    if motion_scales or delta_weight:
        interface = cfg["env"].get("interface_overrides", {})
        if (interface.get("pos_action") != "displacement_full" or interface.get("bf_mode") != "learned"
                or interface.get("use_mu_action") or interface.get("use_margin") or cfg["env"].get("obs_grad")
                or cfg["env"].get("obs_target") or cfg["eval"].get("qimarl_split") != "validation"):
            parser.error("Motion pilots require direct position actions and a frozen beamformer on validation")
        if not 0.0 <= delta_weight <= 1.0 or (delta_weight and not p.get("adv_norm", True)):
            parser.error("Counterfactual motion requires normalized advantages and a weight in [0, 1]")
    if motion_scales:
        if any(not 0.0 < scale <= 1.0 for scale in motion_scales) or sorted(set(motion_scales)) != list(motion_scales):
            parser.error("Motion step scales must be strictly increasing within (0, 1]")
        cfg["env"]["motion_step_scale"] = motion_scales[0]
    runtime = cfg["runtime"]
    device = resolve_device(runtime.get("device", "auto"))
    reserve_mib = runtime.get("cuda_reserve_mib")
    if device.type == "cuda" and reserve_mib is not None:
        device_index = torch.cuda.current_device() if device.index is None else device.index
        free, total = torch.cuda.mem_get_info(device_index)
        budget = free - int(reserve_mib) * 2 ** 20
        if budget <= 0 or float(reserve_mib) < 0:
            raise ValueError(f"runtime.cuda_reserve_mib={reserve_mib}, GPU còn {free // 2 ** 20} MiB")
        torch.cuda.set_per_process_memory_fraction(budget / total, device_index)
        safe_print(f"CUDA: trần cấp phát PyTorch {budget // 2 ** 20} MiB (để lại {reserve_mib} MiB dự phòng)")
    seed = int(cfg.get("seed", 0))
    set_global_seed(seed)
    run = RunDir(cfg, str(device), resume_dir=args.resume)
    tag = algo_tag(cfg)

    env = CovertMAEnv(cfg, n_envs=int(cfg["env"]["n_envs"]), device=device, seed=seed)
    agent = LagPPO(env.obs_dim, env.act_dim, cfg, device, cond_idx=env.obs_cond_idx)   # F4
    # phương án B: a_m là chiều action CUỐI; bias -1.5 -> tanh ≈ -0.9 -> m_dB ≈ 0.5 dB lúc đầu
    mb = cfg["network"].get("margin_bias_init")
    if env.itf["use_margin"] and mb is not None:
        agent.set_action_bias(env.act_dim - 1, float(mb))
    # phương án E6 (v4): b_n là N chiều action ĐẦU; bias 1.1 -> tanh ≈ 0.8 -> β ≈ 0.9 (gần nước đi PGA)
    pb = cfg["network"].get("pos_beta_bias_init")
    if env.itf["pos_action"] == "pga_guided" and env.antenna_mode != "fpa" and pb is not None:
        for n in range(env.N):
            agent.set_action_bias(n, float(pb))
    # BC (2026-11-07): xuất phát từ policy học bắt chước (bc_pretrain.py). Chỉ nạp actor + obs_rms;
    # critic học lại từ đầu. log_std lấy theo config hiện tại (network.log_std_init), không theo checkpoint.
    ic = cfg["ppo"].get("init_checkpoint")
    if ic and not args.resume:
        from common.paths import resolve_path
        sd = torch.load(resolve_path(ic), map_location=device, weights_only=False)["agent"]
        log_std = agent.actor.log_std.detach().clone()
        agent.actor.load_state_dict(sd["actor"])
        with torch.no_grad():
            agent.actor.log_std.copy_(log_std)
        if agent.obs_rms is not None and sd.get("obs_rms") is not None:
            agent.obs_rms.load_state_dict(sd["obs_rms"])
        safe_print(f"[init] actor + obs_rms từ {ic}")
    ev = cfg["eval"]
    metric, mode = ev.get("best_metric", "R_bar"), ev.get("best_mode", "max")
    best_c = BestTracker(metric, mode, "viol_rate", float(ev.get("best_requires_viol_le", 0.01)))
    best_u = BestTracker(metric, mode)

    n_iters, N_s, B = int(p["n_iters"]), env.N_s, env.B
    gamma, lam_gae = float(p["gamma_disc"]), float(p["gae_omega"])
    rscale = float(p.get("reward_scale", 1.0))
    terminal = bool(cfg["time"].get("terminal_at_Ns", True))
    ckpt_every = int(p.get("checkpoint_every", 10))
    eval_every = int(ev.get("eval_every_iters", 10))

    start_it, elapsed0, episodes = 1, 0.0, 0
    last_ckpt = run.path / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        agent.load_state_dict(ck["agent"])
        env.load_state_dict(ck["env"])
        if motion_scales:
            env.motion_step_scale = cfg["env"]["motion_step_scale"] = ck["motion_step_scale"]
        best_c.load_state_dict(ck["best_c"])
        best_u.load_state_dict(ck["best_u"])
        start_it, elapsed0, episodes = ck["iteration"] + 1, ck["elapsed_s"], ck["episodes"]
        restore_torch_rng(ck, device)
        safe_print(f"[resume] tiếp tục từ iteration {start_it}")

    train_log = CSVLogger(run.path / "train_log.csv")
    eval_log = CSVLogger(run.path / "eval_log.csv")
    safe_print(f"== {tag} | experiment={cfg.get('experiment')} | device={device} | obs={env.obs_dim} "
               f"act={env.act_dim} | B={B} N_s={N_s} iters={n_iters} | run={run.run_id}")
    ni = agent.net_info   # MONET B2: số tham số actor / critic
    safe_print(f"   net={ni['net_type']} actor_params={ni['actor_params']} critic_params={ni['critic_params']}"
               f" x{ni['n_critics']}")
    run.meta.update(ni, obs_dim=env.obs_dim, act_dim=env.act_dim, margin_head=agent.raw_idx is not None)
    run.save_meta()

    timer = Timer().start()

    if delta_weight and runtime.get("is_smoke_test", False):
        sample = CovertMAEnv(cfg, n_envs=2, device=device, seed=seed)
        sample.reset()
        expected = sample.hold_covert_rate()
        _, _, _, _, actual = sample.step_controls()
        torch.testing.assert_close(expected, actual["R_sum_covert"], rtol=1e-10, atol=1e-10)
        safe_print("HOLD_REFERENCE_SMOKE_PASS")

    hold_validation = None
    if motion_scales:
        hold_policy = NetPolicy(lambda obs: obs.new_zeros((obs.shape[0], env.act_dim)))
        hold_validation = evaluate_during_train(cfg, agent, device, hold_policy)["R_bar"]
        safe_print(f"MOTION_HOLD_VALIDATION R_bar={hold_validation:.5f}")

    def validation_metrics(promote: bool = False) -> dict:
        metrics = evaluate_during_train(cfg, agent, device)
        if not motion_scales:
            return metrics
        idx = motion_scales.index(env.motion_step_scale)
        wider_rate = float("nan")
        gain = float(p.get("motion_promotion_gain", 0.02))
        viol_limit = float(ev.get("best_requires_viol_le", 0.01))
        if (promote and idx + 1 < len(motion_scales) and metrics["R_bar"] >= hold_validation + gain
                and metrics["viol_rate"] <= viol_limit):
            next_scale = motion_scales[idx + 1]
            wider_cfg = deepcopy(cfg)
            wider_cfg["env"]["motion_step_scale"] = next_scale
            wider = evaluate_during_train(wider_cfg, agent, device)
            wider_rate = wider["R_bar"]
            if wider_rate >= metrics["R_bar"] + gain and wider["viol_rate"] <= viol_limit:
                env.motion_step_scale = cfg["env"]["motion_step_scale"] = next_scale
                metrics = wider
                safe_print(f"MOTION_PROMOTE scale={next_scale:g} R_bar={wider_rate:.5f}")
        return {**metrics, "motion_step_scale": env.motion_step_scale,
                "hold_validation_R_bar": hold_validation, "wider_validation_R_bar": wider_rate}

    def consider_checkpoint(metrics: dict, iteration: int) -> None:
        snap = {"agent": agent.state_dict(), "iteration": iteration, "metrics": metrics}
        if motion_scales:
            snap["motion_step_scale"] = env.motion_step_scale
        if best_c.update(metrics, iteration):
            save_ckpt(run.path / "best_model.pt", **snap)
        if best_u.update(metrics, iteration):
            save_ckpt(run.path / "best_model_unconstrained.pt", **snap)

    if start_it == 1 and bool(ev.get("eval_at_start", True)):
        # 2026-11-08: điểm xuất phát của đường hội tụ (policy khởi tạo, chưa update) -> eval_log iteration 0
        em0 = validation_metrics()
        eval_log.write({"iteration": 0, "env_steps": 0, **em0, "lambda_dual": agent.lam, "elapsed_s": 0.0})
        if ev.get("select_initial_checkpoint", False):
            consider_checkpoint(em0, 0)
        safe_print(f"[eval it 0] R_bar(TB)={em0['R_bar']:.3f} viol={em0['viol_rate']:.4f}")
    recent = deque(maxlen=10)
    pbar = tqdm(range(start_it, n_iters + 1), initial=start_it - 1, total=n_iters, desc=tag,
                dynamic_ncols=True)
    for it in pbar:
        t_ep = time.perf_counter()
        lr = agent.set_lr((it - 1) / max(1, n_iters - 1))
        obs = env.reset()
        # F2: chỉ số khoảng mu_a của từng env (mu_a cố định trong episode)
        bins = agent.bin_index(env.geo.mu_a, env.p_max_dBm) if agent.n_bins else None   # F3: + p_max
        D, A = env.obs_dim, env.act_dim
        O = torch.zeros(N_s, B, D, device=device)
        Oraw = torch.zeros(N_s, B, D, device=device)
        U = torch.zeros(N_s, B, A, device=device)
        LP = torch.zeros(N_s, B, device=device)
        R = torch.zeros(N_s, B, device=device)
        C = torch.zeros(N_s, B, device=device)
        VR = torch.zeros(N_s, B, device=device)
        VC = torch.zeros(N_s, B, device=device)
        motion_delta = torch.zeros_like(R) if delta_weight else None
        acc = {k: 0.0 for k in ("R_sum", "R_cov", "viol", "chi", "margin", "eta", "rep", "muw")}
        for t in range(N_s):
            on = agent.norm(obs)
            u, logp, vr, vc = agent.act(on)
            hold_rate = env.hold_covert_rate() if motion_delta is not None else None
            obs_next, r, c, done, info = env.step(torch.tanh(u))
            if covert_motion:
                r = info["R_sum_covert"] - env.rho_rep * info["rep_frac"]
            if motion_delta is not None:
                motion_delta[t] = info["R_sum_covert"] - hold_rate
            O[t], Oraw[t], U[t], LP[t], R[t], C[t], VR[t], VC[t] = on, obs, u, logp, r * rscale, c, vr, vc
            # cộng dồn trên GPU (không .item() mỗi bước -> tránh đồng bộ)
            acc["R_sum"] = acc["R_sum"] + info["R_sum"].mean()
            acc["R_cov"] = acc["R_cov"] + info["R_sum_covert"].mean()
            acc["viol"] = acc["viol"] + info["viol"].double().mean()
            acc["chi"] = acc["chi"] + info["chi"].mean()
            acc["margin"] = acc["margin"] + info["margin_dB"].mean()
            acc["eta"] = acc["eta"] + info["eta_mov"].mean()
            acc["rep"] = acc["rep"] + info["rep_frac"].mean()
            acc["muw"] = acc["muw"] + info["mu_w_log10_rel"].mean()
            obs = obs_next
        acc = {k: float(v) / N_s for k, v in acc.items()}
        dones = torch.zeros(N_s, B, device=device)
        if terminal:
            dones[-1] = 1.0
            last_vr = last_vc = torch.zeros(B, device=device)
        else:
            last_vr, last_vc = agent.values(agent.norm(obs))
        adv_r, ret_r = compute_gae(R, VR, last_vr, dones, gamma, lam_gae)
        adv_c, ret_c = compute_gae(C, VC, last_vc, dones, gamma, lam_gae)
        if agent.obs_rms is not None:
            agent.obs_rms.update(Oraw)
        batch = {"obs": O.reshape(-1, D), "u": U.reshape(-1, A), "logp": LP.reshape(-1),
                 "adv_r": adv_r.reshape(-1), "adv_c": adv_c.reshape(-1),
                 "ret_r": ret_r.reshape(-1), "ret_c": ret_c.reshape(-1)}
        if bins is not None:
            batch["bin"] = bins.to(device).repeat(N_s)                     # khớp thứ tự [N_s, B] -> [N_s*B]
        if motion_delta is not None:
            batch["motion_delta"] = motion_delta.flatten()
        st = agent.update(batch, check_ratio=(it == 1))
        mean_cost = C.mean().item()
        if bins is not None:
            lam = agent.dual_update_bins(C.mean(0), bins.to(device))
            st.update({f"lambda_b{j}": float(v) for j, v in enumerate(agent.lam_bins.tolist())})
        else:
            lam = agent.dual_update(mean_cost)
        episodes += B
        ep_time = time.perf_counter() - t_ep
        elapsed = elapsed0 + timer.elapsed
        reward_mean = (R.mean() / rscale).item()
        recent.append(reward_mean)
        row = {"iteration": it, "episode": episodes, "env_steps": it * B * N_s,
               "reward": reward_mean, "ep_return": (R.sum(0).mean() / rscale).item(),
               "R_sum": acc["R_sum"], "R_sum_covert": acc["R_cov"],
               "rep_penalty": float(cfg["repair"]["rho_rep"]) * acc["rep"],
               "cost": mean_cost, "viol_rate": acc["viol"], "chi_mean": acc["chi"],
               "margin_dB": acc["margin"], "mu_w_log10_rel": acc["muw"],
               "eta_mov": acc["eta"], "rep_frac": acc["rep"], "lambda_dual": lam,
               **st, "lr": lr, "episode_time_s": ep_time, "elapsed_s": elapsed}
        if motion_delta is not None:
            row.update(motion_delta_R=motion_delta.mean().item(),
                       motion_improves_frac=(motion_delta > 0.0).float().mean().item())
        if motion_scales:
            row["motion_step_scale"] = env.motion_step_scale
        train_log.write(row)
        if it == 1 and not (st["ratio_check"] < 1e-4):
            safe_print(f"[CẢNH BÁO] sanity check ratio != 1 trước update đầu: max|ratio-1| = {st['ratio_check']:.2e}")

        if it % eval_every == 0 or it == n_iters:
            em = validation_metrics(promote=True)
            eval_log.write({"iteration": it, "env_steps": it * B * N_s, **em, "lambda_dual": lam,
                            "elapsed_s": elapsed})
            consider_checkpoint(em, it)
        if it % ckpt_every == 0 or it == n_iters:
            motion_state = {"motion_step_scale": env.motion_step_scale} if motion_scales else {}
            save_ckpt(last_ckpt, agent=agent.state_dict(), env=env.state_dict(), iteration=it,
                      elapsed_s=elapsed, episodes=episodes, best_c=best_c.state_dict(),
                      best_u=best_u.state_dict(), **motion_state, **torch_rng_state(device))
        pbar.set_postfix(r=f"{reward_mean:.3f}", r10=f"{sum(recent) / len(recent):.3f}",
                         viol=f"{row['viol_rate']:.3f}", lam=f"{lam:.2f}", t_ep=f"{ep_time:.1f}s")
    pbar.close()
    train_time = elapsed0 + timer.stop()

    # ---- chọn model cho đánh giá cuối: best (thỏa ràng buộc vi phạm) > best không ràng buộc > cuối
    chosen = "last"
    selected_iteration = n_iters
    for name in ("best_model.pt", "best_model_unconstrained.pt"):
        f = run.path / name
        if f.exists():
            checkpoint = torch.load(f, map_location=device, weights_only=False)
            agent.load_state_dict(checkpoint["agent"], load_opt=False)
            selected_iteration = checkpoint["iteration"]
            if motion_scales:
                cfg["env"]["motion_step_scale"] = checkpoint["motion_step_scale"]
            chosen = name
            break
    extra = {"model_used": chosen, "lambda_final": agent.lam}
    if motion_scales or delta_weight:
        extra.update(selected_iteration=selected_iteration, motion_counterfactual_weight=delta_weight,
                     motion_step_scale=cfg["env"]["motion_step_scale"])
    if motion_scales:
        save_yaml(cfg, run.path / "config.yaml")
    safe_print(f"Train xong ({fmt_hms(train_time)}). Đánh giá cuối với {chosen} ...")
    summary = final_evaluation(cfg, NetPolicy(agent.inference_action()), run, device, train_time_s=train_time,
                               extra=extra)
    run.finish(train_time_s=train_time, model_used=chosen)
    safe_print(f"Tổng thời gian run: {fmt_hms(elapsed0 + timer.elapsed + summary['eval_time_s'])} -> {run.path}")
    return summary


if __name__ == "__main__":
    main()
