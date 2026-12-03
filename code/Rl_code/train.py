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
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from agents import LagPPO, compute_gae  # noqa: E402
from common.best_tracker import BestTracker  # noqa: E402
from common.config_manager import add_common_args, config_from_args  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import CSVLogger  # noqa: E402
from common.paths import resolve_path  # noqa: E402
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


def evaluate_during_train(cfg, agent, device) -> dict:
    pol = NetPolicy(agent.inference_action())
    n = int(cfg["eval"].get("n_eval_ep_during_train", 32))
    val_seed = cfg["eval"].get("validation_seed_base")
    ms = [evaluate_point(cfg, pol, p, m, n, device, seed_base=val_seed, timing=False)
          for p, m in train_eval_points(cfg)]
    keys = ("R_bar", "R_bar_std", "R_bar_raw", "viol_rate", "dep_min", "chi_mean", "chi_active_frac", "margin_dB")
    if "aod_penalty_log10_mean" in ms[0]:
        keys += ("aod_penalty_log10_mean",)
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


def warm_start_aod(agent: LagPPO, source: dict) -> None:
    """Copy the Hybrid policy and critics, adding one neutral action to the actor."""
    if agent.net_info["net_type"] != "amplitude_mlp":
        raise ValueError("Khởi tạo trọng số AoD từ checkpoint cần actor amplitude_mlp")
    actor_state = dict(source["actor"])
    target = agent.actor.state_dict()
    for key in ("mean.1.weight", "mean.1.bias", "log_std"):
        old, new = actor_state[key], target[key]
        if old.shape != new[:-1].shape:
            raise ValueError(f"{key}: checkpoint phải ít hơn đúng một chiều hành động AoD")
        extra = new[-1:] if key == "log_std" else torch.zeros_like(new[-1:])
        actor_state[key] = torch.cat((old, extra))
    agent.load_state_dict({**source, "actor": actor_state}, load_opt=False)


def main(argv: list[str] | None = None) -> dict:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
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
    aod_ic = cfg["ppo"].get("warm_start_aod_checkpoint")
    if aod_ic and (not env.aod_penalty_log_span or ic):
        raise ValueError("warm_start_aod_checkpoint cần action AoD và dùng riêng với init_checkpoint")
    if ic and not args.resume:
        sd = torch.load(resolve_path(ic), map_location=device, weights_only=False)["agent"]
        log_std = agent.actor.log_std.detach().clone()
        agent.actor.load_state_dict(sd["actor"])
        with torch.no_grad():
            agent.actor.log_std.copy_(log_std)
        if agent.obs_rms is not None and sd.get("obs_rms") is not None:
            agent.obs_rms.load_state_dict(sd["obs_rms"])
        safe_print(f"[init] actor + obs_rms từ {ic}")
    if aod_ic and not args.resume:
        snap = torch.load(resolve_path(aod_ic), map_location=device, weights_only=False)
        warm_start_aod(agent, snap["agent"])
        safe_print(f"[init AoD] Hybrid iteration {snap['iteration']}, actor AoD trung tính 10^0=1")
    ev = cfg["eval"]
    metric, mode = ev.get("best_metric", "R_bar"), ev.get("best_mode", "max")
    best_c = BestTracker(metric, mode, "viol_rate", float(ev.get("best_requires_viol_le", 0.01)))
    best_u = BestTracker(metric, mode)

    p = cfg["ppo"]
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
    run.meta.update(ni)
    run.save_meta()

    timer = Timer().start()
    if start_it == 1 and (aod_ic or bool(ev.get("eval_at_start", True))):
        # 2026-11-08: điểm xuất phát của đường hội tụ (policy khởi tạo, chưa update) -> eval_log iteration 0
        em0 = evaluate_during_train(cfg, agent, device)
        eval_log.write({"iteration": 0, "env_steps": 0, **em0, "lambda_dual": agent.lam, "elapsed_s": 0.0})
        safe_print(f"[eval it 0] R_bar(TB)={em0['R_bar']:.3f} viol={em0['viol_rate']:.4f}")
        if aod_ic:
            snap = {"agent": agent.state_dict(), "iteration": 0, "metrics": em0}
            if best_c.update(em0, 0):
                save_ckpt(run.path / "best_model.pt", **snap)
            if best_u.update(em0, 0):
                save_ckpt(run.path / "best_model_unconstrained.pt", **snap)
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
        acc = {k: 0.0 for k in ("R_sum", "R_cov", "viol", "chi", "margin", "eta", "rep", "muw")}
        for t in range(N_s):
            on = agent.norm(obs)
            u, logp, vr, vc = agent.act(on)
            obs_next, r, c, done, info = env.step(torch.tanh(u))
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
        train_log.write(row)
        if it == 1 and not (st["ratio_check"] < 1e-4):
            safe_print(f"[CẢNH BÁO] sanity check ratio != 1 trước update đầu: max|ratio-1| = {st['ratio_check']:.2e}")

        if it % eval_every == 0 or it == n_iters:
            em = evaluate_during_train(cfg, agent, device)
            eval_log.write({"iteration": it, "env_steps": it * B * N_s, **em, "lambda_dual": lam,
                            "elapsed_s": elapsed})
            snap = {"agent": agent.state_dict(), "iteration": it, "metrics": em}
            if best_c.update(em, it):
                save_ckpt(run.path / "best_model.pt", **snap)
            if best_u.update(em, it):
                save_ckpt(run.path / "best_model_unconstrained.pt", **snap)
        if it % ckpt_every == 0 or it == n_iters:
            save_ckpt(last_ckpt, agent=agent.state_dict(), env=env.state_dict(), iteration=it,
                      elapsed_s=elapsed, episodes=episodes, best_c=best_c.state_dict(),
                      best_u=best_u.state_dict(), **torch_rng_state(device))
        pbar.set_postfix(r=f"{reward_mean:.3f}", r10=f"{sum(recent) / len(recent):.3f}",
                         viol=f"{row['viol_rate']:.3f}", lam=f"{lam:.2f}", t_ep=f"{ep_time:.1f}s")
    pbar.close()
    train_time = elapsed0 + timer.stop()

    # ---- chọn model cho đánh giá cuối: best (thỏa ràng buộc vi phạm) > best không ràng buộc > cuối
    chosen = "last"
    chosen_it = n_iters
    for name in ("best_model.pt", "best_model_unconstrained.pt"):
        f = run.path / name
        if f.exists():
            selected = torch.load(f, map_location=device, weights_only=False)
            agent.load_state_dict(selected["agent"], load_opt=False)
            chosen_it = selected["iteration"]
            chosen = name
            break
    safe_print(f"Train xong ({fmt_hms(train_time)}). Đánh giá cuối với {chosen} ...")
    summary = final_evaluation(cfg, NetPolicy(agent.inference_action()), run, device, train_time_s=train_time,
                               extra={"model_used": chosen, "model_iteration": chosen_it, "lambda_final": agent.lam})
    run.finish(train_time_s=train_time, model_used=chosen)
    safe_print(f"Tổng thời gian run: {fmt_hms(elapsed0 + timer.elapsed + summary['eval_time_s'])} -> {run.path}")
    return summary


if __name__ == "__main__":
    main()
