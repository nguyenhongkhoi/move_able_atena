"""Train B6 Hung-TD3 trên MDP của Hung (interface hung), cùng môi trường và cùng tổng số bước
môi trường với agent đề xuất (CLAUDE.md mục 4).

    python code/base_line_code/hung_td3/train.py --seed 0 [--experiment N8] [--antenna_mode fpa] [--smoke_test]

!!! Hung không nêu hyper-param TD3 -> bộ khả thi (configs/hung_td3.yaml); train lại với bộ khác qua --set td3.<k>=<v>.
Ghi chú --resume: replay buffer KHÔNG được lưu (quá lớn) -> khi resume, buffer rỗng và chạy lại warmup.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from common.best_tracker import BestTracker  # noqa: E402
from common.config_manager import add_common_args, config_from_args  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import CSVLogger  # noqa: E402
from common.run_manager import RunDir, algo_tag  # noqa: E402
from common.seed import resolve_device, restore_torch_rng, set_global_seed, torch_rng_state  # noqa: E402
from common.timer import Timer, fmt_hms  # noqa: E402
from envs import CovertMAEnv  # noqa: E402
from evaluation import NetPolicy, evaluate_point, final_evaluation  # noqa: E402
from hung_td3.td3 import TD3, ReplayBuffer  # noqa: E402


def eval_train(cfg, agent, device) -> dict:
    pol = NetPolicy(agent.policy_action)
    n = int(cfg["eval"].get("n_eval_ep_during_train", 32))
    ps = [float(p) for p in cfg["eval"].get("eval_p_max_during_train_dBm", [0, 10, 20, 30])]
    rng = cfg["csi"].get("mu_a_train_range")
    mus = [float(cfg["csi"].get("mu_a", 0.0))] if not rng else [float(rng[0]), 0.5 * (rng[0] + rng[1]), float(rng[1])]
    if cfg["eval"].get("eval_mu_a_during_train"):                      # F3: cùng điểm eval với agent đề xuất
        mus = [float(m) for m in cfg["eval"]["eval_mu_a_during_train"]]
    val_seed = cfg["eval"].get("validation_seed_base")
    ms = [evaluate_point(cfg, pol, p, m, n, device, seed_base=val_seed, timing=False)
          for p in ps for m in mus]
    out = {k: sum(x[k] for x in ms) / len(ms) for k in ("R_bar", "R_bar_std", "R_bar_raw", "viol_rate", "chi_mean")}
    out["dep_min"] = min(x["dep_min"] for x in ms)
    if str(cfg["eval"].get("viol_aggregate", "mean")) == "max":       # F3
        out["viol_rate"] = max(x["viol_rate"] for x in ms)
    return out


def main(argv=None):
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args(_paths.with_default_config(sys.argv[1:] if argv is None else argv, "hung_td3"))
    cfg = config_from_args(args)
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    seed = int(cfg.get("seed", 0))
    set_global_seed(seed)
    run = RunDir(cfg, str(device), resume_dir=args.resume)
    tag = algo_tag(cfg)
    c = cfg["td3"]
    env = CovertMAEnv(cfg, n_envs=int(cfg["env"]["n_envs"]), device=device, seed=seed)
    agent = TD3(env.obs_dim, env.act_dim, cfg, device)
    buf = ReplayBuffer(env.obs_dim, env.act_dim, int(c["buffer_size"]), c.get("buffer_device", "cpu"))
    B, N_s = env.B, env.N_s
    steps_per_it = B * N_s
    n_iters = max(1, int(c["total_env_steps"]) // steps_per_it)
    warmup = int(c.get("warmup_env_steps", 25600))
    G = int(c.get("grad_steps_per_vec_step", 16))
    bs = int(c.get("batch_size", 256))
    terminal = bool(cfg["time"].get("terminal_at_Ns", True))
    ev = cfg["eval"]
    metric, mode = ev.get("best_metric", "R_bar"), ev.get("best_mode", "max")
    best_c = BestTracker(metric, mode, "viol_rate", float(ev.get("best_requires_viol_le", 0.01)))
    best_u = BestTracker(metric, mode)
    eval_every = int(ev.get("eval_every_iters", 10))
    ckpt_every = int(cfg["ppo"].get("checkpoint_every", 10))

    start_it, elapsed0, total_steps = 1, 0.0, 0
    last_ckpt = run.path / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        agent.load_state_dict(ck["agent"])
        env.load_state_dict(ck["env"])
        restore_torch_rng(ck, device)
        best_c.load_state_dict(ck["best_c"])
        best_u.load_state_dict(ck["best_u"])
        start_it, elapsed0, total_steps = ck["iteration"] + 1, ck["elapsed_s"], ck["env_steps"]
        warmup = total_steps + warmup          # buffer rỗng -> warmup lại
        safe_print(f"[resume] tiếp tục từ iteration {start_it} (replay buffer rỗng, warmup lại)")

    train_log = CSVLogger(run.path / "train_log.csv")
    eval_log = CSVLogger(run.path / "eval_log.csv")
    safe_print(f"== {tag} | experiment={cfg.get('experiment')} | device={device} | obs={env.obs_dim} "
               f"act={env.act_dim} | B={B} N_s={N_s} iters={n_iters} | run={run.run_id}")
    timer = Timer().start()
    recent = deque(maxlen=10)
    pbar = tqdm(range(start_it, n_iters + 1), initial=start_it - 1, total=n_iters, desc=tag, dynamic_ncols=True)
    for it in pbar:
        t_ep = time.perf_counter()
        obs = env.reset()
        r_sum = torch.zeros((), device=device)
        acc = {k: torch.zeros((), dtype=torch.float64, device=device) for k in ("R", "Rc", "viol", "cost")}
        qs, pis = [], []
        for t in range(N_s):
            if total_steps < warmup:
                a = 2 * torch.rand(B, env.act_dim, device=device) - 1
            else:
                a = agent.act(obs, float(c["expl_noise"]))
            obs2, r, cst, done, info = env.step(a)
            d = torch.full((B,), 1.0 if (done and terminal) else 0.0, device=device)
            buf.add(obs.float(), a.float(), r.float(), obs2.float(), d)
            if agent.obs_rms is not None:
                agent.obs_rms.update(obs)
            total_steps += B
            r_sum = r_sum + r.mean()
            acc["R"] += info["R_sum"].mean()
            acc["Rc"] += info["R_sum_covert"].mean()
            acc["viol"] += info["viol"].double().mean()
            acc["cost"] += cst.double().mean()
            if total_steps >= warmup and len(buf) >= bs:
                for _ in range(G):
                    st = agent.update(buf.sample(bs, device))
                    qs.append(st["loss_q"])
                    if "loss_pi" in st:
                        pis.append(st["loss_pi"])
            obs = obs2
        ep_time = time.perf_counter() - t_ep
        elapsed = elapsed0 + timer.elapsed
        reward_mean = float(r_sum) / N_s
        recent.append(reward_mean)
        row = {"iteration": it, "episode": it * B, "env_steps": total_steps, "reward": reward_mean,
               "R_sum": float(acc["R"]) / N_s, "R_sum_covert": float(acc["Rc"]) / N_s,
               "viol_rate": float(acc["viol"]) / N_s, "cost": float(acc["cost"]) / N_s,
               "loss_q": torch.stack(qs).mean().item() if qs else float("nan"),
               "loss_pi": torch.stack(pis).mean().item() if pis else float("nan"),
               "buffer": len(buf), "warmup": int(total_steps < warmup),
               "episode_time_s": ep_time, "elapsed_s": elapsed}
        train_log.write(row)
        if it % eval_every == 0 or it == n_iters:
            em = eval_train(cfg, agent, device)
            eval_log.write({"iteration": it, "env_steps": total_steps, **em, "elapsed_s": elapsed})
            snap = {"agent": agent.state_dict(), "iteration": it, "metrics": em}
            if best_c.update(em, it):
                torch.save(snap, run.path / "best_model.pt")
            if best_u.update(em, it):
                torch.save(snap, run.path / "best_model_unconstrained.pt")
        if it % ckpt_every == 0 or it == n_iters:
            torch.save({"agent": agent.state_dict(), "env": env.state_dict(), "iteration": it,
                        "elapsed_s": elapsed, "env_steps": total_steps, "best_c": best_c.state_dict(),
                        "best_u": best_u.state_dict(), **torch_rng_state(device)}, last_ckpt)
        pbar.set_postfix(r=f"{reward_mean:.3f}", r10=f"{sum(recent) / len(recent):.3f}",
                         viol=f"{row['viol_rate']:.3f}", t_ep=f"{ep_time:.1f}s")
    pbar.close()
    train_time = elapsed0 + timer.stop()
    chosen = "last"
    for name in ("best_model.pt", "best_model_unconstrained.pt"):
        f = run.path / name
        if f.exists():
            agent.load_state_dict(torch.load(f, map_location=device, weights_only=False)["agent"], load_opt=False)
            chosen = name
            break
    safe_print(f"Train xong ({fmt_hms(train_time)}). Đánh giá cuối với {chosen} ...")
    summary = final_evaluation(cfg, NetPolicy(agent.policy_action), run, device, train_time_s=train_time,
                               extra={"model_used": chosen})
    run.finish(train_time_s=train_time, model_used=chosen)
    safe_print(f"Tổng thời gian run: {fmt_hms(train_time + summary['eval_time_s'])} -> {run.path}")
    return summary


if __name__ == "__main__":
    main()
