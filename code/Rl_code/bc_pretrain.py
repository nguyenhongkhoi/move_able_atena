"""Học bắt chước PGA-WMMSE (gs_full) cho agent KHÔNG chạy PGA lúc suy luận (BC + DAgger, 2026-11-07).

    python code/Rl_code/bc_pretrain.py --config code/Rl_code/configs/lagppo_bc.yaml --seed 0
    python code/Rl_code/bc_pretrain.py --config code/Rl_code/configs/lagppo_bc.yaml --seed 0 --smoke_test

Thầy (gs_full): đích PGA 10 bước 0.05λ trên R_hat (MMSE + chi), beta = 1, mu_w = mu_ref, margin 0 dB.
Học trò: cùng actor của LagPPO, action vị trí displacement_full (Δ = Δmax·a), state KHÔNG có đích PGA.
  Nhãn: a_pos = (T_PGA - T)/Δmax ∈ [-1,1],  a_mu = 0,  a_m = -1 (margin 0 dB).
  Vòng 0: thầy lái (thu trạng thái theo quỹ đạo của thầy). Vòng r >= 1: học trò lái, thầy gán nhãn
  trên trạng thái học trò gặp (DAgger) -> tránh lỗi tích lũy khi học trò lệch khỏi quỹ đạo thầy.
  Loss: MSE trong không gian action, || tanh(mean(s)) - a_teacher ||^2.
Sau mỗi vòng: đánh giá nhanh (eval_log.csv, cùng định dạng train.py); giữ best_model.pt theo R_bar.
Cuối: final_evaluation (eval_sweep.csv, summary.csv, leaderboard) như mọi thuật toán.
best_model.pt có khóa "agent" (LagPPO.state_dict) -> dùng được cho evaluate.py và ppo.init_checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from agents import LagPPO  # noqa: E402
from common.config_manager import add_common_args, config_from_args, get_by_dotted  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import CSVLogger, write_csv  # noqa: E402
from common.run_manager import RunDir, algo_tag  # noqa: E402
from common.seed import resolve_device, set_global_seed  # noqa: E402
from common.timer import Timer, fmt_hms  # noqa: E402
from envs import CovertMAEnv  # noqa: E402
from envs.gradient import pga_target  # noqa: E402
from evaluation import NetPolicy, evaluate_point, final_evaluation  # noqa: E402


def teacher_action(env: CovertMAEnv, deadzone: float = 0.0) -> torch.Tensor:
    """Nhãn của thầy gs_full tại trạng thái hiện tại của env -> action [B, act_dim] ∈ [-1, 1]."""
    assert env.itf["pos_action"] == "displacement_full", "BC cần env.interface_overrides.pos_action=displacement_full"
    B, N = env.B, env.N
    a = torch.zeros(B, env.act_dim, device=env.device)
    if env.antenna_mode != "fpa":
        tgt = pga_target(env, env.T, env.pga_iters, env.pga_step)["T_target"]        # [B,N,2]
        displacement = tgt - env.T
        if deadzone > 0:
            small = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True) < deadzone * env.dmax
            displacement = torch.where(small, 0.0, displacement)
        scale = env.dmax * env.motion_step_scale
        a[:, :2 * N] = (displacement / scale).clamp(-1.0, 1.0).reshape(B, -1).float()
        i = 2 * N
    else:
        i = 0
    if env.itf["use_mu_action"]:
        a[:, i] = 0.0                                                # mu_w = mu_ref
        i += 1
    if env.itf["use_margin"]:
        a[:, i] = -1.0                                               # margin 0 dB  [Eq. (29)]
        i += 1
    assert i == env.act_dim
    return a


def collect(env: CovertMAEnv, agent: LagPPO, n_rollouts: int, student_drives: bool, noise: float,
            teacher_deadzone: float = 0.0):
    """Gom (obs thô, nhãn thầy). Trả về obs [M,D] (CPU), act [M,A] (CPU), thời gian thầy (s)."""
    O, Y = [], []
    t_teacher = 0.0
    for _ in range(n_rollouts):
        obs = env.reset()
        for _t in range(env.N_s):
            t0 = time.perf_counter()
            y = teacher_action(env, teacher_deadzone)
            t_teacher += time.perf_counter() - t0
            O.append(obs.detach().float().cpu())
            Y.append(y.detach().cpu())
            if student_drives:
                with torch.no_grad():
                    a = agent.policy_action(obs)
                    if noise > 0:
                        a = (a + noise * torch.randn_like(a)).clamp(-1.0, 1.0)
            else:
                a = y
            obs, _, _, _, _ = env.step(a)
    return torch.cat(O), torch.cat(Y), t_teacher


def fit(agent: LagPPO, O: torch.Tensor, Y: torch.Tensor, epochs: int, batch: int, opt, device) -> float:
    """Hồi quy actor: MSE( tanh(mean(norm(s))), a_teacher ). obs_rms đã cập nhật trước khi gọi."""
    M = O.shape[0]
    last = 0.0
    for _ in range(epochs):
        perm = torch.randperm(M)
        tot, n = 0.0, 0
        for s in range(0, M, batch):
            idx = perm[s: s + batch]
            o = agent.norm(O[idx].to(device))
            y = Y[idx].to(device)
            pred = torch.tanh(agent.actor.mean_fn(o))
            loss = ((pred - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
            n += idx.numel()
        last = tot / max(1, n)
    return last


def quick_eval(cfg: dict, agent: LagPPO, device) -> dict:
    pol = NetPolicy(agent.policy_action)
    n = int(cfg["eval"].get("n_eval_ep_during_train", 32))
    ps = [float(p) for p in cfg["bc"].get("eval_points_dBm", [0, 10, 20, 30])]
    mu = float(cfg["csi"].get("mu_a", 0.0))
    ms = [evaluate_point(cfg, pol, p, mu, n, device, timing=False) for p in ps]
    out = {k: sum(m[k] for m in ms) / len(ms) for k in ("R_bar", "R_bar_raw", "viol_rate", "chi_mean",
                                                         "eta_mov_mean", "rep_frac")}
    out["R_bar_30"] = ms[-1]["R_bar"]
    return out


@torch.no_grad()
def imitation_error(agent: LagPPO, observations: torch.Tensor, labels: torch.Tensor, batch: int) -> dict:
    predictions = torch.cat([agent.policy_action(obs).cpu() for obs in observations.split(batch)])
    return {"holdout_action_rmse": (predictions - labels).square().mean().sqrt().item(),
            "holdout_zero_action_rmse": labels.square().mean().sqrt().item()}


def measure_cpu_slot(cfg: dict, env: CovertMAEnv, agent: LagPPO, run: RunDir, iteration: int) -> None:
    timing = copy.deepcopy(cfg)
    options = cfg["motion_pilot"]
    timing["eval"].update(eval_batch=1, profile_ap=True, robust_diagnostics=False,
                          timing_warmup_ep=options["timing_warmup_episodes"])
    cpu = torch.device("cpu")
    torch.set_num_threads(1)
    model = LagPPO(env.obs_dim, env.act_dim, cfg, cpu, cond_idx=env.obs_cond_idx)
    ckpt = torch.load(run / "best_model.pt", map_location=cpu, weights_only=False)
    model.load_state_dict(ckpt["agent"], load_opt=False)
    episodes = 2 if cfg["runtime"].get("is_smoke_test", False) else options["timing_episodes"]
    p_max = cfg["power"]["summary_p_max_dBm"]
    metrics = evaluate_point(timing, NetPolicy(model.policy_action), p_max, cfg["csi"]["mu_a"],
                             episodes, cpu, timing=True)
    row = {"run_id": run.run_id, "bc_best_round": iteration, "timing_episodes": episodes,
           "timing_device": "cpu", "timing_threads": 1, "batch": 1,
           **{key: metrics[key] for key in ("ap_total_ms", "ap_observation_ms", "policy_time_ms", "ap_step_ms")}}
    write_csv(run / "timing.csv", [row])
    safe_print(f"TIMING AP ms/slot={metrics['ap_total_ms']:.4f}")


def main(argv: list[str] | None = None) -> dict:
    setup_utf8_stdout()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    smoke = bool(get_by_dotted(cfg, "runtime.is_smoke_test", False))
    bc = cfg["bc"]
    cfg["algo"] = bc.get("algo", "bc")
    if args.resume:
        parser.error("Imitation runs require a new output directory")
    if cfg["eval"].get("qimarl_split") == "test":
        parser.error("Select imitation checkpoints on validation")
    if bc.get("solver_free_inference", False):
        ec = cfg["env"]
        if (ec.get("obs_grad") or ec.get("obs_target")
                or ec.get("interface_overrides", {}).get("pos_action") != "displacement_full"):
            parser.error("Actor inference must use observations and actions without a PGA target or gradient")
    rounds = 2 if smoke else int(bc.get("rounds", 4))
    n_roll = 1 if smoke else int(bc.get("rollouts_per_round", 4))
    epochs = 2 if smoke else int(bc.get("epochs", 30))
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    if device.type == "cuda" and "cuda_reserve_mib" in cfg["runtime"]:
        index = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        budget = free - int(cfg["runtime"]["cuda_reserve_mib"]) * 2 ** 20
        if not 0 < budget <= total:
            raise ValueError("Invalid CUDA memory budget")
        torch.cuda.set_per_process_memory_fraction(budget / total, index)
    seed = int(cfg.get("seed", 0))
    set_global_seed(seed)
    run = RunDir(cfg, str(device))

    env = CovertMAEnv(cfg, n_envs=int(cfg["env"]["n_envs"]), device=device, seed=seed)
    agent = LagPPO(env.obs_dim, env.act_dim, cfg, device, cond_idx=env.obs_cond_idx)
    run.meta.update(obs_dim=env.obs_dim, act_dim=env.act_dim, **agent.net_info)
    run.save_meta()
    opt = torch.optim.Adam(agent.actor.parameters(), lr=float(bc.get("lr", 1e-3)))
    log = CSVLogger(run.path / "eval_log.csv")
    safe_print(f"== {algo_tag(cfg)} (BC từ gs_full) | device={device} | obs={env.obs_dim} act={env.act_dim} | "
               f"B={env.B} N_s={env.N_s} rounds={rounds}×{n_roll} rollout | run={run.run_id}")
    timer = Timer().start()
    O_all, Y_all = None, None
    best = -1e9
    t_teacher_total = 0.0
    teacher_deadzone = float(bc.get("teacher_deadzone", 0.0))
    batch = int(bc.get("batch_size", 4096))
    holdout = None
    if "label_holdout_seed" in bc:
        holdout_env = CovertMAEnv(cfg, n_envs=min(env.B, 32), device=device, seed=int(bc["label_holdout_seed"]),
                                  sampling_device="cpu")
        obs, labels, _ = collect(holdout_env, agent, 1, False, 0.0, teacher_deadzone)
        holdout = (obs, labels)
        del holdout_env
    for r in tqdm(range(rounds), desc="BC", dynamic_ncols=True):
        t_r = time.perf_counter()
        O, Y, t_teach = collect(env, agent, n_roll, student_drives=(r > 0),
                                noise=float(bc.get("student_noise", 0.0)), teacher_deadzone=teacher_deadzone)
        t_teacher_total += t_teach
        agent.obs_rms.update(O.to(device))
        O_all = O if O_all is None else torch.cat([O_all, O])
        Y_all = Y if Y_all is None else torch.cat([Y_all, Y])
        loss = fit(agent, O_all, Y_all, epochs, batch, opt, device)
        em = quick_eval(cfg, agent, device)
        row = {"iteration": r, "n_samples": int(O_all.shape[0]), "bc_loss": loss, **em,
               "round_time_s": time.perf_counter() - t_r, "elapsed_s": timer.elapsed}
        if holdout is not None:
            row.update(imitation_error(agent, *holdout, batch))
        log.write(row)
        safe_print(f"  [BC vòng {r}] mẫu={row['n_samples']} loss={loss:.4f} R_bar(TB4)={em['R_bar']:.3f} "
                   f"@30={em['R_bar_30']:.3f} viol={em['viol_rate']:.4f} eta={em['eta_mov_mean']:.3f} "
                   f"rep={em['rep_frac']:.3f} | {fmt_hms(row['round_time_s'])}")
        if em["R_bar"] > best:
            best = em["R_bar"]
            torch.save({"agent": agent.state_dict(), "iteration": r, "metrics": em}, run.path / "best_model.pt")
    train_time = timer.stop()
    ck = torch.load(run.path / "best_model.pt", map_location=device, weights_only=False)
    agent.load_state_dict(ck["agent"], load_opt=False)
    safe_print(f"BC xong ({fmt_hms(train_time)}, thời gian thầy {fmt_hms(t_teacher_total)}). "
               f"Đánh giá cuối với best_model.pt (vòng {ck['iteration']}) ...")
    summary = final_evaluation(cfg, NetPolicy(agent.policy_action), run, device, train_time_s=train_time,
                               extra={"model_used": "best_model.pt", "bc_best_round": ck["iteration"]})
    if bc.get("measure_cpu_slot", False):
        measure_cpu_slot(cfg, env, agent, run, ck["iteration"])
    run.finish(train_time_s=train_time, model_used="best_model.pt")
    safe_print(f"Tổng thời gian run: {fmt_hms(train_time + summary['eval_time_s'])} -> {run.path}")
    return summary


if __name__ == "__main__":
    main()
