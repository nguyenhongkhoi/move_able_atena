"""Đánh giá lại một run đã train (không train lại).

    python code/Rl_code/evaluate.py --run results/lagppo_ma/<run_id> [--sweeps p_max,mu_a] [--model best_model.pt]

Ghi đè eval_sweep.csv + summary.csv của run, cập nhật leaderboard và hình.
Hỗ trợ trainer ppo (LagPPO / Hung-PPO / ablation) và td3 (Hung-TD3).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common.config_manager import apply_overrides, load_config, set_by_dotted  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.paths import BASELINE_DIR, resolve_path  # noqa: E402
from common.run_manager import RunDir  # noqa: E402
from common.seed import resolve_device, set_global_seed  # noqa: E402
from envs import CovertMAEnv  # noqa: E402
from evaluation import NetPolicy, final_evaluation  # noqa: E402


def load_policy(cfg: dict, run_dir: Path, model: str, device) -> NetPolicy:
    env = CovertMAEnv(cfg, n_envs=1, device=device, seed=0)
    ck = torch.load(run_dir / model, map_location=device, weights_only=False)
    if cfg.get("trainer", "ppo") == "td3":
        sys.path.insert(0, str(BASELINE_DIR))
        from hung_td3.td3 import TD3  # noqa: E402
        agent = TD3(env.obs_dim, env.act_dim, cfg, device)
        agent.load_state_dict(ck["agent"], load_opt=False)
        return NetPolicy(agent.policy_action)
    from agents import LagPPO  # noqa: E402
    agent = LagPPO(env.obs_dim, env.act_dim, cfg, device)
    agent.load_state_dict(ck["agent"], load_opt=False)
    return NetPolicy(agent.policy_action)


def main() -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=None, help="best_model.pt (mặc định) | best_model_unconstrained.pt | last.pt")
    ap.add_argument("--sweeps", default=None, help="vd p_max,N,L,mu_a (mặc định: theo config của run)")
    ap.add_argument("--n_ep", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="ghi đè config đã lưu, vd đánh giá run v3 bằng code v4: "
                         "--set env.interface_overrides.pos_action=grad_guided --set env.obs_target=false")
    args = ap.parse_args()
    run_dir = resolve_path(args.run)
    cfg = apply_overrides(load_config(run_dir / "config.yaml"), args.overrides)
    if args.device:
        set_by_dotted(cfg, "runtime.device", args.device)
    if args.sweeps:
        set_by_dotted(cfg, "eval.final_sweeps", [s.strip() for s in args.sweeps.split(",") if s.strip()])
    if args.n_ep:
        set_by_dotted(cfg, "eval.n_eval_ep_final", args.n_ep)
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    set_global_seed(int(cfg.get("seed", 0)))
    model = args.model
    if model is None:
        model = next((m for m in ("best_model.pt", "best_model_unconstrained.pt", "last.pt")
                      if (run_dir / m).exists()), None)
    if model is None:
        raise FileNotFoundError(f"Không thấy checkpoint trong {run_dir}")
    if model == "last.pt":
        ck = torch.load(run_dir / model, map_location=device, weights_only=False)
        torch.save({"agent": ck["agent"]}, run_dir / "_eval_tmp.pt")
        model = "_eval_tmp.pt"
    policy = load_policy(cfg, run_dir, model, device)
    run = RunDir(cfg, str(device), resume_dir=run_dir)
    safe_print(f"Đánh giá lại {run_dir.name} với {model}, sweeps={cfg['eval']['final_sweeps']}")
    prev = run.meta.get("train_time_s", 0.0) or 0.0
    final_evaluation(cfg, policy, run, device, train_time_s=float(prev), extra={"model_used": model})


if __name__ == "__main__":
    main()
