"""Kiểm nhanh trên GPU (không train): env MONET batch 50, đủ 150 slot, 3 chế độ chi/Gamma0 + FPA."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from common.config_manager import apply_experiment, load_config, set_by_dotted  # noqa: E402
from envs import CovertMAEnv  # noqa: E402

base = apply_experiment(load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"), "monet")
for name, sets in [("aod", {}), ("gain_only", {"monet.chi_mode": "gain_only", "monet.gamma0_mode": "gain_only"}),
                   ("nullF0", {"monet.gamma0_mode": "gain_only"}), ("fpa", {"env.antenna_mode": "fpa"})]:
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    cfg = apply_experiment(cfg, "monet")
    for k, v in sets.items():
        set_by_dotted(cfg, k, v)
    env = CovertMAEnv(cfg, n_envs=50, device="cuda", seed=0)
    t0 = time.time()
    env.reset(seed=100000, p_max_dBm=30.0)
    R, V = 0.0, 0
    for _ in range(env.N_s):
        a = torch.zeros(env.B, env.act_dim, device=env.device)
        a[:, :env.N] = 1.0 if env.antenna_mode != "fpa" else 0.0
        _, _, _, _, info = env.step(a)
        R += float(info["R_sum_covert"].mean())
        V += int(info["viol"].sum())
    torch.cuda.synchronize()
    print(f"GPU_OK {name}: R_bar={R / env.N_s:.3f} viol_slots={V} chi={float(info['chi'].mean()):.3f} "
          f"t={time.time() - t0:.1f}s", flush=True)
print("ALL_GPU_OK")
