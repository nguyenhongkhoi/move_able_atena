"""Chẩn đoán v3: đánh giá vài policy VIẾT TAY trong action space grad_guided (không train).

Mục đích: biết "trần" của tham số hóa action v3 so với PGA-hold, để quyết định chỉnh agent hay chỉnh
action. Cùng giao thức với eval_log.csv lúc train: n_eval_ep_during_train episode × p_max ∈
eval_p_max_during_train_dBm, cùng seed kênh (common random numbers).

Policy (a_mu = 0 -> mu_w = mu_ref; a_m = -1 -> margin 0 dB):
    stay      : không bao giờ di chuyển (β = 0)               ~ FPA + giao diện agent
    gs_half   : β = 0.5 mọi slot                               ~ agent v3 lúc khởi tạo
    gs_full   : β = 1 mọi slot (đi Δmax theo gradient)
    gs_hold   : β = 1 ở H slot đầu mỗi block, sau đó đứng yên   ~ PGA-hold nhưng 1 bước/slot
    pga_hold  : baseline PGA-hold thật (10 bước ascent/slot, MMSE)  -> mốc so sánh

Chạy (máy chạy, có thể chạy song song với train):
    python code/Rl_code/diag_scripted.py
    python code/Rl_code/diag_scripted.py --n_ep 32 --hold_slots 5 --policies gs_full,gs_hold,pga_hold
Kết quả: in bảng ra console + results/diag/scripted_<YYYYmmdd_HHMMSS>.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "base_line_code"))

import torch  # noqa: E402

from common.config_manager import load_config  # noqa: E402
from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import write_csv  # noqa: E402
from common.paths import DEFAULT_CONFIG  # noqa: E402
from common.run_manager import results_root  # noqa: E402
from common.seed import resolve_device, set_global_seed  # noqa: E402
from evaluation import evaluate_point  # noqa: E402


class ScriptedGrad:
    """Action grad_guided cố định: b_n (β = (1+b)/2), residual 0, a_mu = 0, a_m = -1 (0 dB)."""

    def __init__(self, beta_move: float, hold_slots: int | None = None) -> None:
        self.b_move = 2.0 * beta_move - 1.0
        self.hold_slots = hold_slots              # None = di chuyển mọi slot
        self.margin_db = 0.0                      # --margins: margin cố định (dB)

    def act(self, env, obs):
        N = env.N
        # v4 (pga_guided): β = 1 = nước đi PGA nhưng beamformer WMMSE; v3 (grad_guided): 1 bước gradient
        assert env.itf["pos_action"] in ("grad_guided", "pga_guided"), "cần interface proposed (v3/v4)"
        move = self.hold_slots is None or (env.t % env.T_b) < self.hold_slots
        a = torch.zeros(env.B, env.act_dim, device=env.device)
        a[:, :N] = self.b_move if move else -1.0
        i = 3 * N
        if env.itf["use_mu_action"]:
            a[:, i] = 0.0
            i += 1
        if env.itf["use_margin"]:
            # m = 0.5 m_max (1 + a_m)  [Eq. (29)]  ->  a_m = 2 m / m_max - 1
            a[:, i] = 2.0 * min(self.margin_db, env.margin_max) / env.margin_max - 1.0
        return a


class WithMargin:
    """Bọc policy trả dict điều khiển (PGA) để thêm margin cố định (dB)."""

    needs_obs = False

    def __init__(self, base) -> None:
        self.base, self.margin_db = base, 0.0

    def act(self, env, obs):
        ctrl = dict(self.base.act(env, obs))
        ctrl["margin_db"] = torch.full((env.B,), float(self.margin_db), dtype=torch.float64, device=env.device)
        return ctrl


def make_policy(name: str, cfg: dict, device, hold_slots: int):
    if name == "stay":
        return ScriptedGrad(0.0)
    if name == "gs_half":
        return ScriptedGrad(0.5)
    if name == "gs_full":
        return ScriptedGrad(1.0)
    if name == "gs_hold":
        return ScriptedGrad(1.0, hold_slots)
    if name == "pga_hold":
        import copy

        from pga.policy import PGAPolicy
        c = copy.deepcopy(cfg)
        c.setdefault("pga", {}).update({"mode": "hold", "hold_move_slots_per_block": hold_slots})
        c["pga"].setdefault("iters_per_slot", 10)
        c["pga"].setdefault("step_lambda", 0.05)
        return WithMargin(PGAPolicy(c, device))
    raise ValueError(name)


def main(argv: list[str] | None = None) -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", default=None)
    ap.add_argument("--n_ep", type=int, default=None, help="mặc định eval.n_eval_ep_during_train (32)")
    ap.add_argument("--hold_slots", type=int, default=5)
    ap.add_argument("--policies", default="stay,gs_half,gs_full,gs_hold,pga_hold")
    ap.add_argument("--p_list", default=None, help="vd 0,10,20,30 (mặc định eval_p_max_during_train_dBm)")
    ap.add_argument("--mu_list", default=None, help="sai số virtual AoD, vd 0,0.1,0.2,0.35 (mặc định csi.mu_a)")
    ap.add_argument("--margins", default="0", help="margin cố định (dB), vd 0,5,10,20,30; "
                    ">10 dB tự nâng beamforming.margin_max_dB")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.device:
        cfg.setdefault("runtime", {})["device"] = args.device
    device = resolve_device(cfg["runtime"].get("device", "auto"))
    set_global_seed(0)
    ev = cfg["eval"]
    n_ep = int(args.n_ep or ev.get("n_eval_ep_during_train", 32))
    ps = ([float(x) for x in args.p_list.split(",")] if args.p_list
          else [float(x) for x in ev.get("eval_p_max_during_train_dBm", [0, 10, 20, 30])])
    mus = ([float(x) for x in args.mu_list.split(",")] if args.mu_list
           else [float(cfg["csi"].get("mu_a", 0.0))])
    margins = [float(x) for x in args.margins.split(",")]
    if max(margins) > float(cfg["beamforming"]["margin_max_dB"]):
        cfg["beamforming"]["margin_max_dB"] = max(margins)

    rows = []
    safe_print(f"== diag_scripted | device={device} | n_ep={n_ep} | p={ps} | mu={mus} | margin={margins} dB"
               f" | H={args.hold_slots}")
    for name in args.policies.split(","):
        pol = make_policy(name.strip(), cfg, device, args.hold_slots)
        t0 = time.perf_counter()
        Rs = []
        for mg, mu, p in [(mg, mu, p) for mg in margins for mu in mus for p in ps]:
            pol.margin_db = mg
            m = evaluate_point(cfg, pol, p, mu, n_ep, device, timing=False)
            Rs.append(m["R_bar"])
            rows.append({"policy": name, "margin_fixed_dB": mg, "p_max_dBm": p, "mu_a": mu, "n_ep": n_ep,
                         "hold_slots": args.hold_slots,
                         **{k: m[k] for k in ("R_bar", "R_bar_std", "R_bar_raw", "viol_rate", "cost_mean",
                                              "eta_mov_mean", "rep_frac", "chi_mean", "margin_dB", "dep_min")}})
            # cost_mean = E[max(0, P_true - p_th)/p_th]: leakage thật vượt ngưỡng bao nhiêu lần
            safe_print(f"  {name:<9} m={mg:>4g}dB p={p:>4g} mu={mu:<4g}: R_bar={m['R_bar']:.3f} "
                       f"(raw {m['R_bar_raw']:.3f}) viol={m['viol_rate']:.4f} cost={m['cost_mean']:.3g} "
                       f"eta={m['eta_mov_mean']:.3f} rep={m['rep_frac']:.3f}")
        safe_print(f"  {name:<9} TB {len(Rs)} điểm = {sum(Rs) / len(Rs):.3f}   ({time.perf_counter() - t0:.0f} s)")
    out = results_root(cfg) / "diag" / f"scripted_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)
    safe_print(f"-> {out}")


if __name__ == "__main__":
    main()
