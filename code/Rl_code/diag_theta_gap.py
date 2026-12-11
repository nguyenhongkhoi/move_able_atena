"""Chẩn đoán độ bảo thủ của cận AoD Θ trong cận leakage robust (Prop. 2.2, Eq. (15)–(17)).

Mỗi slot, ngay lúc env co χ, so sánh:
  A_cur  = vế trái (17) hiện tại = ||W^H h0^|| + eps_g ||F0^ W|| + (||g0^|| + eps_g) Θ(W, T)
  A_sq   = cận ĐÃ CHỨNG MINH trên tập sai số thật của virtual AoD (hình vuông |δ_x|,|δ_y| <= μ):
           (||g0^|| + eps_g) * [max_{δ trên lưới} ||W^H conj(a(ρ^+δ))|| + Lip * h/√2]
  A_disc = như trên nhưng trên đĩa ||δ|| <= eps_rho (tập mà Lemma của Θ dùng)
với L0 = 1: h0 = g0 conj(a(ρ)) nên phần gain tách được chính xác; chỉ phần AoD được thay.
Lip = 2π Σ_n ||t_n|| ||w_n|| là hằng số Lipschitz của δ -> ||W^H conj(a(ρ^+δ))||, h = bước lưới.
Mặc định (--chi-mode aod) chính sách và χ thực thi KHÔNG đổi; --chi-mode aod_grid cho env thực thi bằng
cận lưới (eval_rate là rate thật của lần chạy đó), các cột *_cur vẫn là phản thực với cận Taylor cũ.
Rate "alt" là phản thực một bước: cùng vị trí, cùng W0, chỉ thay χ, đánh giá trên kênh thật.

Chạy (từ thư mục gốc dự án), ví dụ PGA–WMMSE ở N = 7, train seed 1:
  python code/Rl_code/diag_theta_gap.py --methods pga_wmmse --antennas 7 --train-seed 1 \
      --seed-base 201000 --out results_theta/pga_N7
"""

import argparse
import math
from pathlib import Path
import time

import torch

import evaluate_virtual_aod as eva
from common.logger import write_csv
from common.seed import resolve_device
from envs import CovertMAEnv
from envs.robust_aod import K0, c_coef, gtilde_W, robust_amp_aod, spec_norm
from study_fourier_physics_features import make_ranker
from train_mlp_physics import load_mask_proposer

ORIG_STEP = CovertMAEnv.step_controls
ORIG_CHI = CovertMAEnv.chi_rescale
KEYS = ("chi_cur", "chi_sq", "chi_disc", "ratio_cur_sq", "ratio_cur_disc", "theta", "theta_true_sq",
        "theta_true_disc", "theta_t1", "theta_t2", "theta_t3_lin", "theta_t3_quad", "base_amp", "binding",
        "rate_cur", "rate_sq", "rate_disc", "viol_cur", "viol_sq", "viol_disc", "chi_check")


class Accumulator:
    """Cộng dồn các đại lượng theo slot × instance."""

    def __init__(self):
        self.sums = {key: 0.0 for key in KEYS}
        self.bind_sums = {key: 0.0 for key in KEYS}
        self.count = 0
        self.bind_count = 0

    def add(self, values: dict):
        binding = values["binding"] > 0.5
        for key in KEYS:
            self.sums[key] += float(values[key].sum())
            self.bind_sums[key] += float(values[key][binding].sum())
        self.count += values["binding"].numel()
        self.bind_count += int(binding.sum())

    def row(self):
        out = {key: self.sums[key] / max(self.count, 1) for key in KEYS}
        out.update({f"bind_{key}": self.bind_sums[key] / max(self.bind_count, 1) for key in KEYS
                    if key not in ("binding", "chi_check")})
        out["slots_total"] = self.count
        return out


ACC = None
GRID = 41


def _grid_max(W0, Tc, rho0, half, radius_limit=None):
    """max_δ ||W^H conj(a(ρ0+δ))|| trên lưới GRID×GRID của hình vuông [-half, half]^2.
    radius_limit [B]: chỉ giữ điểm có ||δ|| <= radius_limit (dùng cho đĩa). Trả (max, bán kính phủ)."""
    lin = torch.linspace(-1.0, 1.0, GRID, dtype=torch.float64, device=W0.device)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    unit = torch.stack((gx.flatten(), gy.flatten()), dim=-1)                 # [G2, 2]
    delta = half[:, None, None] * unit[None]                                  # [B, G2, 2]
    phase = K0 * torch.einsum("bnd,bgd->bgn", Tc, rho0[:, None] + delta)
    h = torch.complex(torch.cos(phase), -torch.sin(phase))                    # conj(a)
    amp = torch.linalg.vector_norm(torch.einsum("bnk,bgn->bgk", W0.conj(), h), dim=-1)   # [B, G2]
    cover = (2.0 * half / (GRID - 1)) / math.sqrt(2.0)                         # bán kính phủ của lưới
    if radius_limit is not None:
        far = torch.linalg.vector_norm(delta, dim=-1) > (radius_limit + cover)[:, None]
        amp = amp.masked_fill(far, 0.0)
    return amp.amax(dim=-1), cover


def analyse(env, W0, est, p, chi):
    """Các đại lượng của một slot (gọi ngay khi env co χ, trước khi t tăng)."""
    if env.sampler.Lw != 1:
        raise ValueError("Phép tách gain chính xác chỉ đúng khi L_warden = 1")
    Tc, eps_g, eps_rho, g0n = est["Tc"], est["eps_g"], est["eps_rho"], est["g0_norm"]
    W0 = W0.to(torch.complex128)
    rho0 = est["rho"][:, 0, 0]                                                 # [B, 2] warden, path 0
    cur = robust_amp_aod(W0, est["h0"], est["F0"], g0n, eps_g, Tc, eps_rho, 1)
    # Θ hiện tại và các nhánh (sao chép robust_aod.theta_bound để tách số hạng)
    c = c_coef(Tc, eps_rho)
    wn = torch.linalg.vector_norm(W0, dim=-1)
    t1 = torch.linalg.vector_norm(c, dim=-1) * spec_norm(W0)
    t2 = (c * wn).sum(-1)
    Ax, Ay = gtilde_W(est["F0"][:, :1], Tc, W0)
    t3_lin = K0 * eps_rho * torch.linalg.vector_norm(torch.cat((Ax, Ay), dim=-1), dim=(-2, -1))
    t3_quad = 0.5 * (K0 * eps_rho) ** 2 * ((Tc ** 2).sum(-1) * wn).sum(-1)
    theta = torch.minimum(torch.minimum(t1, t2), t3_lin + t3_quad)
    # ||W^H conj(a^)||: phần không có sai số AoD
    phase0 = K0 * torch.einsum("bnd,bd->bn", Tc, rho0)
    base = torch.linalg.vector_norm(
        torch.einsum("bnk,bn->bk", W0.conj(), torch.complex(torch.cos(phase0), -torch.sin(phase0))), dim=-1)
    lip = K0 * (torch.linalg.vector_norm(Tc, dim=-1) * wn).sum(-1)
    gain = g0n + eps_g
    half_sq = eps_rho / math.sqrt(2.0)                                          # virtual AoD: μ = eps_rho/√2
    max_sq, cover_sq = _grid_max(W0, Tc, rho0, half_sq)
    max_disc, cover_disc = _grid_max(W0, Tc, rho0, eps_rho, radius_limit=eps_rho)
    # Lấy min với cận hiện tại: min của hai cận hợp lệ vẫn hợp lệ.
    a_sq = torch.minimum(gain * (max_sq + lip * cover_sq), cur)
    a_disc = torch.minimum(gain * (max_disc + lip * cover_disc), cur)
    sp = torch.sqrt(p)
    chi_sq = torch.clamp(sp / a_sq.clamp_min(1e-300), max=1.0)
    chi_disc = torch.clamp(sp / a_disc.clamp_min(1e-300), max=1.0)
    chi_cur = torch.clamp(sp / cur.clamp_min(1e-300), max=1.0)
    # Phản thực một bước trên kênh thật (cùng vị trí, cùng W0)
    T_new = Tc + 0.5 * env.A
    out = {}
    for name, factor in (("cur", chi_cur), ("sq", chi_sq), ("disc", chi_disc)):
        W = W0 * factor[:, None, None].to(W0.dtype)
        gam, P_true, _, _ = env._true_slot_sinr_and_leakage(T_new, W, est)
        out[f"rate_raw_{name}"] = torch.log2(1.0 + gam).sum(-1)
        out[f"viol_{name}"] = (P_true > env.p_th * (1 + 1e-9)).double()
    out.update(chi_cur=chi_cur, chi_sq=chi_sq, chi_disc=chi_disc,
               ratio_cur_sq=cur / a_sq, ratio_cur_disc=cur / a_disc, theta=theta,
               theta_true_sq=max_sq - base, theta_true_disc=max_disc - base,
               theta_t1=t1, theta_t2=t2, theta_t3_lin=t3_lin, theta_t3_quad=t3_quad, base_amp=base,
               binding=(chi_cur < 1.0).double(), chi_check=(chi_cur - chi).abs())
    return out


def chi_patched(self, W0, est, p):
    W, chi = ORIG_CHI(self, W0, est, p)
    if getattr(self, "_theta_on", False) and getattr(self, "_theta_rec", None) is None:
        self._theta_rec = analyse(self, W0, est, p, chi)
    return W, chi


def step_patched(self, *args, **kwargs):
    self._theta_on, self._theta_rec = True, None
    try:
        out = ORIG_STEP(self, *args, **kwargs)
    finally:
        self._theta_on = False
    rec, info = self._theta_rec, out[4]
    if rec is not None and ACC is not None:
        eta = info["eta_mov"]
        for name in ("cur", "sq", "disc"):
            rec[f"rate_{name}"] = eta * rec[f"rate_raw_{name}"] * (1.0 - rec[f"viol_{name}"])
        ACC.add(rec)
    return out


def main():
    global ACC, GRID
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=("pga_wmmse", "mps_own_wmmse", "fpa_wmmse"), required=True)
    parser.add_argument("--chi-mode", choices=("aod", "aod_grid"), default="aod",
                        help="Cận env dùng để co chi khi thực thi (aod = Taylor cũ, aod_grid = lưới đĩa)")
    parser.add_argument("--chi-grid", type=int, default=41)
    parser.add_argument("--user-nu", type=float, help="Ghi đè csi.nu (0 = CSI user hoàn hảo)")
    parser.add_argument("--antennas", type=int, choices=range(3, 9), required=True)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=201000)
    parser.add_argument("--mu", type=float, default=0.05)
    parser.add_argument("--power-dBm", type=float, default=30.)
    parser.add_argument("--jam-dBm", type=float, default=20.)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--grid", type=int, default=41, help="Số điểm lưới mỗi trục cho δ")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--mps-proposer", type=Path)
    parser.add_argument("--mps-rankers", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if "mps_own_wmmse" in args.methods and not (args.checkpoint_dir and args.mps_proposer and args.mps_rankers):
        parser.error("mps_own_wmmse cần --checkpoint-dir, --mps-proposer, --mps-rankers")
    if args.episodes % args.batch:
        parser.error("episodes phải chia hết cho batch")
    GRID = args.grid
    # Các thuộc tính evaluate_point đọc
    args.timing = False
    args.tune_episodes = 50
    args.ppo_run, args.ppo_checkpoint = None, "best_model.pt"
    args.selector_train_seed_base = None
    device = resolve_device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    CovertMAEnv.step_controls = step_patched
    base_load = eva.load_config

    def load_with_overrides(path):
        cfg = base_load(path)
        cfg["monet"]["chi_mode"] = args.chi_mode
        cfg["monet"]["chi_grid"] = args.chi_grid
        if args.user_nu is not None:
            cfg["csi"]["nu"] = args.user_nu
        return cfg

    eva.load_config = load_with_overrides
    CovertMAEnv.chi_rescale = chi_patched
    rows = []
    for method in args.methods:
        ranker = proposer = None
        if method == "mps_own_wmmse":
            saved = torch.load(args.mps_rankers, map_location=device, weights_only=True)
            ranker = make_ranker(saved["input_dim"]).to(device).eval()
            ranker.load_state_dict(saved["models"]["physics"])
            proposer = load_mask_proposer(args.mps_proposer, device, "mps")
            if proposer.antennas != args.antennas:
                raise ValueError("MPS checkpoint fitted for a different antenna count")
        ACC = Accumulator()
        start = time.perf_counter()
        summary, _, _ = eva.evaluate_point(args, method, args.mu, device, ranker, proposer=proposer)
        row = dict(method=method, N=args.antennas, train_seed=args.train_seed, seed_base=args.seed_base,
                   mu=args.mu, episodes=summary["episodes"], grid=GRID, chi_mode=args.chi_mode,
                   user_nu="default" if args.user_nu is None else args.user_nu,
                   eval_rate=summary["mean_covert_sum_rate"], eval_chi=summary["chi_mean"],
                   eval_viol=summary["viol_rate"], seconds=time.perf_counter() - start, **ACC.row())
        rows.append(row)
        write_csv(args.out / "theta_summary.csv", rows)
        print(f"THETA {method} N={args.antennas} chi cur/sq/disc = {row['chi_cur']:.4f}/{row['chi_sq']:.4f}/"
              f"{row['chi_disc']:.4f} rate cur/sq/disc = {row['rate_cur']:.4f}/{row['rate_sq']:.4f}/"
              f"{row['rate_disc']:.4f} viol sq/disc = {row['viol_sq']:.4%}/{row['viol_disc']:.4%} "
              f"theta {row['theta']:.4g} vs true_sq {row['theta_true_sq']:.4g}", flush=True)
    print("THETA_DONE", flush=True)


if __name__ == "__main__":
    main()
