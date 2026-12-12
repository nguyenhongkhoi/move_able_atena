"""Chẩn đoán: cho phép TẮT BỚT anten ở bước beam cuối (WMMSE + co chi), dùng chung cho mọi phương pháp.

Lý do: nghiệm tối ưu không được giảm khi tăng N (tắt anten thừa, w_n = 0, thì cận rò rỉ không đổi),
nhưng rate đo được giảm sau N = 5–6 vì chi co mạnh. Script này kiểm tra lấy lại được bao nhiêu rate.

Cách làm (chỉ dùng thông tin AP có: kênh ƯỚC LƯỢNG est):
  - ứng viên 0: WMMSE trên đủ N anten (đúng như bản gốc);
  - tham lam lùi: từ tập hiện tại, thử bỏ từng anten -> WMMSE trên tập con -> co chi (cận đang dùng)
    -> rate ước lượng sum_k log2(1 + SINR(est Hc)); giữ cách bỏ tốt nhất; lặp đến khi còn --min-keep anten;
  - chọn tập (kể cả tập đủ N) có rate ước lượng cao nhất cho từng instance.
Anten tắt vẫn ở nguyên vị trí (không đổi chuyển động); hàng w_n = 0 nên không góp vào cận.
Chỉ vá step_controls khi beam cuối là "wmmse" (QiRL thực thi bf_mode="wmmse"; PGA có bf_mode wmmse);
rollout của bộ chấm QiRL dùng bf_mode learned nên không bị ảnh hưởng.

Dùng như evaluate_virtual_aod.py, thêm --min-keep (mặc định 3), chạy qua run_with_overrides:
  python code/Rl_code/run_with_overrides.py --chi-mode aod_grid -- code/Rl_code/diag_antenna_off.py \
      --min-keep 3 evaluate --methods pga_wmmse --antennas 8 --mu 0.1 --train-seed 4 --seed-base 204000 --out <dir>
"""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envs import CovertMAEnv  # noqa: E402
from envs.beamforming import project_power, sinr, wmmse  # noqa: E402
import evaluate_virtual_aod as eva  # noqa: E402

MIN_KEEP = 3
STATS = {"instances": 0, "active_sum": 0.0, "reduced": 0, "gain_sum": 0.0}


def sub_wmmse(env, est, idx, mu_w, mu_rel):
    """WMMSE chỉ trên các anten idx [B, m]; trả W [B, N, K] với hàng anten tắt = 0."""
    H = est["H"]
    B, N, K = H.shape
    m = idx.shape[1]
    S = est["Sigma_k"]
    Kc = S.shape[1]
    Hs = H.gather(1, idx[:, :, None].expand(B, m, K))
    Ss = S.gather(2, idx[:, None, :, None].expand(B, Kc, m, N)).gather(3, idx[:, None, None, :].expand(B, Kc, m, m))
    Gs = est["G0"].gather(1, idx[:, :, None].expand(B, m, N)).gather(2, idx[:, None, :].expand(B, m, m))
    Ws = wmmse(Hs, Ss, Gs, mu_w, env.p_max, env.wmmse_iters, env.bisection_steps, mu_rel=mu_rel)
    W = torch.zeros(B, N, K, dtype=Ws.dtype, device=Ws.device)
    return W.scatter(1, idx[:, :, None].expand(B, m, K), Ws)


def est_rate(env, est, W0):
    """Rate covert ước lượng sau chiếu công suất và co chi (giống warm_beamformer_once)."""
    W0 = project_power(W0.to(torch.complex128), env.p_max)
    W, _ = env.chi_rescale(W0, est, torch.full_like(env.p_max, env.p_th))
    return torch.log2(1. + sinr(est["Hc"], W)).sum(-1)


def subset_beam(env, est, a_mu):
    mu_w, mu_rel = env.mu_mmse(est, a_mu), env.mu_rel(a_mu)
    H = est["H"]
    B, N, _ = H.shape
    full = wmmse(H, est["Sigma_k"], est["G0"], mu_w, env.p_max, env.wmmse_iters, env.bisection_steps, mu_rel=mu_rel)
    best_W, best_r = full, est_rate(env, est, full)
    base_r = best_r.clone()
    best_m = torch.full((B,), N, dtype=torch.long, device=H.device)
    idx = torch.arange(N, device=H.device).expand(B, N).clone()
    rows = torch.arange(B, device=H.device)
    for m in range(N - 1, max(MIN_KEEP, 1) - 1, -1):
        keeps, beams, rates = [], [], []
        for j in range(m + 1):                         # bỏ phần tử thứ j của tập hiện tại
            keep = torch.cat((idx[:, :j], idx[:, j + 1:]), dim=1)
            W = sub_wmmse(env, est, keep, mu_w, mu_rel)
            keeps.append(keep), beams.append(W), rates.append(est_rate(env, est, W))
        rates = torch.stack(rates, dim=1)              # [B, m+1]
        pick = rates.argmax(dim=1)
        idx = torch.stack(keeps, dim=1)[rows, pick]    # [B, m]
        W_m = torch.stack(beams, dim=1)[rows, pick]
        r_m = rates[rows, pick]
        better = r_m > best_r
        best_W = torch.where(better[:, None, None], W_m, best_W)
        best_r = torch.where(better, r_m, best_r)
        best_m = torch.where(better, torch.full_like(best_m, m), best_m)
    STATS["instances"] += B
    STATS["active_sum"] += best_m.double().sum().item()
    STATS["reduced"] += int((best_m < N).sum().item())
    STATS["gain_sum"] += (best_r - base_r).sum().item()
    return best_W


_original_step_controls = CovertMAEnv.step_controls


def patched_step_controls(self, T_raw=None, W_raw=None, a_mu=None, margin_db=None, rescale=None, bf_mode=None,
                          W_fixed=None, W_res=None, beamformer=None):
    mode = bf_mode or self.itf["bf_mode"]
    if mode == "wmmse" and W_fixed is None and W_raw is None and beamformer is None:
        a = (torch.zeros(self.B, dtype=torch.float64, device=self.device) if a_mu is None
             else a_mu.to(torch.float64))
        beamformer = lambda est: subset_beam(self, est, a)  # noqa: E731
    return _original_step_controls(self, T_raw=T_raw, W_raw=W_raw, a_mu=a_mu, margin_db=margin_db,
                                   rescale=rescale, bf_mode=bf_mode, W_fixed=W_fixed, W_res=W_res,
                                   beamformer=beamformer)


def main():
    global MIN_KEEP
    argv = sys.argv[1:]
    if "--min-keep" in argv:
        i = argv.index("--min-keep")
        MIN_KEEP = int(argv[i + 1])
        del argv[i:i + 2]
    sys.argv = [sys.argv[0], *argv]
    CovertMAEnv.step_controls = patched_step_controls
    print(f"ANTENNA_OFF min_keep={MIN_KEEP}", flush=True)
    eva.main()
    n = max(STATS["instances"], 1)
    print(f"ANTENNA_OFF_STATS slots_x_instances={STATS['instances']} mean_active={STATS['active_sum'] / n:.4f} "
          f"reduced_frac={STATS['reduced'] / n:.4f} mean_est_gain={STATS['gain_sum'] / n:.6f}", flush=True)


if __name__ == "__main__":
    main()
