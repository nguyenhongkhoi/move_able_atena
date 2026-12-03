"""Sinh file job cho máy chạy từ một KẾ HOẠCH THÍ NGHIỆM (JSON) — bài MONET (2026-12-01).

Mục đích: đổi bất kỳ tham số nhỏ nào (N, K, L0, P_J, eps_a, c_a, c_g, khoảng P_J lúc train, số qubit...)
mà không phải sửa code: viết một file plan, chạy script này trên MÁY CODE (chỉ dùng thư viện chuẩn),
được các file job dạng `stream|tên|script|args` cho launcher `tools_runner/monet_runner.ps1`.

    python code/Rl_code/monet_plan.py code/Rl_code/plans/monet_N_sweep.json
    python code/Rl_code/monet_plan.py code/Rl_code/plans/monet_N_sweep.json --list      # chỉ in danh sách job

Cấu trúc plan (JSON):
    {
      "name": "N_sweep",                      # tiền tố file job + hậu tố results_root
      "experiment": "monet",                  # --experiment (common/experiments.py)
      "results_root": "results_static",       # thư mục kết quả trên máy chạy
      "seeds": [0],                           # agent: mọi seed; baseline không học: chỉ seed đầu
      "common_set": {"monet.P_J_dBm": 20},    # --set áp cho MỌI job
      "grid": {"system.N": [4, 8, 10]},       # tích Descartes; mỗi tổ hợp = 1 biến thể (hậu tố _N8...)
      "algos": ["qppo", "gs_full", "bsum_orig_ma"],   # tên trong ALGOS bên dưới
      "machines": {"busan": 4, "s3060": 3}    # máy -> số luồng song song (stream A, B, ...)
    }
Mọi khóa config (configs/default.yaml) đều đặt được qua common_set / grid. Danh sách tham số hay chỉnh:
idea_structure_RL_model/THAM_SO_MONET.md.

Chia việc: tham lam theo "chi phí" ước lượng (cost) — job nặng nhất đưa vào luồng đang nhẹ nhất,
luồng của mọi máy coi như ngang nhau. Giá trị trong args KHÔNG được có dấu cách (launcher tách theo dấu cách).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from common.console import setup_utf8_stdout

RL = "code/Rl_code"
BL = "code/base_line_code"
OLD = {"monet.chi_mode": "gain_only", "monet.gamma0_mode": "gain_only"}     # thiết kế cũ (không biết AoD)
ORIG = {"env.interface_overrides.rescale": False}                          # đúng bài gốc (không dùng chi)

# tên -> script, args cố định, --set riêng, có học không, chi phí tương đối (1 ~ 30 phút baseline nhẹ)
ALGOS: dict[str, dict] = {
    # ---- agent đề xuất (train)
    "qppo": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/qppo.yaml"], learned=True, cost=8),
    "qppo_hybrid": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/qppo_hybrid.yaml"], learned=True, cost=8),
    "qppo_amplitude_mlp": dict(script=f"{RL}/train.py",
                               args=["--config", f"{RL}/configs/qppo_amplitude_mlp.yaml"], learned=True, cost=8),
    "qppo_amplitude_6q_all": dict(script=f"{RL}/train.py",
                                  args=["--config", f"{RL}/configs/qppo_amplitude_6q_all.yaml"], learned=True, cost=8),
    "ppo_mlp_matched_amp": dict(script=f"{RL}/train.py",
                                args=["--config", f"{RL}/configs/ppo_mlp_matched_amp.yaml"], learned=True, cost=8),
    "ppo_fourier_mlp": dict(script=f"{RL}/train.py",
                            args=["--config", f"{RL}/configs/ppo_fourier_mlp.yaml"], learned=True, cost=8),
    "ppo_mlp_matched": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/ppo_mlp_matched.yaml"], learned=True, cost=8),
    "lagppo_mlp": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/default.yaml"], learned=True, cost=8),
    "qppo_scratch": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/qppo_scratch.yaml"], learned=True, cost=8),
    "qppo_boost": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/qppo_boost.yaml"], learned=True, cost=8),
    "lagppo_scratch": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/lagppo_scratch.yaml"], learned=True, cost=8),
    "lagppo_boost": dict(script=f"{RL}/train.py", args=["--config", f"{RL}/configs/lagppo_boost.yaml"], learned=True, cost=8),
    # ---- baseline chính: model cũ giải bài mới (thầy chốt 2026-12-01)
    "bsum_orig_ma": dict(script=f"{BL}/bsum_pda/run.py", args=[], set={"algo": "bsum_pda_orig", **ORIG}, cost=6),
    "bsum_orig_fpa": dict(script=f"{BL}/bsum_pda/run.py", args=["--antenna_mode", "fpa"],
                          set={"algo": "bsum_pda_orig", **ORIG}, cost=5),
    "hung_ppo_orig": dict(script=f"{BL}/hung_ppo/run.py", args=[], set={"algo": "hung_ppo_orig"}, learned=True, cost=1),
    "hung_td3_orig": dict(script=f"{BL}/hung_td3/train.py", args=[], set={"algo": "hung_td3_orig"}, learned=True, cost=2),
    "fpa_wmmse_conf": dict(script=f"{BL}/fpa_wmmse/run.py", args=[], set={"algo": "fpa_wmmse_conf", **OLD}, cost=1),
    "pga_hold_conf": dict(script=f"{BL}/pga/run.py", args=["--config", f"{BL}/configs/pga_hold.yaml"],
                          set={"algo": "pga_hold_conf", **OLD}, cost=0.5),
    "gs_full_confdesign": dict(script=f"{BL}/gs_full/run.py", args=[], set={"algo": "gs_full_confdesign", **OLD}, cost=1),
    # ---- ablation (có thiết kế mới) + cận tham chiếu
    "gs_full": dict(script=f"{BL}/gs_full/run.py", args=[], cost=1),
    "gs_full_nullF0": dict(script=f"{BL}/gs_full/run.py", args=[],
                           set={"algo": "gs_full_nullF0", "monet.gamma0_mode": "gain_only"}, cost=1),
    "fpa_wmmse": dict(script=f"{BL}/fpa_wmmse/run.py", args=[], cost=1),
    "pga_hold": dict(script=f"{BL}/pga/run.py", args=["--config", f"{BL}/configs/pga_hold.yaml"], cost=0.5),
    "pga_oracle_best": dict(script=f"{BL}/pga_oracle/run.py", args=["--config", f"{BL}/configs/pga_oracle_best.yaml"], cost=4),
    "bsum_chi_ma": dict(script=f"{BL}/bsum_pda/run.py", args=[], cost=6),
}

for name, override in (
    ("qppo_amplitude_all", {"network.amplitude.readout": "z_zz_all"}),
    ("qppo_amplitude_6q", {"network.amplitude.n_qubits": 6}),
    ("qppo_amplitude_no_local", {"network.amplitude.local_block": False}),
    ("qppo_amplitude_pga3_w8", {"env.pga_target_iters": 3, "beamforming.wmmse_iters": 8}),
    ("qppo_amplitude_pga1_w3", {"env.pga_target_iters": 1, "beamforming.wmmse_iters": 3}),
):
    ALGOS[name] = {**ALGOS["qppo_amplitude_mlp"], "set": {"algo": name, **override}}


def fmt(v) -> str:
    """Giá trị --set không dấu cách: list -> [a,b], bool -> true/false, None -> null."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt(x) for x in v) + "]"
    s = str(v)
    if " " in s:
        raise ValueError(f"giá trị có dấu cách: {s!r}")
    return s


def suffix(combo: dict) -> str:
    parts = []
    for k, v in combo.items():
        short = k.split(".")[-1].replace("_dBm", "").replace("_", "")
        parts.append(f"{short}{fmt(v).replace(',', '-').replace('[', '').replace(']', '')}")
    return ("_" + "_".join(parts)) if parts else ""


def build_jobs(plan: dict) -> list[dict]:
    grid = plan.get("grid") or {}
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])] or [{}]
    seeds = plan.get("seeds") or [0]
    jobs = []
    for algo in plan["algos"]:
        if algo not in ALGOS:
            raise KeyError(f"algo '{algo}' không có trong ALGOS ({', '.join(ALGOS)})")
        spec = ALGOS[algo]
        for combo in combos:
            for seed in (seeds if spec.get("learned") else seeds[:1]):
                sets = {**(plan.get("common_set") or {}), **spec.get("set", {}), **combo,
                        "runtime.results_root": plan.get("results_root", "results_static")}
                args = list(spec["args"]) + ["--experiment", plan.get("experiment", "monet"), "--seed", str(seed)]
                for k, v in sets.items():
                    args += ["--set", f"{k}={fmt(v)}"]
                jobs.append({"name": f"{algo}{suffix(combo)}_s{seed}", "method": algo, "seed": seed,
                             "sets": sets, "script": spec["script"], "args": args,
                             "cost": float(spec.get("cost", 1))})
    return jobs


def assign(jobs: list[dict], machines: dict) -> dict:
    """Tham lam: job nặng nhất vào luồng nhẹ nhất. Trả về {máy: [(stream, job), ...]}."""
    streams = [(m, chr(ord("A") + i)) for m, n in machines.items() for i in range(int(n))]
    if not streams:
        raise ValueError("plan.machines rỗng")
    load = {s: 0.0 for s in streams}
    out: dict = {m: [] for m in machines}
    for job in sorted(jobs, key=lambda j: -j["cost"]):
        s = min(streams, key=lambda x: load[x])
        load[s] += job["cost"]
        out[s[0]].append((s[1], job))
    for m in out:
        out[m].sort(key=lambda x: x[0])
    return out, load


def main(argv: list[str] | None = None) -> None:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--out_dir", default="tools_runner/jobs")
    ap.add_argument("--list", action="store_true", help="chỉ in job, không ghi file")
    ap.add_argument("--seed", type=int, action="append", help="chọn seed cụ thể, dùng lặp lại nếu cần")
    ap.add_argument("--antennas", type=int, nargs="+", help="ghi đè lưới system.N trong plan")
    ap.add_argument("--algo", action="append", help="chỉ lấy thuật toán này trong plan, dùng lặp lại nếu cần")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if a.seed is not None:
        plan["seeds"] = list(dict.fromkeys(a.seed))
    if a.antennas is not None:
        plan.setdefault("grid", {})["system.N"] = list(dict.fromkeys(a.antennas))
    if a.algo is not None:
        if not set(a.algo) <= set(plan["algos"]):
            ap.error("--algo phải có trong plan")
        plan["algos"] = list(dict.fromkeys(a.algo))
    jobs = build_jobs(plan)
    per_machine, load = assign(jobs, plan.get("machines") or {"local": 1})
    out_dir = Path(a.out_dir)
    if not a.list:
        out_dir.mkdir(parents=True, exist_ok=True)
    print(f"plan '{plan.get('name')}': {len(jobs)} job")
    for m, lst in per_machine.items():
        lines = [f"{s}|{j['name']}|{j['script']}|{' '.join(j['args'])}" for s, j in lst]
        tot = {s: load[(m, s)] for s in sorted({s for s, _ in lst})}
        print(f"  {m}: {len(lst)} job, tải theo luồng {tot}")
        for ln in lines:
            print("    " + ln)
        if not a.list and lines:
            f = out_dir / f"{plan.get('name', 'plan')}_{m}.txt"
            f.write_text("\n".join(lines) + "\n", encoding="ascii")
            print(f"    -> {f}")


if __name__ == "__main__":
    sys.exit(main())
