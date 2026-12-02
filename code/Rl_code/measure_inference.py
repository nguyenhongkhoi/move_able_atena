"""Đo thời gian ra quyết định (ms/slot) của agent và baseline, chạy TUẦN TỰ khi máy RẢNH.

    python code/Rl_code/measure_inference.py --src ../code_v6/results
    python code/Rl_code/measure_inference.py --src ../code_v6/results --p_max 0 30 --n_ep 20 --dry_run
    python code/Rl_code/measure_inference.py --plan code/Rl_code/plans/monet_fd.json --N 6 --device cuda --dry_run

Vì sao cần script riêng (BAN_GIAO_PHIEN.md mục 7.4):
- Số inference_time_ms trong kết quả chính đo lúc máy chạy nhiều job song song -> không dùng được.
- evaluate.py GHI ĐÈ eval_sweep.csv / summary.csv của run -> KHÔNG chạy trên kết quả chính. Script này
  CHÉP config.yaml + meta.json + checkpoint của run sang --dst (mặc định results_time) rồi đánh giá bản chép.
- Giao thức đo (giống nhau cho mọi thuật toán): eval_batch = 1 (một AP ra quyết định cho một instance,
  không chia đều thời gian cho batch song song), --n_ep episode ở mỗi mức --p_max,
  bỏ --warmup_ep episode đầu (khởi động CUDA / cvxpy) qua khóa eval.timing_warmup_ep.
  Thời gian = policy.act + beamforming/rescaling phía AP (+ gradient / đích PGA trong state của agent),
  như evaluation.evaluate_point.

Thứ tự: agent (lagppo_ma, lagppo_fpa, mặc định thêm hung_ppo_ma, hung_td3_ma) lấy run seed 0 kịch bản default
trong --src; rồi baseline không học qua run_experiments.py (--results --dst). Job đã có summary.csv trong --dst
được bỏ qua (chạy lại lệnh sau khi bị ngắt là tiếp tục). Cuối cùng in bảng ms/slot.
Bảng I đọc cột này bằng: make_table1.py --time_results results_time

Với --plan, đọc danh sách MONET từ plan, chọn checkpoint theo experiment, N và seed,
rồi đánh giá agent và baseline tuần tự trên cùng thiết bị. Mặc định dùng mọi N trong plan.
Kết quả ghi vào thư mục *_time riêng. --dry_run chỉ in lệnh và báo checkpoint còn thiếu.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.console import safe_print, setup_utf8_stdout  # noqa: E402
from common.logger import read_csv  # noqa: E402
from common.paths import PROJECT_ROOT, resolve_path  # noqa: E402
from monet_plan import ALGOS, build_jobs, fmt  # noqa: E402

DEFAULT_AGENTS = "lagppo_ma,lagppo_fpa,hung_ppo_ma,hung_td3_ma"
DEFAULT_BASELINES = "pga_hold,fpa_wmmse,bsum_pda"
EXCLUDE = ("20261107_180002",)                 # lagppo N4/N8 ghi chung thư mục (lỗi run_id v6)


def _find_run(src: Path, tag: str, seed: int, experiment: str = "default",
              antennas: int | None = None) -> Path | None:
    """Run hoàn tất mới nhất của thuật toán, kịch bản, seed và N."""
    best = None
    for f in sorted((src / tag).glob("*/summary.csv")):
        rows = read_csv(f)
        if not rows:
            continue
        s = rows[0]
        if str(s.get("is_smoke_test")) == "True" or (s.get("experiment") or "default") != experiment:
            continue
        if antennas is not None and s.get("N") != antennas:
            continue
        if int(s.get("seed", -1)) != seed or any(x in f.parent.name for x in EXCLUDE):
            continue
        best = f.parent                       # sorted theo run_id (thời gian) -> giữ cái cuối
    return best


def _model_of(run_dir: Path) -> str | None:
    rows = read_csv(run_dir / "summary.csv")
    m = str(rows[0].get("model_used") or "") if rows else ""
    if m and (run_dir / m).exists():
        return m
    return next((x for x in ("best_model.pt", "best_model_unconstrained.pt", "last.pt")
                 if (run_dir / x).exists()), None)


def _run(cmd: list[str], dry: bool) -> int:
    safe_print(">> " + subprocess.list2cmdline(cmd))
    if dry:
        return 0
    return subprocess.run(cmd, cwd=PROJECT_ROOT).returncode


def _method_tag(method: str) -> str:
    return f"{'lagppo' if method == 'lagppo_mlp' else method}_ma"


def _measure_plan(args: argparse.Namespace, plan: dict, src: Path, dst: Path, common: list[str]) -> int:
    experiment = plan.get("experiment", "monet")
    jobs = build_jobs({**plan, "seeds": [args.seed]})
    sizes = {j["sets"].get("system.N", 6) for j in jobs}
    if args.antennas and not set(args.antennas) <= sizes:
        raise ValueError(f"Plan {experiment} có các mức N={sorted(sizes)}")
    agents = None if args.agents is None else set(filter(None, map(str.strip, args.agents.split(","))))
    baselines = None if args.baselines is None else set(filter(None, map(str.strip, args.baselines.split(","))))
    learned = {j["method"] for j in jobs if ALGOS[j["method"]].get("learned")}
    allowed = learned | {_method_tag(m) for m in learned}
    if (agents or set()) - allowed:
        raise ValueError(f"Agent không có trong plan: {sorted(agents - allowed)}")
    allowed = {j["method"] for j in jobs} - learned
    if (baselines or set()) - allowed:
        raise ValueError(f"Baseline không có trong plan: {sorted(baselines - allowed)}")

    completed = {r.get("benchmark_id") for f in dst.glob("*/*/summary.csv") for r in read_csv(f)}
    dev = ["--device", args.device or "auto"]
    settings = json.dumps([platform.node(), experiment, plan.get("common_set"), plan.get("grid"),
                           common, dev, args.n_ep], sort_keys=True)
    profile = "profile-" + hashlib.sha256(settings.encode("utf-8")).hexdigest()[:16]
    failed = []
    used_ids = set()
    for j in jobs:
        method, n = j["method"], j["sets"].get("system.N", 6)
        if args.antennas and n not in args.antennas:
            continue
        source_id = ""
        checkpoint = None
        if method in learned:
            tag = _method_tag(method)
            if agents is not None and not agents.intersection((method, tag)):
                continue
            run = _find_run(src, tag, j["seed"], experiment, n)
            model = _model_of(run) if run else None
            if model is None:
                safe_print(f"[measure] CHƯA CÓ checkpoint cho {j['name']} ({experiment}) trong {src}")
                failed.append(j["name"])
                continue
            source_id = str(read_csv(run / "summary.csv")[0].get("run_id") or run.name)
            model_stat = (run / model).stat()
            checkpoint = (source_id, model, model_stat.st_size, model_stat.st_mtime_ns)
            cmd = [sys.executable, "code/Rl_code/evaluate.py", "--run", str(run), "--model", model,
                   "--sweeps", "p_max", "--n_ep", str(args.n_ep)]
            if "monet.P_J_dBm" in j["sets"]:
                cmd += ["--set", f"monet.P_J_dBm={fmt(j['sets']['monet.P_J_dBm'])}"]
        else:
            if baselines is not None and method not in baselines:
                continue
            cmd = [sys.executable, j["script"], *j["args"],
                   "--set", f"eval.n_eval_ep_final={args.n_ep}", "--set", "eval.final_sweeps=[p_max]"]
        signature = json.dumps([profile, j, checkpoint], sort_keys=True)
        bench_id = "bench-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
        used_ids.add(bench_id)
        if bench_id in completed and not args.force:
            safe_print(f"[measure] Đã đo {j['name']} ({bench_id})")
            continue
        if checkpoint:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            cmd += ["--out", str(dst / tag / f"{stamp}_{experiment}_N{n}_s{j['seed']}")]
        cmd += [*common, *dev, "--set", f"runtime.benchmark_id={bench_id}",
                "--set", f"runtime.benchmark_profile={profile}"]
        if source_id:
            cmd += ["--set", f"runtime.benchmark_source_run_id={source_id}"]
        if _run(cmd, args.dry_run) != 0:
            failed.append(j["name"])
    if not args.dry_run:
        for f in sorted(dst.glob("*/*/eval_sweep.csv")):
            for r in read_csv(f):
                if r.get("benchmark_id") in used_ids and r.get("sweep") == "p_max":
                    safe_print(f"  {r['algo_tag']} N={r['N']} p={r['p_max_dBm']:g} dBm: "
                               f"{r['inference_time_ms']:.3f} ms/slot ({r['benchmark_device']})")
        if failed:
            safe_print(f"[measure] Thiếu kết quả cho {', '.join(failed)}")
            return 1
    return 0


def main() -> int:
    setup_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", help="file JSON của kịch bản MONET cần benchmark")
    ap.add_argument("--N", "--n", nargs="+", type=int, dest="antennas", help="lọc các mức N trong plan")
    ap.add_argument("--src", help="thư mục kết quả chứa run agent đã train")
    ap.add_argument("--dst", help="thư mục ghi kết quả đo thời gian")
    ap.add_argument("--agents", help="algo_tag hoặc tên agent trong plan, rỗng = bỏ qua")
    ap.add_argument("--baselines", help="tên baseline không học, rỗng = bỏ qua")
    ap.add_argument("--seed", type=int, default=0, help="seed của run agent được đo")
    ap.add_argument("--p_max", type=float, nargs="+", default=[30.0], help="mức p_max (dBm) đo thời gian")
    ap.add_argument("--n_ep", type=int, default=20, help="số episode đo ở mỗi mức p_max")
    ap.add_argument("--warmup_ep", type=int, default=1, help="số episode khởi động bị bỏ khỏi số đo")
    ap.add_argument("--batch", type=int, default=1, help="eval_batch khi đo (1 = độ trễ một instance)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="đo lại cả job đã có trong --dst")
    ap.add_argument("--dry_run", action="store_true", help="chỉ in lệnh")
    args = ap.parse_args()

    plan = json.loads(resolve_path(args.plan).read_text(encoding="utf-8")) if args.plan else None
    if args.antennas and plan is None:
        ap.error("--N dùng cùng --plan")
    if args.batch < 1 or args.n_ep < 1 or args.warmup_ep < 0:
        ap.error("--batch và --n_ep phải dương, --warmup_ep phải không âm")
    default_src = plan.get("results_root", "results_static") if plan is not None else "results"
    args.src = args.src or default_src
    args.dst = args.dst or (f"{plan['name']}_time" if plan is not None else "results_time")
    src, dst = resolve_path(args.src), resolve_path(args.dst)
    if src.resolve() == dst.resolve():
        ap.error("--dst phải khác --src để giữ nguyên kết quả gốc")
    p_list = "[" + ",".join(f"{p:g}" for p in args.p_max) + "]"
    common = ["--set", f"eval.eval_batch={args.batch}", "--set", f"eval.timing_warmup_ep={args.warmup_ep}",
              "--set", f"power.p_max_eval_dBm={p_list}", "--set", f"power.summary_p_max_dBm={args.p_max[-1]:g}",
              "--set", f"runtime.results_root={args.dst}"]
    if plan is not None:
        try:
            return _measure_plan(args, plan, src, dst, common)
        except ValueError as exc:
            ap.error(str(exc))
    args.agents = DEFAULT_AGENTS if args.agents is None else args.agents
    args.baselines = DEFAULT_BASELINES if args.baselines is None else args.baselines
    dev = ["--device", args.device] if args.device else []
    failed: list[str] = []

    # ---- 1) agent có học: chép run -> dst rồi evaluate bản chép
    for tag in [t.strip() for t in args.agents.split(",") if t.strip()]:
        run = _find_run(src, tag, args.seed)
        if run is None:
            safe_print(f"[measure] CHƯA CÓ run {tag} seed {args.seed} (default) trong {src} -> bỏ qua")
            continue
        model = _model_of(run)
        if model is None:
            safe_print(f"[measure] {run} không có checkpoint -> bỏ qua")
            continue
        out = dst / tag / run.name
        if (out / "summary.csv").exists() and not args.force:
            safe_print(f"[measure] đã đo {tag} ({out}) -> bỏ qua (dùng --force để đo lại)")
            continue
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            for f in ("config.yaml", "meta.json", model):
                if (run / f).exists():
                    shutil.copy2(run / f, out / f)
            (out / "summary.csv").unlink(missing_ok=True)     # summary chép nhầm từ lần trước (nếu có)
        cmd = [sys.executable, "code/Rl_code/evaluate.py", "--run", str(out), "--model", model,
               "--sweeps", "p_max", "--n_ep", str(args.n_ep)] + common + dev
        if _run(cmd, args.dry_run) != 0:
            failed.append(tag)

    # ---- 2) baseline không học: run_experiments ghi thẳng vào dst (tuần tự, --parallel 1)
    bl = [b.strip() for b in args.baselines.split(",") if b.strip()]
    if bl:
        cmd = [sys.executable, "code/Rl_code/run_experiments.py", "--only", ",".join(bl),
               "--experiments", "default", "--seeds", "0", "--parallel", "1", "--results", args.dst, "--no_plot",
               "--set", f"eval.n_eval_ep_final={args.n_ep}", "--set", "eval.final_sweeps=[p_max]"]
        cmd += common + dev
        if args.force:
            cmd += ["--force"]
        if _run(cmd, args.dry_run) != 0:
            failed.append("baselines")

    # ---- 3) tổng kết
    if args.dry_run:
        return 0
    safe_print("\n[measure] ms/slot (eval_batch=%d, %d episode, p_max=%s dBm):" % (args.batch, args.n_ep, p_list))
    for f in sorted(dst.glob("*/*/eval_sweep.csv")):
        for r in read_csv(f):
            if str(r.get("sweep", "")).startswith("p_max"):
                safe_print(f"  {str(r['algo_tag']):16s} p={float(r['p_max_dBm']):>4g} dBm: "
                           f"{float(r['inference_time_ms']):9.3f} ms/slot  (R_bar {float(r['R_bar']):.2f}, "
                           f"{r['run_id']})")
    if failed:
        safe_print(f"[measure] LỖI: {', '.join(failed)} -> xem log trong {dst / 'logs'} hoặc console")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
