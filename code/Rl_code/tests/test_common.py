"""Unit test common/: config, CSV logger, leaderboard, plotter (dữ liệu giả)."""
from __future__ import annotations

import random

from common.best_tracker import BestTracker, update_leaderboard
from common.config_manager import apply_overrides, deep_merge, load_config, save_yaml
from common.logger import ENCODING, CSVLogger, read_csv, write_csv
from common.make_table1 import build
from common.paths import DEFAULT_CONFIG
from common.plotter import build_sweep_table, compare
from common.timer import fmt_hms


def test_config_roundtrip_and_overrides(tmp_path):
    cfg = load_config(DEFAULT_CONFIG, ["ppo.lr=3e-4", "system.N=8", "env.antenna_mode=fpa"])
    assert cfg["ppo"]["lr"] == 3e-4 and cfg["system"]["N"] == 8 and cfg["env"]["antenna_mode"] == "fpa"
    p = tmp_path / "config.yaml"
    save_yaml(cfg, p)
    assert load_config(p) == cfg                       # chạy lại y hệt từ config đã lưu
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    assert apply_overrides({}, ["x.y=[1, 2]"]) == {"x": {"y": [1, 2]}}


def test_csv_logger_utf8sig_append(tmp_path):
    p = tmp_path / "log.csv"
    log = CSVLogger(p)
    log.write({"episode": 1, "reward": 1.5, "ghi_chú": "thử"})
    log2 = CSVLogger(p)                                  # mô phỏng --resume
    log2.write({"episode": 2, "reward": 2.5, "ghi_chú": "tiếp"})
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")             # BOM utf-8-sig (Excel)
    rows = read_csv(p)
    assert [r["episode"] for r in rows] == [1, 2] and rows[1]["ghi_chú"] == "tiếp"
    assert p.read_text(encoding=ENCODING).count("episode") == 1


def test_best_tracker_and_leaderboard(tmp_path, capsys):
    bt = BestTracker("R_bar", "max", constraint_key="viol_rate", constraint_max=0.01)
    assert bt.update({"R_bar": 1.0, "viol_rate": 0.0}, 1)
    assert not bt.update({"R_bar": 2.0, "viol_rate": 0.5}, 2)     # vi phạm -> không nhận
    assert bt.update({"R_bar": 1.5, "viol_rate": 0.0}, 3) and bt.best == 1.5
    for i, v in enumerate([1.0, 3.0, 2.0]):
        d = tmp_path / "lagppo_ma" / f"run{i}"
        d.mkdir(parents=True)
        save_yaml({"seed": i}, d / "config.yaml")
        update_leaderboard(tmp_path, {"run_id": f"run{i}", "algo_tag": "lagppo_ma", "R_bar": v}, "R_bar")
    rows = read_csv(tmp_path / "leaderboard.csv")
    assert [r["is_best"] for r in rows] == [False, True, False]
    assert (tmp_path / "lagppo_ma" / "BEST_config.yaml").exists()
    assert "★ BEST CONFIG [lagppo_ma|default]: run1" in capsys.readouterr().out


def test_fmt_hms():
    assert fmt_hms(3725) == "01:02:05"


def test_plotter_compare_synthetic(tmp_path):
    """Plotter chạy được trên dữ liệu giả đúng định dạng -> sinh comparison.csv và hình."""
    rnd = random.Random(0)
    for algo, mode in (("lagppo", "ma"), ("lagppo", "fpa"), ("hung_ppo", "ma")):
        for seed in range(2):
            d = tmp_path / f"{algo}_{mode}" / f"20260101_000000_{algo}_{mode}_seed{seed}"
            d.mkdir(parents=True)
            run_id = d.name
            tl = CSVLogger(d / "train_log.csv")
            for it in range(30):
                tl.write({"iteration": it, "env_steps": it * 1000, "reward": it * 0.1 + rnd.random()})
            CSVLogger(d / "summary.csv").write({
                "run_id": run_id, "algo": algo, "algo_tag": f"{algo}_{mode}", "antenna_mode": mode,
                "experiment": "default", "seed": seed, "N": 6, "L": 4, "mu_a": 0.0,
                "R_bar": 5 + rnd.random(), "viol_rate": 0.0, "train_time_s": 100 + seed,
                "inference_time_ms": 1.0 + seed, "is_smoke_test": False})
            sw = CSVLogger(d / "eval_sweep.csv")
            for x in (0, 10, 20, 30):
                sw.write({"algo": algo, "algo_tag": f"{algo}_{mode}", "antenna_mode": mode,
                          "seed": seed, "run_id": run_id, "sweep": "p_max", "x": x,
                          "R_bar": x / 10 + rnd.random(), "viol_rate": 0.0})
    out = compare(tmp_path)
    assert (tmp_path / "comparison.csv").exists()
    assert (tmp_path / "comparison_sweeps.csv").exists()
    names = {p.name for p in out["figures"]}
    assert "F2_convergence_default.png" in names and "F5_rate_vs_pmax.pdf" in names
    comp = read_csv(tmp_path / "comparison.csv")
    assert {r["algo_tag"] for r in comp} == {"lagppo_ma", "lagppo_fpa", "hung_ppo_ma"}
    assert all(r["n_seeds"] == 2 for r in comp)


def test_monet_reports_keep_antenna_counts_and_experiments_separate(tmp_path):
    sweeps = []
    for exp, n, rate in (("monet_fd", 4, 4), ("monet_fd", 6, 6), ("monet_fd", 8, 8),
                         ("monet_fd_pilot_control", 6, 10)):
        run_id = f"{exp}_N{n}"
        run = tmp_path / "qppo_ma" / run_id
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(f"N: {n}\n", encoding="utf-8")
        summary = {"algo": "qppo", "algo_tag": "qppo_ma", "antenna_mode": "ma", "experiment": exp,
                   "run_id": run_id, "seed": 0, "N": n, "p_max_dBm": 30, "R_bar": rate, "viol_rate": 0}
        sweep = {**summary, "sweep": "p_max", "x": 30}
        n_sweep = {**sweep, "sweep": "N", "x": n}
        write_csv(run / "summary.csv", [summary])
        write_csv(run / "eval_sweep.csv", [sweep, n_sweep])
        update_leaderboard(tmp_path, summary, "R_bar")
        sweeps.extend([sweep, n_sweep])

    table, _ = build(tmp_path, None, "monet_fd", [30], True, None, (), antennas=4)
    assert table[0]["30 dBm|mean"] == 4
    assert [table[0][f"N={n}|mean"] for n in (4, 6, 8)] == [4, 6, 8]
    rows = read_csv(tmp_path / "leaderboard.csv")
    assert len(rows) == 4 and all(r["is_best"] for r in rows)
    assert (tmp_path / "qppo_ma" / "BEST_config_monet_fd_N4.yaml").is_file()
    grouped = build_sweep_table(sweeps, tmp_path / "comparison_sweeps.csv")
    assert {(r["experiment"], r["N"]): r["R_bar_mean"] for r in grouped if r["sweep"] == "p_max"} == {
        ("monet_fd", 4): 4, ("monet_fd", 6): 6, ("monet_fd", 8): 8, ("monet_fd_pilot_control", 6): 10}
    assert {(r["x"], r["N"]) for r in grouped if r["sweep"] == "N" and r["experiment"] == "monet_fd"} == {
        (4, None), (6, None), (8, None)}
    figures = {p.name for p in compare(tmp_path)["figures"]}
    assert all(f"F5_rate_vs_pmax_monet_fd_N{n}.pdf" in figures for n in (4, 6, 8))
    assert "F6_rate_vs_N_monet_fd.pdf" in figures
