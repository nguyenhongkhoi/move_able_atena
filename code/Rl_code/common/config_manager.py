"""Đọc / merge / lưu cấu hình YAML — CLAUDE.md mục 5.1.

Cách dùng từ dòng lệnh:
    --config path.yaml --set ppo.lr=3e-4 --set system.N=8

Cấu hình đã lưu `results/<algo>/<run_id>/config.yaml` là cấu hình ĐẦY ĐỦ sau
merge, nên chạy lại y hệt được bằng `--config results/.../config.yaml`.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import resolve_path


def load_yaml(path: str | Path) -> dict:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return _fix_numbers(yaml.safe_load(f) or {})


def save_yaml(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def deep_merge(base: dict, override: dict) -> dict:
    """Merge đệ quy: giá trị trong `override` ghi đè `base` (không sửa input)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _fix_numbers(v: Any) -> Any:
    """PyYAML (YAML 1.1) đọc '3e-4' (không có dấu chấm) thành CHUỖI -> ép lại thành số."""
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            return v
        return int(f) if f.is_integer() and v.strip().lstrip("+-").isdigit() else f
    if isinstance(v, list):
        return [_fix_numbers(x) for x in v]
    if isinstance(v, dict):
        return {k: _fix_numbers(x) for k, x in v.items()}
    return v


def _parse_value(s: str) -> Any:
    """Chuỗi dòng lệnh -> kiểu Python (dùng parser YAML: 1e-4, true, [1,2], null...)."""
    try:
        return _fix_numbers(yaml.safe_load(s))
    except yaml.YAMLError:
        return s


def set_by_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def get_by_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Áp các override dạng 'a.b.c=value'."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override sai định dạng (cần key=value): {item!r}")
        k, v = item.split("=", 1)
        set_by_dotted(cfg, k.strip(), _parse_value(v.strip()))
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None,
                extra: dict | None = None) -> dict:
    """Merge config gốc, `_experiment_`, YAML hiện tại, `extra`, rồi `overrides`."""
    settings = load_yaml(path)
    base_path = settings.pop("_base_", None)
    experiment = settings.pop("_experiment_", None)
    cfg = {}
    if base_path:
        base_file = resolve_path(base_path, Path(resolve_path(path)).parent)
        if not base_file.exists():
            base_file = resolve_path(base_path)
        cfg = load_config(base_file)
    if experiment:
        cfg = apply_experiment(cfg, experiment)
    cfg = deep_merge(cfg, settings)
    if extra:
        cfg = deep_merge(cfg, extra)
    return apply_overrides(cfg, overrides)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Tham số dòng lệnh chung cho mọi script chạy."""
    parser.add_argument("--config", type=str, required=False,
                        default="code/Rl_code/configs/default.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None,
                        help="auto | cpu | cuda | cuda:0 (ghi đè runtime.device)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Ghi đè config, ví dụ --set ppo.lr=3e-4")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Chạy vài episode để kiểm tra toàn pipeline")
    parser.add_argument("--resume", type=str, default=None,
                        help="Đường dẫn thư mục run (hoặc checkpoint) để chạy tiếp")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Kịch bản trong common/experiments.py: default | N4 | N8 | L3..L15 | mu_robust | mao_repro")
    parser.add_argument("--antenna_mode", type=str, default=None, choices=["ma", "fpa"],
                        help="ma (anten di động) | fpa (anten cố định)")
    return parser


def apply_experiment(cfg: dict, name: str) -> dict:
    from .experiments import EXPERIMENTS
    if name not in EXPERIMENTS:
        raise ValueError(f"experiment '{name}' không có; chọn trong {list(EXPERIMENTS)}")
    exp = EXPERIMENTS[name]
    cfg = copy.deepcopy(cfg)
    for k, v in exp["overrides"].items():
        set_by_dotted(cfg, k, copy.deepcopy(v))
    set_by_dotted(cfg, "experiment", name)
    set_by_dotted(cfg, "eval.final_sweeps", list(exp["final_sweeps"]))
    return cfg


def config_from_args(args: argparse.Namespace) -> dict:
    """Merge: file config -> --experiment -> --antenna_mode -> --set -> --device -> --seed -> smoke_test.

    Khi --resume: đọc lại config.yaml đã lưu của run (bỏ qua --config/--experiment).
    """
    if getattr(args, "resume", None):
        run_dir = resolve_path(args.resume)
        run_dir = run_dir.parent if run_dir.is_file() else run_dir
        cfg = load_config(run_dir / "config.yaml", args.overrides)
        if args.device:
            set_by_dotted(cfg, "runtime.device", args.device)
        return cfg
    cfg = load_config(args.config)
    if getattr(args, "experiment", None):
        cfg = apply_experiment(cfg, args.experiment)
    if getattr(args, "antenna_mode", None):
        set_by_dotted(cfg, "env.antenna_mode", args.antenna_mode)
    cfg = apply_overrides(cfg, args.overrides)
    if args.device:
        set_by_dotted(cfg, "runtime.device", args.device)
    set_by_dotted(cfg, "seed", int(args.seed))
    if getattr(args, "smoke_test", False):
        cfg = apply_smoke_test(cfg)
    return cfg


def apply_smoke_test(cfg: dict) -> dict:
    """Thu nhỏ cấu hình để kiểm tra nhanh (giá trị trong runtime.smoke_test)."""
    st = get_by_dotted(cfg, "runtime.smoke_test", {}) or {}
    cfg = copy.deepcopy(cfg)
    mapping = {
        "n_envs": "env.n_envs",
        "n_iters": "ppo.n_iters",
        "N_s": "time.N_s",
        "T_b": "time.T_b",
        "n_eval_ep": "eval.n_eval_ep_final",
        "n_eval_ep_train": "eval.n_eval_ep_during_train",
        "eval_every_iters": "eval.eval_every_iters",
        "eval_batch": "eval.eval_batch",
        "total_env_steps": "td3.total_env_steps",
        "warmup_env_steps": "td3.warmup_env_steps",
        "td3_batch_size": "td3.batch_size",
        "S_max": "bsum.S_max",
        "M_max": "bsum.M_max",
        "pga_iters": "pga.iters_per_slot",
        "n_tune_ep": "eval.n_tune_ep",
    }
    for k, dotted in mapping.items():
        if k in st:
            set_by_dotted(cfg, dotted, st[k])
    set_by_dotted(cfg, "runtime.is_smoke_test", True)
    return cfg
