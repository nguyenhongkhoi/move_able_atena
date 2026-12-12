"""Chạy một script bất kỳ của code/Rl_code với ghi đè cấu hình MONET, không sửa script đó.

Mọi script nạp cấu hình qua common.config_manager.load_config; wrapper thay hàm này TRƯỚC khi script
được import, nên mọi env tạo trong script (train, nhãn, critic, validation) đều dùng cùng ghi đè.
Chỉ ghi đè các cấu hình đầy đủ (có khối "monet"); config.yaml của checkpoint (chỉ có system/beam) giữ nguyên.

Ví dụ (từ thư mục gốc dự án):
  python code/Rl_code/run_with_overrides.py --chi-mode aod_grid -- code/Rl_code/train_fourier_array.py \
      prepare --antennas 8 --out <thư mục>
"""

import argparse
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import config_manager  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chi-mode", choices=("aod", "aod_grid"))
    parser.add_argument("--chi-grid", type=int)
    parser.add_argument("--user-nu", type=float, help="csi.nu (0 = CSI user hoàn hảo)")
    parser.add_argument("--jam-dBm", type=float, help="monet.P_J_dBm (P_J cố định khi train QiRL theo từng mức jam)")
    parser.add_argument("script", type=Path)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    base = config_manager.load_config

    def load_with_overrides(*a, **k):
        cfg = base(*a, **k)
        if isinstance(cfg, dict) and "monet" in cfg:
            if args.chi_mode is not None:
                cfg["monet"]["chi_mode"] = args.chi_mode
            if args.chi_grid is not None:
                cfg["monet"]["chi_grid"] = args.chi_grid
            if args.user_nu is not None:
                cfg.setdefault("csi", {})["nu"] = args.user_nu
            if args.jam_dBm is not None:
                cfg["monet"]["P_J_dBm"] = args.jam_dBm
            cfg["overrides_applied"] = dict(chi_mode=args.chi_mode, chi_grid=args.chi_grid, user_nu=args.user_nu,
                                            jam_dBm=args.jam_dBm)
        return cfg

    config_manager.load_config = load_with_overrides
    script = args.script.resolve()
    rest = args.script_args[1:] if args.script_args[:1] == ["--"] else args.script_args
    sys.argv = [str(script), *rest]
    sys.path.insert(0, str(script.parent))
    print(f"OVERRIDES chi_mode={args.chi_mode} chi_grid={args.chi_grid} user_nu={args.user_nu} "
          f"jam_dBm={args.jam_dBm}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
