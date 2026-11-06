"""Train B5 Hung-PPO [Gốc-Hung] — dùng lại trainer PPO của code/Rl_code (không copy code).

    python code/base_line_code/hung_ppo/run.py --seed 0 [--experiment N8] [--antenna_mode fpa] [--smoke_test]

!!! Hung không nêu hyper-param -> bộ khả thi (configs/hung_ppo.yaml); có thể train lại với
!!! bộ khác qua --set ppo.lr=... --set network.actor_hidden=[...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _paths  # noqa: E402,F401

import train as rl_train  # noqa: E402  (code/Rl_code/train.py)

if __name__ == "__main__":
    rl_train.main(_paths.with_default_config(sys.argv[1:], "hung_ppo"))
