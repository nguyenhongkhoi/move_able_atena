E8 LIVE EVALUATOR
=================

This package evaluates saved trained policies plus the project's deterministic baselines.
It does not train models. It searches existing result folders for default, MA, N=6 runs
and loads each saved config.yaml and checkpoint for:
  - lagppo_ma (proposed E8)
  - hung_ppo_ma and hung_td3_ma (learned baselines, when saved checkpoints exist)

It evaluates canonical non-learned baselines from code/base_line_code using the shared env:
  pga, pga_hold, pga_oracle, fpa_wmmse, bsum_pda, gs_full

SUPPORTED PROJECT LAYOUTS
-------------------------
- Normal: <project-root>/code/Rl_code and <project-root>/code/base_line_code
- Versioned: <project-root>/code_v11/code/Rl_code and <project-root>/code_v11/code/base_line_code

The script can detect a versioned checkout automatically. You can also pass --project-root.
Search paths are resolved relative to the detected project/version root, then its parent.

RUN FROM YOUR EVALUATOR FOLDER
------------------------------
Example for the layout in the screenshot (versioned checkout in code_v11, saved runs in
code_v11/results and code_v6/results):

   cd D:\\moveable_atena\\E8_live_evaluator
   python E8_live_eval.py --project-root D:\\moveable_atena\\code_v11 --search results --search ..\\code_v6\\results --device cuda

If source runs are elsewhere, add their folder with another --search option. You may omit
--project-root if automatic discovery finds the versioned code folder:

   python E8_live_eval.py --search results --search ..\\code_v6\\results --device cuda

OUTPUTS
-------
results_live_eval/figures/covert_violation_rate.png/.pdf
  Fraction of evaluated slots where true warden leakage exceeds p_th, plotted against p_max.
  This is the project's covert-threshold violation rate, not the detector DEP.

results_live_eval/figures/decision_latency_ms_per_slot.png/.pdf
  Single-instance decision latency (eval_batch=1), including policy decision and the model-based
  computation timed by the project evaluator. This is runtime/inference, not training time.

results_live_eval/comparison_accuracy.csv
results_live_eval/comparison_latency.csv

DEFAULT EVALUATION
------------------
- default scenario: N=6, K=4, MA, seed 0
- p_max: 0, 5, 10, 15, 20, 25, 30 dBm
- violation stats: 200 episodes per p_max, vectorized batch 50
- latency: 20 single-instance episodes at max p_max, plus one warmup episode

Adjust with --seed, --pmax, --episodes, --time-episodes, --batch, --warmup-episodes,
and --device. Requires the project's normal dependencies (PyTorch, PyYAML, Matplotlib).
The ZIP contains the runner and this guide; the project code folders must remain available.
