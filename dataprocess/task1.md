# Task 1 Defaults

- SFT train parquet: `data/abforge_task1_sft/train.parquet`
- SFT val parquet: `data/abforge_task1_sft/val.parquet`
- RL train parquet: `data/abforge_task1_rl/train.parquet`
- RL val parquet: `data/abforge_task1_rl/val.parquet`
- Training consumes the unified mixture built by `prepare_combined.py`
  (`data/abforge_combined_sft` / `data/abforge_combined_rl`).
- Reward endpoint: `http://127.0.0.1:6010/get_reward` (unified server; routed
  to the Task 1 judge by `data_source`).
- Data source: rows flagged `in_sft_task1` / `in_rl_task1` in the released
  table (`--dataset`, default `SlowGuess/abforge-data`).
- Data filter: keep papers with 1-6 GT focuses by default (`--min_gt 1
  --max_gt 6`), which is what the released SFT and RL runs used. Note this is
  deliberately wider on the low end than the "2-6" wording in the prompt
  template: single-objective papers stay in the training pool, while the
  Ablation-Eval evaluation sets are strictly 2-6.
- Output format: `<Result>` with 2-6 bullets. Each bullet contains
  `- Target Module: ...` and an indented `- Research Question: ...`.
- The RL reward applies a count penalty configured through `TASK1_COUNT_*`
  environment variables (`reward/task1_candidate_utils.py`; training values in
  `scripts/serve_reward_api.sh`). Evaluation reports `count_penalty` only as a
  diagnostic; it is not part of the Task 1 Score.
