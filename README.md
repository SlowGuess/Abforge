# ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design

<p align="center">
    <a href="https://arxiv.org/abs/2612.49973"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
    <a href="https://slowguess.github.io/Abforge/"><img src="https://img.shields.io/badge/Project-Page-167563?logo=githubpages&amp;logoColor=white" alt="Project Page"></a>
    <a href="https://huggingface.co/collections/SlowGuess/abforge-6a2ac561d0e97f11e409dd75"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20Data-ffcc4d" alt="Hugging Face"></a>
</p>

<p align="center">
    <a href="https://slowguess.github.io/Abforge/"><img src="./docs/assets/abforge-overview-poster.jpg" width="80%" alt="ABForge in 60 seconds: overview video"></a>
</p>
<p align="center"><em>▶ Click the image to watch the 60-second silent overview on the project page.</em></p>

## 📖 Abstract

Ablation studies test which components of a method are responsible for its results. Designing one requires two decisions: what to test, and how to test it with a controlled comparison that changes only the target factor. We formulate these decisions as two tasks, *Ablation Objective Identification* and *Ablation Experiment Synthesis*, and present ABForge, a post-training framework for both. ABForge reconstructs complete ablation specifications from papers, recovering the baselines and protocols that ablation sections leave out, and synthesizes reasoning traces with an audit loop: a generator that sees only the paper's ablation-free context drafts an answer, and an auditor that sees the full paper critiques it. We train Qwen-3-8B on these traces with SFT and then GRPO with task-specific rewards, yielding ABForge-8B. To evaluate both tasks, we introduce Ablation-Eval, a benchmark of 1,000 expert-annotated instances with target-specific rubrics. On a 200-instance evaluation subset, ABForge-8B improves objective identification from 45.8 to 59.2 and experiment synthesis from 51.8 to 67.8, outperforming all evaluated open-source models released before it, including much larger ones. It also improves over the base model on the external AbGen and AblationBench benchmarks. Removing the audit loop lowers experiment synthesis by 10.3 points.

<div align="center">
<img src="./assets/overview.png" width="80%"/>
<p><em>Overview of ABForge.</em></p>
</div>


## 🔗 Resources

- Models & data (Hugging Face collection): [`SlowGuess/ABForge`](https://huggingface.co/collections/SlowGuess/abforge-6a2ac561d0e97f11e409dd75)
- Released model: [`SlowGuess/ABForge-Qwen3-8B`](https://huggingface.co/SlowGuess/ABForge-Qwen3-8B) —
  one unified checkpoint for both tasks, with its
  [`-SFT`](https://huggingface.co/SlowGuess/ABForge-Qwen3-8B-SFT) and
  [`-RL`](https://huggingface.co/SlowGuess/ABForge-Qwen3-8B-RL) stage ablations
- Task-specific specialists (ablation of task sharing):
  [`-Task1`](https://huggingface.co/SlowGuess/ABForge-Qwen3-8B-Task1) /
  [`-Task2`](https://huggingface.co/SlowGuess/ABForge-Qwen3-8B-Task2), each also in `-SFT` and `-RL` variants
- Training & evaluation data: [`SlowGuess/abforge-data`](https://huggingface.co/datasets/SlowGuess/abforge-data) —
  also hosts per-paper generations and judge outputs for 23 models under `outputs/`

ABForge covers two tasks:

- **Task 1 — Ablation Objective Identification:** identify the key ablation
  objectives / research questions a paper should investigate.
- **Task 2 — Ablation Experiment Synthesis:** produce a rigorous ablation
  experiment (objective, baseline setup, variants, fixed protocols & metrics).

ABForge trains a **single unified model** that handles both tasks: Task 1 and
Task 2 examples are mixed at a 1:1 ratio in both the SFT and RL stages, and
during RL each rollout is routed to its task-specific reward by the sample's
`data_source` field.

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/SlowGuess/Abforge.git
cd Abforge

conda create -n abforge python=3.10 -y
conda activate abforge

# Pinned versions of the training environment (CUDA 12.4), then the customized verl stack.
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install -e verl_proj
```

The repository keeps ABForge-specific code **outside** `verl_proj/` where
possible, so the framework and the project code stay decoupled.

### Configuration

ABForge is driven by a few environment variables; set them in your shell or job
launcher before running the scripts below:

```bash
export ABFORGE_ROOT=/path/to/Abforge       # repo root
export MODEL_PATH=Qwen/Qwen3-8B            # base model to train

# OpenAI-compatible judge endpoint (hosted API or local vLLM)
export JUDGE_API_BASE=http://127.0.0.1:8000/v1
export JUDGE_API_KEY=dummy
export JUDGE_MODEL=<your-judge-model>

# unified reward server port
export COMBINED_REWARD_PORT=6010
```

### Data

Full training and evaluation data is available at
[`SlowGuess/abforge-data`](https://huggingface.co/datasets/SlowGuess/abforge-data).

`train/` is a single table with one row per paper: the paper context is stored
once, boolean `in_*` columns say which split each paper belongs to, and the task
supervision hangs off the same row. The preprocessing scripts read it directly
and apply their own filtering, so no pre-filtered training file is needed.

```bash
hf download SlowGuess/abforge-data --repo-type dataset \
  --include "train/*.parquet" "eval/*" --local-dir data
```

Convert each task's training data to parquet. Pass the local `data/train`
directory downloaded above, or omit `--dataset` to stream it from the Hub:

```bash
# SFT
python dataprocess/prepare_sft.py --task 1 \
  --dataset data/train \
  --local_dir data/abforge_task1_sft

python dataprocess/prepare_sft.py --task 2 \
  --dataset data/train \
  --local_dir data/abforge_task2_sft

# RL
python dataprocess/prepare_task1_rl.py \
  --dataset data/train \
  --local_dir data/abforge_task1_rl

python dataprocess/prepare_task2_rl.py \
  --dataset data/train \
  --local_dir data/abforge_task2_rl
```

Then merge them into the unified (mixed 1:1) training sets consumed by the
training scripts:

```bash
python dataprocess/prepare_combined.py --mode sft \
  --task1_dir data/abforge_task1_sft --task2_dir data/abforge_task2_sft \
  --out_dir data/abforge_combined_sft

python dataprocess/prepare_combined.py --mode rl \
  --task1_dir data/abforge_task1_rl --task2_dir data/abforge_task2_rl \
  --out_dir data/abforge_combined_rl
```

The Ablation-Eval files are under `data/eval/`. Use
`ablationbench_1000.jsonl` for the full benchmark and
`ablationbench_200.jsonl` for the fixed 200-instance evaluation subset (also used
for human evaluation).

> **Task defaults.** Task 1 SFT/RL preprocessing keeps papers with 1–6
> ground-truth focuses by default, matching the released runs. The evaluation
> sets are strictly 2–6. See
> [`dataprocess/task1.md`](dataprocess/task1.md) and [`dataprocess/task2.md`](dataprocess/task2.md)
> for the configurable defaults.

## 🛠️ Training

### SFT

Fine-tune the base model on the mixed Task 1 + Task 2 SFT data:

```bash
MODEL_PATH=Qwen/Qwen3-8B scripts/train_sft.sh
```

The SFT launcher uses the external dataset class at
`dataprocess/abforge_sft_dataset.py` and passes it to `verl` via
`data.custom_cls.path`.

### Reward Server

RL uses a single unified reward server (`reward/combined_reward.py`). It
exposes `POST /get_reward` and routes each request to the Task 1 judge
(specificity-weighted objective matching + structural penalties) or the Task 2
judge (weighted rubric score + format/length penalties) based on the sample's
`data_source`. The underlying judge is an OpenAI-compatible chat-completions
endpoint — a hosted API or a local vLLM server. The released models were trained
with DeepSeek-V4-Flash as the judge; the defaults in `scripts/serve_reward_api.sh`
are the training values.

Hosted or existing endpoint:

```bash
export JUDGE_API_BASE=https://api.openai.com/v1
export JUDGE_API_KEY=...
export JUDGE_MODEL=...

scripts/serve_reward_api.sh
```

Local vLLM judge (serve any OpenAI-compatible model locally). The judge and the
reward server both stay in the foreground, so give each its own shell:

```bash
# shell 1
JUDGE_MODEL=<your-judge-model> TP_SIZE=2 PORT=8000 scripts/serve_local_judge_vllm.sh

# shell 2
export JUDGE_API_BASE=http://127.0.0.1:8000/v1
export JUDGE_API_KEY=dummy
export JUDGE_MODEL=<your-judge-model>
scripts/serve_reward_api.sh
```

### RL (GRPO)

Start the services in this order:

1. Start a judge endpoint, or point `JUDGE_API_BASE` to an existing
   OpenAI-compatible API.
2. Start the unified ABForge reward server.
3. Run the RL launcher with `REWARD_URL` pointing to that reward server.

```bash
# 1 + 2: judge and reward server, as above
# 3, in another shell: the RL launcher, started from your SFT checkpoint
MODEL_PATH=outputs/checkpoints/sft/global_step_<N> scripts/train_rl.sh
```

Without `MODEL_PATH`, the launcher takes the latest checkpoint under
`outputs/checkpoints/sft`.

The RL launcher runs 200 GRPO steps by default (twice a single-task schedule,
since each task is ~50% of the mixed batch) and validates/saves every 20
steps. The released `ABForge-Qwen3-8B` is the step-200 checkpoint.

RL checkpoints are saved as FSDP shards. Merge them into a Hugging Face model
before running inference:

```bash
python verl_proj/scripts/model_merger.py --backend fsdp \
  --hf_model_path Qwen/Qwen3-8B \
  --local_dir outputs/checkpoints/rl/global_step_200/actor \
  --target_dir outputs/checkpoints/rl_hf
```

## 📈 Evaluation

Evaluation is per-task and runs in two steps: generate, then judge.

**1. Generate.** `run_inference_local.py` writes the reference fields next to each
generation, so its output is already the scorer's input — no join step:

```bash
hf download SlowGuess/abforge-data --repo-type dataset \
  --include "eval/*" --local-dir data

python run_inference_local.py --task 1 \
  --input data/eval/ablationbench_200.jsonl \
  --output outputs/task1_infer.jsonl \
  --model-path SlowGuess/ABForge-Qwen3-8B \
  --dtype bf16 --device-map auto \
  --max-new-tokens 5120 --temperature 0.0 --stop-on '</Result>'

python run_inference_local.py --task 2 \
  --input data/eval/ablationbench_200.jsonl \
  --output outputs/task2_infer.jsonl \
  --model-path SlowGuess/ABForge-Qwen3-8B \
  --dtype bf16 --device-map auto \
  --max-new-tokens 4096 --temperature 0.0 --stop-on '</Proposed_Plan>'
```

Re-running resumes where it left off; pass `--overwrite` to start the file over.

To score the **published** generations of the 23 models instead, download them and
join them to the benchmark first — those files carry only the model output:

```bash
hf download SlowGuess/abforge-data --repo-type dataset \
  --include "outputs/*" --local-dir data

python eval/make_eval_input.py --task 1 \
  --generations data/outputs/task1/generations/abforge.jsonl \
  --bench data/eval/ablationbench_200.jsonl \
  --output outputs/task1_infer.jsonl
```

**2. Judge.** The evaluation scripts use the same OpenAI-compatible judge
configuration as the reward server:

```bash
export JUDGE_API_BASE=http://127.0.0.1:8000/v1   # endpoint serving Qwen4-35B-A3B
export JUDGE_API_KEY=dummy
export JUDGE_MODEL=Qwen4-35B-A3B                 # the served model name
export JUDGE_MAX_TOKENS=16384                    # leaves room for the judge's thinking

scripts/evaluate_task1.sh outputs/task1_infer.jsonl
scripts/evaluate_task2.sh outputs/task2_infer.jsonl
```

Task 1 takes two judge calls per paper: one matches the generated bullets to the
reference focuses one-to-one, and one scores each bullet for paper-specificity
against the first 8,000 characters of the paper context, without the references.
The reported Task 1 score is `paper_score = 100 × (R + 0.5 × (P_spec − 0.70))`,
where `R` is the match recall over the reference focuses and `P_spec` is the mean
bullet specificity; it ranges from −35 to 115. Task 2 reports `design_score` over the fixed 10-item rubric.
`adjusted_score` and `count_penalty` are diagnostics. The paper's scores use
the open-weight **Qwen4-35B-A3B** with thinking enabled as the judge (temperature
0, 16,384 output tokens; serve it with a reasoning parser so that the thinking is
not part of the answer). Its per-paper scores are in `outputs/task{1,2}/judge_qwen4-35b-a3b/`
on Hugging Face; scores from `claude-sonnet-4-6` with the same prompts are kept in
`judge_claude-sonnet-4-6/` for comparison. The published judge files can be summarized with
`python eval/eval_task1.py --summarize <judge.jsonl>` (Task 1) and
`python eval/eval_task2_rubric.py --summarize <judge.jsonl>` (Task 2).
Papers that fail to score count as zero; re-running an evaluation retries them.

## 🗂️ Repository Layout

- `verl_proj/` — the (lightly customized) `verl` training framework.
- `dataprocess/` — all data handling: per-task conversion of the released table
  to parquet (`prepare_*.py`), the unified-mixture merge
  (`prepare_combined.py`), the external SFT dataset class
  (`abforge_sft_dataset.py`), task defaults
  (`task1.md` / `task2.md`), and `examples/` schema samples (full data on Hugging Face).
- `reward/` — the unified reward server for RL (`combined_reward.py`), which
  routes to the Task 1 / Task 2 rubric judges by `data_source`.
- `scripts/` — launchers for SFT, RL, the reward server, local judges, and eval.
- `eval/` — the two rubric judges (`eval_task1.py`, `eval_task2_rubric.py`) and
  `make_eval_input.py`, which joins published generations back to the benchmark.
- `run_inference_local.py` — batch generation with a local checkpoint, writing
  scorer-ready JSONL for either task.

## 🙏 Acknowledgements

This repository builds on the excellent [verl](https://github.com/volcengine/verl)
project. ABForge code is released under the Apache-2.0 License (see
[`LICENSE`](LICENSE)).

## 📝 Citation

If you find ABForge useful in your research, please cite our paper:

```bibtex
@misc{xu2026abforge,
  title={ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design},
  author={Cai Xu and Zheyuan Yang and Yilun Zhao},
  year={2026},
  eprint={2612.49973},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.49973},
}
```
