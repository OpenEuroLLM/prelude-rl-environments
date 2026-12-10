# OpenEuroLLM Prelude RL Environments

Unified RL environments, hardened RLVR verifiers, and portable pass@K validation pipeline for OpenEuroLLM Prelude — packaged natively for [`verifiers.v1`](https://github.com/PrimeIntellect-ai/verifiers) and [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl).

Companion dataset on Hugging Face Hub: [`openeurollm/prelude-rl-environments`](https://huggingface.co/datasets/openeurollm/prelude-rl-environments).

## What's Included

- **Unified `verifiers.v1` Taskset (`PreludeRLTaskset`)**:
  - Supports both **verifiable RLVR** tasks (`math`, `ifeval`, `code`, `code_stdio`) and **non-verifiable RM-scored** tasks (`verifier = "none"`) across **Prelude RLAIF** (38 EU languages, single-turn & multi-turn), **Dolci RL** (`Dolci-Instruct-RL` + `Dolci-Think-RL-32B`), and **WildGuardMix**.
  - Filterable by `verifiers`, `sources`, `languages`, `only_keep`, `exclude_contaminated`, `exclude_benchmarks`, and `Filter(column, min, max)` (matching `PrimeIntellect-ai/prime-envs`).
- **Non-destructive OpenEuroLLM post-training decontamination (`prelude-decontaminate`)**:
  - Scans every row (`train` and `eval`) against 40 OpenEuroLLM post-training benchmarks (official `OpenEuroLLM/post-training-decontamination` suite + `oellm-eval` / `JudgeArena` / `EU-Guard` / `XSTest` / `EUROPA Alignment` / `oellm-hallucination`), never deleting rows — adds `is_contaminated`, `contamination_score`, `contaminated_benchmarks`, and `contamination_match_type` columns.
- **Hardened, self-contained RLVR verifiers (`prelude_rl_envs.verifiers_core`)**:
  - **Math**: strict SymPy + LaTeX + plain SymPy ASCII (`cos(3*pi*...)`, `x**2`, `log(2*x+3)`), antiderivative `\ln|u| == log(u)`, Euler `e^{2x} == exp(2*x)`, single-variable case normalization, exponentiated unit stripping, and counting/total conclusion extraction.
  - **IFEvalG (54 constraints, vendored)**: hardened whole-word counts/exclusions, bullet/highlight disambiguation, outer fenced-code stripping for `change_case:english_capital`, and static impossibility + mutual-contradiction filtering.
  - **Code & `code_stdio` (vendored & patched)**: AST-aware Python block extraction, iterable `MockStdinWithBuffer` + stateful `BytesIO` `MockBuffer`, and both isolated in-runtime grading (`verify_code.py` for `vf.Runtime` / `prime-rl`) and a high-throughput fork-patched FastAPI `prelude-code-api` server.
- **Cluster-portable pass@K validator (`prelude-validate` + `prelude-aggregate`)**:
  - Runs continuous-batching adaptive `pass@8` with `google/gemma-4-31B-it` (BF16 or FP8) on any NVIDIA CUDA or AMD ROCm cluster, automatically preserves safety refusals on harmful prompts (`keep = True`), and syncs validated columns back to Hugging Face.

## Installation

```bash
uv pip install -e .
# For running vLLM pass@K validation on GPU nodes:
uv pip install -e ".[validate]"
# For running unit tests:
uv pip install -e ".[dev]" && pytest
```

## Using with `prime-rl` / `verifiers.v1`

Add this package to your `prime-rl` environment and configure a source in TOML:

```toml
[[orchestrator.train.source]]
name = "prelude-rl"
env.taskset.id = "prelude_rl_envs"
env.taskset.dataset = "openeurollm/prelude-rl-environments"
env.taskset.split = "train"
env.taskset.verifiers = ["math", "ifeval", "code", "code_stdio"]
env.taskset.only_keep = true
env.taskset.exclude_contaminated = true
# Optional selective benchmark exclusion (when exclude_contaminated = false):
# env.taskset.exclude_benchmarks = ["math500", "aime24", "aime25", "livecodebench_v6"]
# Optional offline difficulty/contamination numeric filter:
# env.taskset.filter = { column = "contamination_score", min = 0.0, max = 0.0 }
# env.taskset.filter = { column = "pass_at_8_gemma4_31b", min = 1.0, max = 1.0 }
```

To score non-verifiable (`verifier = "none"`) prompts with an external HTTP reward model server:

```toml
[[orchestrator.train.source]]
name = "prelude-rm"
env.taskset.id = "prelude_rl_envs"
env.taskset.dataset = "openeurollm/prelude-rl-environments"
env.taskset.verifiers = ["none"]
env.taskset.task.rm_url = "http://127.0.0.1:8000/score"
```

## Running Gemma 4 31B Validation on Any Cluster

Each worker claims units from the 1,024 stratified verifiable units in `openeurollm/prelude-rl-environments` and writes zstd Parquet shards into `--out-dir/results/`:

```bash
# Single H100 / Blackwell G4 GPU (FP8):
prelude-validate \
  --dataset openeurollm/prelude-rl-environments \
  --model-path google/gemma-4-31B-it \
  --tp 1 --quantization fp8 --kv-cache-dtype fp8 \
  --out-dir ./val_out --window 64

# 2x GPU BF16 replica (e.g. MI250X / H100 TP=2):
prelude-validate \
  --dataset openeurollm/prelude-rl-environments \
  --model-path google/gemma-4-31B-it \
  --tp 2 --out-dir ./val_out --window 48
```

Multiple workers / Slurm array tasks can share the same `--out-dir` (or pass disjoint `--unit-ids 0-255`, `256-511`, ... across clusters). When finished, aggregate and push validated columns back to Hugging Face:

```bash
prelude-aggregate \
  --dataset openeurollm/prelude-rl-environments \
  --results-dir ./val_out/results \
  --out-dir ./val_summary \
  --push-to-hub openeurollm/prelude-rl-environments
```

## Running Post-Training Decontamination

Decontamination never deletes rows — it appends `is_contaminated`, `contamination_score`, `contaminated_benchmarks`, and `contamination_match_type` to every Parquet shard and writes `decontamination_report.json`:

```bash
prelude-decontaminate \
  --dataset-dir ./prelude_rl_environments_hf \
  --benchmark-cache ./oellm_posttrain_benchmarks.parquet \
  --workers 16 \
  --push-to-hub openeurollm/prelude-rl-environments
```
