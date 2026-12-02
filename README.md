# MICA

This repository provides the implementation of **MICA, a mechanism-informed critical agent for software engineering agents**.

## Abstract

Coding agents can fail because they lose track of a requirement, choose a wrong action, or repeat an ineffective repair. MICA combines evidence from model internals with reusable diagnostic skills to guide repair. It supports three intervention points. L1 uses a frozen monitor localization to redo an action after a failed attempt. L2 adjusts its monitoring frequency and can revise the current action during a run. L3 injects validated experience before execution. SWE-bench's official harness scores the resulting patches.

## Overview

| Method | Operation |
| --- | --- |
| **L1** | Reuse the error step and reason selected by AgentTracer, LLM-as-Judge, or AdaMAST. Apply MI evidence and frozen skills during redo. |
| **L2** | Increase monitoring frequency when uncertainty rises. At the intervention threshold, inject MI and skill guidance and regenerate the current action. |
| **L3** | Select from a frozen experience library before the first action. The agent then runs with that context. |

See the [method description](docs/PAPER_CHAPTER_3_METHODS.md), [current L2 protocol](docs/L2_adaptive_current_step_20260921.md), and [method IDs](mica/evaluation/method_contracts.py).

## Figures

> **Figure 1. MICA architecture**
>
> Placeholder for the Act Agent, monitor, MI probes, and Critical Agent diagram.

> **Figure 2. Intervention points**
>
> Placeholder for the L1 post-failure, L2 online, and L3 pre-execution workflows.

## Data

The checked-in [split manifest](data/splits/skills_train_mini50_protocol_20260824/manifest.json) defines SWE-bench Lite train150/test150 and Verified train350/test50. The benchmark inputs come from the upstream public datasets. Case outputs, evaluation logs, final tables, and trained artifacts are maintained in the project archive. [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) · [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) · [Data contract](data/README.md)

## Requirements

Use Linux, CPython 3.12, Git, uv, Bash, and Docker with BuildKit. The release preflight checks available Docker storage and requires at least 120 GiB. Run the model and optional MI services on a CUDA host with enough GPU memory for the selected checkpoint and context length. The Act Agent uses an OpenAI-compatible endpoint. L1 and L2 also need attention and hidden-state endpoints from vLLM-Hook.

```bash
git clone https://github.com/pujiayue/MICA.git
cd MICA
uv sync --frozen --extra dev --link-mode copy
cp .env.example .env
python3.12 scripts/repro/preflight.py --profile code
```

Edit `.env` with the served model, model URL, probe URLs, and the GPU IDs you intend to use. Set `MICA_CONTAINER_MODEL_FORWARDERS` to an endpoint reachable from the benchmark container if the model listens on host loopback. For L2 and L3, set `MICA_DOCKER_HOST` and `MICA_AUDITED_DOCKER_HOSTS` to the Docker socket you control.

### Model service and MI probes

Use a separate GPU environment for vLLM and the vendored Hook plugin. Install a vLLM build that supports your checkpoint and matches your CUDA driver before downloading or staging model weights.

```bash
uv venv --python 3.12 runtime/vllm-env
uv pip install --python runtime/vllm-env/bin/python \
  -r third_party/vLLM-Hook/requirement.txt
uv pip install --python runtime/vllm-env/bin/python \
  -e third_party/vLLM-Hook/vllm_hook_plugins
```

For example, start an Act service using local Qwen3.6 weights. The served name and key here match the defaults in `.env.example`. Adjust the tool-call parser for other model families.

```bash
CUDA_VISIBLE_DEVICES=0 runtime/vllm-env/bin/vllm serve \
  runtime/models/Qwen3.6-35B-A3B \
  --served-model-name Qwen3.6-35B-A3B \
  --host 127.0.0.1 --port 8010 --api-key token-mica \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

Start each probe in a separate terminal if you run L1 or L2. Keep the checkpoint consistent with the run's model and MI settings.

```bash
CUDA_VISIBLE_DEVICES=1 runtime/vllm-env/bin/python scripts/hookllm_server.py \
  --mode attention --port 8011 --model-path runtime/models/Qwen3.6-35B-A3B
```

```bash
CUDA_VISIBLE_DEVICES=2 runtime/vllm-env/bin/python scripts/hookllm_server.py \
  --mode hidden_states --port 8012 --model-path runtime/models/Qwen3.6-35B-A3B
```

```bash
curl --fail http://127.0.0.1:8011/health
curl --fail http://127.0.0.1:8012/health
```

## Getting Started

### 1. Prepare benchmark inputs and images

The bootstrap downloads upstream task metadata and prepares the frozen cohort's Docker images. Use `swe_verified` in place of `swe_lite` for the Verified test50 baseline.

```bash
bash scripts/repro/bootstrap_online.sh swe_lite
uv sync --frozen --extra dev --extra agents --extra retrieval --extra bench --link-mode copy
```

### 2. Run the Act baseline

```bash
set -a
source .env
set +a
export DOCKER_HOST="${MICA_DOCKER_HOST:-unix:///var/run/docker.sock}"
export MICA_PYTHON="$PWD/.venv/bin/python"

bash scripts/repro/run_offline.sh swe_lite lite-base 1
"$MICA_PYTHON" scripts/export_generated_predictions_for_eval.py \
  --generation-root runtime/outputs/lite-base/swe_lite/base/generation \
  --only-ids data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt \
  --task-ids runtime/outputs/lite-base/evaluation_ids.txt \
  --predictions runtime/outputs/lite-base/predictions.jsonl \
  --model-name "$MICA_LLM_MODEL"
```

### 3. Run MICA

Render the run configuration after loading `.env`. The examples below use Lite. Put the train-only artifacts under `$MICA_TRAIN_ROOT/swe_lite` and keep the calibration, skills, and experience library frozen during evaluation. For L1, provide the held-out Act trajectories, a JSON array of baseline-failed case IDs, and the matching immutable pure-monitor localization ledger.

```bash
"$MICA_PYTHON" scripts/repro/render_mica_config.py \
  --dataset swe_lite --output runtime/config/mica_lite.yaml
```

**L1 with AgentTracer**

```bash
"$MICA_PYTHON" scripts/run_ca_rewind_loop.py \
  --method-contract L1-AgentTracer --locator tracerv2 \
  --reuse-localizations-from runtime/localizations/agentracer.jsonl \
  --task-file runtime/localizations/eligible_failures.json \
  --task-metadata runtime/data/swe_lite/tasks.json \
  --config runtime/config/mica_lite.yaml \
  --traj-dir runtime/trajectories/lite-base \
  --skills-dir "$MICA_TRAIN_ROOT/swe_lite/skills" \
  --memory-dir "$MICA_TRAIN_ROOT/swe_lite/memory" \
  --skill-retrieval-top-k 3 --require-faiss-skills --freeze-skills \
  --max-rounds 3 --act-max-iterations 500 \
  --output-dir runtime/outputs/l1-agentracer \
  --rewind-output-dir runtime/outputs/l1-agentracer/rewind

"$MICA_PYTHON" scripts/export_latest_rewind_predictions.py \
  --results runtime/outputs/l1-agentracer/results.jsonl \
  --task-ids runtime/localizations/eligible_failures.json \
  --output runtime/outputs/l1-agentracer/predictions.jsonl \
  --manifest runtime/outputs/l1-agentracer/prediction_sources.jsonl \
  --model-name mica-l1-agentracer --require-nonempty-patches
```

For L1-LLMJudge use `--method-contract L1-LLMJudge --locator llm_judge` with the corresponding frozen LLM-as-Judge ledger. L1-AdaMAST uses `--method-contract L1-AdaMAST --locator adamast`, the corresponding frozen localization ledger, and the train-only taxonomy.

**L2 with adaptive current-step monitoring**

```bash
export MICA_BUILDKIT_ONLY=1
TRAIN_LITE="$MICA_TRAIN_ROOT/swe_lite"

"$MICA_PYTHON" scripts/run_new_l2_swe_lite.py \
  --method L2 --config runtime/config/mica_lite.yaml \
  --select data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt \
  --tasks runtime/data/swe_lite/tasks.json \
  --output-dir runtime/outputs/l2-lite \
  --calibration "$TRAIN_LITE/l2_calibration/adaptive_current_step.json" \
  --skills-dir "$TRAIN_LITE/skills" --memory-dir "$TRAIN_LITE/memory" \
  --knowledge-library "$TRAIN_LITE/l1_experience/library.json" \
  --knowledge-manifest "$TRAIN_LITE/l1_experience/frozen_manifest.json" \
  --model-name mica-l2-lite --model-id qwen36-35b-a3b
```

See the [L2 protocol](docs/L2_adaptive_current_step_20260921.md) for preparing the calibration file and matching its dataset and model identity.

**L3 with frozen experience**

```bash
"$MICA_PYTHON" scripts/run_formal_mica_online_swe_20260826.py \
  --method L3 --dataset swe_lite --config runtime/config/mica_lite.yaml \
  --select data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt \
  --tasks runtime/data/swe_lite/tasks.json \
  --output-dir runtime/outputs/l3-lite
```

The L3 runner expects a completed training artifact with `.skills_training_complete`, `frozen_manifest.json`, and the frozen `l1_experience/` library and manifest. L2 and L3 write their evaluator inputs to `predictions.jsonl` in the specified output directory.

### 4. Score patches with the official evaluator

Run the harness once per prediction file, with a distinct run ID. The example below scores the Lite baseline. For a Verified prediction file set the dataset to `princeton-nlp/SWE-bench_Verified`. An L1 failure-subset score only covers that subset. Combine it with the matching frozen baseline ledger when reporting a test-set total.

```bash
integrations/openhands-benchmarks/.venv/bin/python \
  -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --predictions_path runtime/outputs/lite-base/predictions.jsonl \
  --max_workers 4 --run_id mica-lite-base
```

## Repository Layout

```text
mica/                        agents, probes, retrieval, and evaluation
scripts/                     benchmark entry points and artifact utilities
configs/                     run configuration and protocol definitions
docs/                        method and data-boundary documentation
data/splits/                 frozen split IDs and manifests
integrations/                benchmark integration and its lockfile
third_party/                 vendored dependencies
reproducibility/tools/       utilities for verifying archived experiments
```

## Citation

Use the metadata in [CITATION.cff](CITATION.cff) to cite this software release.
