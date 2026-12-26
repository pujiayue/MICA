# MICA

Code for failure attribution, mechanism-informed redo and experience-guided software agents. [中文算法与实验说明](docs/METHODS.zh-CN.md)

This is a **code-only** distribution. It contains no benchmark instances, labels, model weights, trained skills, evidence libraries, scores or run histories. Bring your own licensed inputs. The package implements method execution and validation. It does not certify a numerical reproduction.

Run `python scripts/check_public_tree.py` on a clean export before publishing. Review source and docs for embedded records as well. Keep runtime files in a separate private directory.

The paper calls the framework MIRCA. The code retains the MICA package name. Mechanistic Root-cause Rewind (MRR) is the L1 recovery path. Verified Experience Priming (VEP) is L3. Direct AT denotes an older same-model prompt. This release has a separate AgenTracer-8B client.

**Skill retrieval.** Main L1 and all three Appendix D arms keep at most three entity-compatible skills with cosine similarity **at least 0.30**. A score of 0.30 qualifies. Main L1 uses one query. Appendix D takes the best cosine across three fixed query views, then intersects the qualified shortlist with the predeclared applicable skills. See [case protocol](docs/sequence-source-ablation.md). The two additional cutoff settings are 0.20 and 0.40. No qualifying skill yields `no_skill_match`. The cutoff applies only to diagnostic skills. L3 injects its entire frozen prefix once.

See [study commands and scoring](docs/REPRODUCTION.md) for the ablation, sensitivity, timing and case-study runners.

## Environment

Use Linux, Python 3.12, uv, Git, Docker with BuildKit, and an isolated disposable worker. Agents execute commands in the worker. Keep credentials and unrelated repositories outside it. Supply an OpenAI-compatible model server and local SWE images for the selected cases. Run commands from this directory.

~~~bash
uv sync --python 3.12 --locked --extra dev
uv run --no-sync python -m pytest -q
uv sync --locked --extra agents --extra retrieval --extra bench --extra dev
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/scripts"
cp configs/formal_mica.example.yaml config.local.yaml
mkdir -p runtime
python scripts/run_swe.py --help
~~~

Match the actor, Judge, critical agent and MI backbone. AgenTracer uses a separate attribution configuration. Edit all model IDs and URLs in the copied YAML. The actor uses the LiteLLM provider prefix. Default Judge output length comes from `llm.act_agent.feedback_max_tokens` (1024). Use the served ID for native API requests. Template keys are placeholders. Insert service credentials only into the ignored local configuration. For the optional BuildKit workspace set OPENHANDS_BUILDKIT_DOCKERFILE to a local Dockerfile and optionally OPENHANDS_BUILDKIT_CONTEXT to its build context. The example describes one setting and does not override checkpoint-specific generation and context limits.

The public Base and VEP commands below share OpenHands SDK 1.27.0. Only the auxiliary upstream benchmark integration needs a separate environment. For that integration only, run the following commands.

~~~bash
uv venv --python 3.12 runtime/bench
uv pip install --python runtime/bench/bin/python -r integrations/openhands-benchmarks/requirements.txt
export MICA_BENCH_PYTHON="$PWD/runtime/bench/bin/python"
export MICA_LLM_MODEL=openai/Qwen3.6-35B-A3B
export MICA_LLM_BASE_URL=http://127.0.0.1:8010/v1
python scripts/render_llm_config.py --output runtime/actor.json
~~~

The 17 MI method cards are in `docs/mi_doc_library/`. For L1 supply the frozen training skill bank, memory and calibration for the actor. The optional full paper index under `knowledge_base/` is separate from these cards. The local API server for attention and hidden-state measurements lives in scripts/hookllm_server.py. Use a separate CUDA environment compatible with the checkpoint and the included Hook plugin. Install the plugin from third_party/vLLM-Hook/vllm_hook_plugins and its dependencies from third_party/vLLM-Hook/requirement.txt. Keep the actor and probe weights aligned. Supply the corresponding attention configuration when the protocol specifies one.

~~~bash
export MICA_HOOK_MODEL_PATH=/path/to/model
# Separate terminals in the probe environment
python scripts/hookllm_server.py --mode attention --attention-config auto --model-path "$MICA_HOOK_MODEL_PATH" --port 8011
python scripts/hookllm_server.py --mode hidden_states --model-path "$MICA_HOOK_MODEL_PATH" --port 8012
~~~

## AgenTracer inference

This client implements the [paper](https://arxiv.org/abs/2509.03312) attribution interface (Sections 4.2 and 5, all-at-once without ground truth). The [authors' repository](https://github.com/bingreeky/AgenTracer) describes the availability of the checkpoint. This distribution supplies an independent prompt and client. It includes neither author weights nor their private inference template. It does not train the tracer. A Qwen3-8B base model alone is not the trained checkpoint.

* Once granted access, verify the authors' checkpoint and tokenizer against the provider's manifest. Serve the verified model under the exact ID `AgenTracer-8B` at the configured OpenAI-compatible `/v1` endpoint. In `llm.agentracer` use `mode: checkpoint`, record the lower-case SHA-256 of that verified manifest under `weights_sha256`, and set `AGENTRACER_API_KEY` in the environment if needed. Model discovery and response IDs are checked. The client cannot authenticate a remote operator's weights from a served ID alone. The operator is responsible for checking the actual files.
* For an integration test only, replace the entire `llm.agentracer` mapping with the following. Adjust the port and ID. The optional vLLM grammar constrains formatting and leaves the step to the model. This mode is explicitly tagged `proxy`. An unavailable checkpoint never silently falls back to the actor.

~~~yaml
  agentracer:
    mode: proxy
    model: Qwen3.5-4B
    base_url: http://127.0.0.1:8010/v1
    max_tokens: 4096
    chat_template_kwargs: {enable_thinking: false}
    proxy_format_constraint: true
~~~

[The attribution client](mica/error_locator/agentracer.py) sends one task and every recorded action and observation in order. The single actor is `act_agent`. The response must contain an explanation inside `<think>...</think>` and one `<answer>act_agent|stepID</answer>`. An unknown step, malformed response or length stop fails attribution. Budget for the entire recorded trace plus output, as there is no client-side step truncation. Do not pass reference solutions, private test output, MI or skill context to the tracer. Use `scripts/run_agenttracer.py --trajectory TRACE --config config.local.yaml --output runtime/frozen.jsonl` to cache a diagnosis, or `--prompt-only` to inspect the input. Add `--frozen runtime/frozen.jsonl` with a fresh output path to validate a stored attribution without spending another model call. The source must contain the exact Act model ID (optional LiteLLM prefix), stable step IDs, the task text and a verified failed outcome (`success: false`). Do not confuse a normally finished agent session with passing the benchmark. A single-case cache may be passed to both arms via `--localizations`.

For Base outputs the SDK's session flag may indicate completion even if the external grader rejects the patch. Bind a valid official failure using the per-task report next to the exact `patch.diff`. Keep the raw trace. Set ACTOR_TRACE to the raw JSONL, TASK_REPORT to the harness report.json and TASK_ID to the exact instance ID. Use a new `runtime/failed_traces/` directory of bound records for the paired commands. The grader receipt has no model-visible test text.

~~~bash
mkdir -p runtime/failed_traces
python scripts/bind_swe_failure.py --trajectory "$ACTOR_TRACE" --report "$TASK_REPORT" \
  --output "runtime/failed_traces/$TASK_ID.jsonl"
~~~

The original AgenTracer paper's iterative feedback protocol is available as `feedback_rounds(initial_trace, provider, run_episode)`. It uses the newest failed trajectory and passes the explanation into the next episode for up to three rounds. The callback returns a fresh trace path and a binary verdict. The paired SWE study below freezes one diagnosis from the original failure across both arms and all rounds. Reconstructing a clean SWE workspace and appending MI and skills in L1 are MIRCA adaptations. Historical same-backbone JSON diagnoses are incompatible with this new protocol. Use distinct output directories for every configuration and model.

For the repeated feedback protocol on a SWE task use the separate runner. It reads the latest failed episode in full, gives the latest explanation to a fresh plain actor, and evaluates externally. It never overwrites the paired results. Add `--smoke-one-round` to exercise one cycle only. The SWE example requires the evaluation variables below.

~~~bash
export MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1
export MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1
python scripts/run_agentracer_feedback.py --config config.local.yaml --dataset verified \
  --trajectory "runtime/failed_traces/$TASK_ID.jsonl" --tasks runtime/tasks.json --output-dir runtime/iterative
~~~

~~~python
# Optional, for the paper's repeated feedback protocol with your own executor
import yaml
from mica.error_locator.agentracer import AgenTracerProvider, feedback_rounds

def evaluate_with_tracer(failed_trace, run_episode):
    with open("config.local.yaml") as stream:
        config = yaml.safe_load(stream)
    tracer = AgenTracerProvider(config["llm"]["agentracer"])
    return feedback_rounds(failed_trace, tracer, run_episode)
~~~

Supply `run_episode(task_id, feedback)` to start a fresh episode of the same task and actor, write a new trace and return `(trace_path, external_passed_bool)`. The evaluator must run outside the agent. The function never receives a reference patch or a test log.

## SWE-bench

Use lite or verified. Set DOCKER_HOST to the isolated daemon. Base, L3 and SWE replay use a fresh official instance container per trajectory. Commands and edits run inside the container at the task's base commit, without network access or host mounts. Use a dedicated disposable worker. For the BuildKit path set MICA_BUILDKIT_ONLY=1, MICA_BUILDKIT_VALIDATION=1, MICA_REQUIRE_OFFICIAL_INSTANCE_IMAGE=1 and MICA_OFFICIAL_TESTSPEC_VALIDATION=1. Supply one task ID per line for Base and L3. For feedback arms supply a JSON list of failed IDs and the matching MICA trajectories. tasks.json is a list of benchmark task objects with instance_id, repo, base_commit and problem_statement. Supply version, test_patch, FAIL_TO_PASS and PASS_TO_PASS separately to the evaluation code through the local task metadata, never through the model prompt. Maintain one split, model and configuration per output directory. Official test patches belong in the grader only. Add --dry-run to preview dispatch without launching a worker.

~~~bash
python scripts/run_swe.py Base --dataset lite --config config.local.yaml --tasks runtime/tasks.json \
  --select runtime/test.txt --output-dir runtime/base

python scripts/run_swe.py AgentTracer --dataset lite --config config.local.yaml \
  --select runtime/failed.json --tasks runtime/tasks.json --trajectories runtime/failed_traces \
  --output-dir runtime/at

python scripts/run_swe.py L1-AgentTracer --dataset lite --config config.local.yaml \
  --select runtime/failed.json --tasks runtime/tasks.json --trajectories runtime/failed_traces \
  --localizations runtime/at/results.jsonl --skills-dir runtime/train/skills \
  --memory-dir runtime/train/memory --mi-calibration runtime/train/calibration.json \
  --train-ids runtime/train.txt --all-test-ids runtime/test.txt \
  --output-dir runtime/l1-at
~~~

- Replace AgentTracer with LLMJudge for the judge arm. Use L1-LLMJudge with the Judge ledger. The SWE monitor controls and L1 keep the original diagnosis and step across all retry rounds. For a fresh standalone run, omit --localizations. Supply its ledger to the matching L1 arm. Check the results ledger for infrastructure errors, recorded probes, skill matches, actual redo trajectories and external validation. A successful process exit alone is insufficient.
- AdaMAST on Lite uses the online taxonomy monitor. Supply --taxonomy and --all-test-ids with the complete exclusion list. On Verified use --taxonomy and matching failed trajectories. L1-AdaMAST uses a frozen rule-based ledger. Prepare it with scripts/prepare_adamast_l1.py. Do not substitute online reminder logs for step diagnoses.
- For all L1 arms, bind the original failure trajectory and round-one feedback to the same task and model. Supply the frozen MI calibration from training or development. The base evaluator output alone is insufficient as a trajectory. The recorder schema is in mica/act_agent/trajectory_recorder.py. Raw OpenHands events must be converted to that schema before recovery.

### Training inputs

Induce the taxonomy from failed training traces with experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py. Supply the full forbidden test list. Its --expected-traces option is the size of the training failure cohort. Use the following isolated training path only when training references are permitted. Never give this command test tasks. Before freezing, require two distinct successful training tasks with matching trajectory hashes for each diagnostic skill. Missing support cannot be inferred from timestamps. Use scripts/validate_frozen_skills_artifact.py for the strict audit and scripts/convert_entropy_calibration_for_new_l1.py for the calibration schema. Keep test inputs and training outputs in separate directories.

~~~bash
python scripts/run_ca_rewind_loop.py --training-mode --locator multi_candidate_mi \
  --config config.local.yaml --task-file runtime/train_failed.json \
  --traj-dir runtime/train_traces --task-metadata runtime/train_tasks.json \
  --training-ids runtime/train.txt --forbidden-test-ids runtime/test.txt \
  --act-max-iterations 500 --max-rounds 3 --rewind-temperature 1.0 \
  --skills-dir runtime/train/skills --memory-dir runtime/train/memory \
  --output-dir runtime/train/output --rewind-output-dir runtime/train/rewind
~~~

Start with ordinary training. After an executed, externally unsuccessful training repair, only the train locator may receive the corresponding reference. To run that optional pass, keep the same training command and IDs, use fresh output and rewind directories, and add the following options to the command.

~~~bash
--resume-results runtime/train/output/results.jsonl \
--ground-truth-assisted-training-retry --ground-truth-field patch --ground-truth-source train_only
~~~

The runner rejects unassigned training IDs and train/test overlaps. It records the prior result hash and reference provenance. Only externally verified recoveries can support a new diagnostic skill. Two distinct training tasks are required. Keep previous skill versions and audit the frozen artifacts before testing. Optional hidden-state normalization in the probes configuration requires layer statistics in train_layer_norms and a list of training IDs in train_reference_ids. Without a reference, only the measured norms are reported.

### L3 r0016

Use L3-own with a matched model and benchmark, or L3-shared with a GPT-OSS mixed AT/Judge library from Verified training. The library directory must contain library.json, manifest.json and source_evidence.jsonl. The prompt adapter checks that the entire prefix appears exactly once. Base, own and shared each use one 500-step trajectory per issue. All use the same prompt delivery checks and validity checks. Invalid completed outputs are terminal unresolved with no official verdict. They remain in the denominator. A broken worker is flagged for inspection. Re-entering a completed directory reads the recorded outcome without generating again. The runner exports generation_status.jsonl separately from predictions.jsonl. Use an isolated Docker daemon and one writer per output directory.

~~~bash
python scripts/run_swe.py L3-own --dataset lite --config config.local.yaml \
  --select runtime/test.txt --tasks runtime/tasks.json \
  --library-dir runtime/own --output-dir runtime/l3-own
~~~

For library construction and injection, set MICA_L3_CARD_INSTRUCTIONS to the path of a trusted private JSON file frozen before evaluation. Provide one instruction string per mechanism in the order defined by STAGES in scripts/build_l3v3_library.py. Each string follows the format "WHEN <condition>; DO <action>; CHECK <verification>". Keep this file separate from generated libraries. The builder records its SHA-256 and the injector checks the actual content against the independent registry. The template text and trained records are excluded from the code release.

The separate L3-from-AgentTracer, L3-from-LLMJudge and L3-from-AdaMAST routes constrain the **training source**. They do not run a locator on the test case. These are source-specific configurations, distinct from the mixed library and from legacy composed method IDs. Use scripts/build_l3v3_library.py with --combined, --source-manifest, --train-ids, --test-ids and --output-dir. The frozen source manifest must include source_model, source_benchmark, source_methods, source_task_ids, frozen and source_results_sha256. Provide each selected source exactly once, with the original successful redo trajectory accessible. Every source row needs an L1 method_id listed by the manifest. Assisted training sources also need the prior failed run hash and the training reference provenance. Remove any source overlapping the target test split before building the library. The fixed r0016 design has been informed by earlier error analysis. Use an independent split to assess fresh generalization. AdaMAST requires case-specific training MI evidence. Generic taxonomy reminders alone do not establish a failure mechanism.

### Independent scoring

Export the appropriate prediction JSONL with scripts/export_generated_predictions_for_eval.py or scripts/export_latest_rewind_predictions.py. The L3 runner writes predictions.jsonl directly. For recovery the exporter uses the latest nonempty patch in round order without choosing by test outcome. Keep complete logs and a separate list of missing predictions. Use a unique run ID. The SWE-bench example uses the project environment with the bench extra installed. Count recovery on the frozen failure subset separately from the full-set result.

~~~bash
python -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Lite \
  --predictions_path runtime/l3-own/predictions.jsonl --max_workers 4 --run_id l3-own-lite
~~~

## HybridGym IssueLocalization

The separate scripts/run_hybridgym.py command supports the AdaMAST and L1-AdaMAST workflow. Provide the protocol files under runtime/hybridgym/hybridgym_1500_protocol/ including SOURCE_MANIFEST.json, hybridgym_issue_localize_1500.jsonl, train.txt, test.txt, instruction_template.txt and the original eval_localize.py. The runtime verifies the 750/750 split and evaluator hashes. Supply dataset_sha256, train_sha256 and test_sha256 in a trusted private SOURCE_MANIFEST.json. Optional repository_count and base_commit_count fields validate the inventory. Use a trusted evaluator only. The model IDs are qwen35_4b, qwen35_9b, gptoss20b and qwen36_35b_a3b. The local model endpoint uses port 19750 or 19751 for the 35B model. Probe ports are 19761 and 19762. Export MICA_HOOK_MODEL_PATH and use the matching checkpoint. Run python scripts/run_hybridgym.py --model qwen35_9b. Do not use optimized Python mode. SWE patch scoring and HybridGym localization scoring are distinct protocols.

## Attribution and access

OpenHands benchmarking code is adapted from [OpenHands Benchmarks](https://github.com/OpenHands/benchmarks/tree/4e5469e0caaf54d1ad827d18b524bdfb79d58430). The included probe plugin derives from [IBM vLLM-Hook](https://github.com/IBM/vLLM-Hook/tree/b231025763f13e33588a0dddff0d04bd5910ab32). See the respective notices in integrations and third_party. The archived direct prompt adapter is excluded from the current AgenTracer routes. See [LICENSE](LICENSE) for the original project's retained rights notice.
