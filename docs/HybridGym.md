# HybridGym-Issue

## Setup

Use an isolated worker with Git, curl, tar and tmux. Run these commands from the repository root. The HybridGym client uses its own OpenHands environment.

```bash
export MIRCA_HYBRID_ROOT=/path/to/private/hybridgym
uv venv --python 3.12.10 "$MIRCA_HYBRID_ROOT/env"
source "$MIRCA_HYBRID_ROOT/env/bin/activate"
uv pip install . openhands-sdk==1.12.0 openhands-tools==1.12.0 faiss-cpu tqdm
export MIRCA_LLM_BASE_URL=http://127.0.0.1:19750/v1
export MIRCA_HOOK_MODEL_PATH=/path/to/actor/weights
export MIRCA_ATTN_HOOK_URL=http://127.0.0.1:19761
export MIRCA_HS_HOOK_URL=http://127.0.0.1:19762
```

Put the original offline files `hybridgym_issue_localize_1500.jsonl`, `instruction_template.txt` and `eval_localize.py` in `$MIRCA_HYBRID_ROOT/hybridgym_1500_protocol/`. Supply bare repositories in `repos/<owner>__<repo>.git` under that root or allow downloads of the pinned source commits. The prepare command reconstructs the repository-balanced 750/750 split and checks existing lists before use.

Serve each model under its ID in [MODELS](../scripts/hybridgym_runtime.py) with bfloat16, 65,536 context and prefix caching off. Configure [both probes](SWE.md#environment) for the same weights when training or running MRR. Set `MIRCA_LLM_API_KEY` privately if needed. For a multi-model run use `MIRCA_HYBRID_URL_QWEN35_4B` and append the same model suffix to each hook variable above. Repeat for `QWEN35_9B`, `QWEN36_35B_A3B` and `GPTOSS20B`.

## Commands

```bash
python scripts/run_hybridgym.py --stage prepare
python scripts/run_hybridgym.py --model all --method all --stage plan
python scripts/run_hybridgym.py --model all --method all --stage run --workers 2
python scripts/run_hybridgym.py --model all --method all --stage eval
```

Select one model and one or more methods to run a subset. Prerequisites run automatically. Repeating the command resumes from validated completions in `runs/<model>/`.

```bash
python scripts/run_hybridgym.py --model qwen35_4b --method Base AgenTracer LLM-as-Judge
python scripts/run_hybridgym.py --model qwen35_4b --method Train
python scripts/run_hybridgym.py --model qwen35_4b --method AgenTracer+MRR LLM-as-Judge+MRR
python scripts/run_hybridgym.py --model qwen35_4b --method AdaMAST AdaMAST+MRR
python scripts/run_hybridgym.py --model qwen35_4b --method VEP-Shared VEP-Self
```

## Single-case check

Use a separate private root with the prepared split, both VEP prefixes and the model's frozen `skills_frozen/` and `taxonomy_frozen.json` under `runs/<model>/`. Run the nine methods on a held-out ID, then verify the saved round evidence and repeat CPU grading without model calls.

```bash
python scripts/check_hybridgym_case.py --model gptoss20b --test-id "$TEST_ID" --workers 4
python scripts/check_hybridgym_case.py --model gptoss20b --test-id "$TEST_ID" --eval-only
```

The check preserves the initial-success rule. A row marked `carried` did not exercise redo. Use `single_case_report.json` to distinguish those rows from measured MRR rounds. The single-case and full-run commands reject each other's ledgers.

## Protocol

| Method | Execution |
| --- | --- |
| Base | One fresh Act run per test task. |
| AgenTracer | Use the actor with the historical attribution prompt on failed Base trajectories. The separate AgenTracer-8B service belongs to the SWE-bench protocol. |
| LLM-as-Judge | Diagnose failed Base trajectories with the actor and the Judge prompt. |
| AdaMAST | Derive the taxonomy from training failures. Apply the frozen rules to a dedicated initial Act run. |
| AgenTracer+MRR, LLM-as-Judge+MRR, AdaMAST+MRR | Read the matching monitor's frozen step, reason and feedback. Add measured MI and training skills for redo only. |
| VEP-Shared, VEP-Self | Start every test task independently with the full frozen prefix injected once. |

Act uses 30 steps, temperature 0, top-p 1, up to 8,192 output tokens and no per-request seed. Recovery methods retain the initial successes. A failure receives up to three fresh rounds with feedback and a summary of the last eight steps. Stop at the first official pass or use the last round. The official evaluator checks file localization and comment-only edits. All 750 test tasks count.

Training uses the training split only. The two smaller Qwen models use the training critic and a reference-assisted training locator. Reference patches stay out of Act and test diagnoses. MRR checks the frozen skill bank before and after each method. The HybridGym runner uses at most three eligible skills and the 0.28 cutoff recorded for AdaMAST+MRR. The historical AgenTracer and Judge notes specify top three, so the runner shares that cutoff across HybridGym monitors. [SWE-bench](REPRODUCTION.md#skill-selection) has a separate cutoff.

## VEP inputs

Supply frozen `prefix.txt` and `manifest.json` under `prefixes/shared_verified/` for VEP-Shared or `prefixes/<model>/` for VEP-Self. The [prefix reader](../scripts/hybridgym_protocol.py) checks the algorithm, arm, frozen flag, prefix SHA-256, source task IDs and split separation.

- Shared uses `arm=l3_shared`, `source=swe_verified_train` and 31 Verified training sources.
- Self uses `arm=l3_self`, `source=hybridgym_train_recovered`, the served model ID and the training list SHA-256. To build it from validated training recoveries instead, set `MIRCA_VEP_CARD_INSTRUCTIONS` to the [frozen instruction registry](SWE.md#verified-experience-priming) before running.
