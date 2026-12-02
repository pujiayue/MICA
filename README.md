# MICA — Mechanistic Interpretability + Critical Agent

MICA is a dual-agent framework for mechanism-guided diagnosis, online
correction, and preventive experience injection. The release candidate includes
the [formal tables generated from case records](data/official_experiments/TABLES.md),
the [complete experiment case dataset and verification instructions](data/official_experiments/README.md),
the [evidence audit](reproducibility/FINAL_NINE_AUDIT.md),
the [supplied paper tables](reproducibility/paper/mica_experiment_tables_corrected.md),
[error-type gains](reproducibility/ERROR_TYPE_GAINS.md),
[runtime overhead](reproducibility/RUNTIME_OVERHEAD.md),
[official case ledgers](reproducibility/results/benchmark_case_outcomes.csv),
and [artifact provenance and reproduction instructions](reproducibility/README.md).

## Canonical methods

The paper layers are three distinct intervention-time algorithms, not an
incremental `no-MI / MI / MI+memory` stack.

| Machine ID | Paper name | Contract |
| --- | --- | --- |
| `L1-AgentTracer`, `L1-LLMJudge`, `L1-AdaMAST` | MICA L1 | Freeze the monitor's selected location and use MI plus validated frozen skills to guide redo at that location. The method entry and available evaluated cohorts are listed independently in the artifact tables. |
| `old_L1` | Historical L1 | Retrieve skills and measure MI per candidate, rank the candidate steps, and select a root step for rewind. |
| `L2` | MICA L2 | Monitor real MI signals every five actions; threshold 1 switches permanently to every-action monitoring, and threshold 2 injects MI plus frozen skills to regenerate only the current action. No error locator or earlier-step replay. See [current L2 protocol](docs/L2_adaptive_current_step_20260921.md). |
| `L3` | MICA L3 | Before each case, selectively inject a deidentified, verified bundle of frozen successful L1 experience into the system prompt. No online CA or test-time evolution is used. |

The former post-failure ablations remain reproducible under non-paper names:

| Machine ID | Display name |
| --- | --- |
| `analysis_direct_feedback_rewind` | Direct-Feedback Rewind |
| `analysis_mi_feedback_rewind` | MI-Feedback Rewind |
| `analysis_memory_feedback_rewind` | Memory-MI Rewind |

Historical storage labels `mica_l1`, `mica_l2`, and `mica_l3` are not accepted
as algorithm identities. See
[`mica/evaluation/method_contracts.py`](mica/evaluation/method_contracts.py).

The completed `L2-AgentTracer`/`L2-LLMJudge` locator-based v2 runs retain their
original identity and results for audit; neither is the current `L2` result.

## Skills training and leakage boundary

The included protocol freezes:

- SWE-bench Verified: train350 / held-out mini-test50, zero ID overlap;
- SWE-bench Lite: train150 / held-out test150, zero ID overlap.

The release tables also track the full Lite 300 and Verified 500 inventories.
The frozen training and test cohorts have their own [split manifest](data/splits/skills_train_mini50_protocol_20260824/manifest.json).

Ground truth may be used only by a supervised locator retry for a previously
valid-but-unrecovered training case. It is never supplied to the Act Agent or
to held-out evaluation. Skills, L1 experience, L2 thresholds, and MI documents
are read-only during test.

Every officially recovered training case must finish one auditable skill
transaction:

- `NOPE`: a named existing skill fully applies; record the verified source
  observation without changing the skill definition;
- `UPDATE`: a named existing skill partially applies; version and refine it;
- `ADD`: no existing skill applies; create a new analysis skill.

`NOPE` never means “no skill applies.” A successful recovery without a valid
decision, persisted skill ID, matching `source_cases.training_event`, and
trajectory hash is an invalid frozen artifact. Recovery remains an official
task success, but the artifact gate fails closed until the missing transaction
is repaired. Existing completed trajectories may be backfilled without rerunning
Act or official evaluation, provided the continuation manifest binds the exact
before/after result and skill-tree hashes and reports zero Act/evaluator reruns.

## Repository layout

```text
mica/                         core agents, probes, skills, MI, and evaluation
scripts/                      current algorithm and artifact utilities
docs/                         canonical methods and executable MI method cards
knowledge_base/               paper/method metadata consumed by the CA
data/splits/                  frozen public split IDs and hashes
reproducibility/             result ledgers, source bindings, skills, and experience
configs/                      credential-free configuration example
tests/                        targeted contract and leakage tests
```

Runtime logs, model weights, benchmark images, generated trajectories, results,
cluster addresses, and credentials are intentionally excluded.

## Installation

Python 3.12 is the reference version.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

OpenHands SDK, a SWE-bench-compatible evaluator, and vLLM-Hook must be installed
separately for real benchmark execution. Unit tests that do not require those
services can be run with:

```bash
pytest -q \
  tests/test_method_contracts.py \
  tests/test_multi_candidate_skill_commit.py \
  tests/test_incremental_skills_continuation.py \
  tests/test_full150_protocol.py \
  tests/test_skills.py \
  tests/test_three_layer_scheduler.py \
  tests/test_workspace_checkpoint.py
```

## Configuration

Copy `configs/formal_mica.example.yaml` and change only model/service settings.
Provider credentials must be supplied through environment variables or an
untracked local configuration file.

The Docker online runner additionally requires:

```bash
export DOCKER_HOST='unix:///path/to/audited/docker.sock'
export MICA_AUDITED_DOCKER_HOSTS="$DOCKER_HOST"
export MICA_TRAIN_ROOT='artifacts/training'
export MICA_CONTAINER_MODEL_FORWARDERS='8010=http://model-forwarder.example:18111/v1'
```

Container forwarders must not resolve to `localhost` or `127.0.0.1`; those
addresses refer to the benchmark container itself.

## Formal entry points

L1 uses the shared rewind runner and a frozen monitor localization ledger:

```bash
python scripts/run_ca_rewind_loop.py \
  --method-contract L1-AgentTracer \
  --locator tracerv2 \
  --reuse-localizations-from artifacts/localizations/agentracer.jsonl \
  --skill-retrieval-top-k 3 \
  --require-faiss-skills \
  --freeze-skills \
  --config configs/formal_mica.example.yaml \
  --traj-dir artifacts/trajectories \
  --skills-dir artifacts/training/swe_lite/skills \
  --memory-dir artifacts/training/swe_lite/memory \
  --output-dir artifacts/methods/L1-AgentTracer/swe_lite \
  --rewind-output-dir artifacts/trajectories/rewind/L1-AgentTracer/swe_lite
```

The L2 entry is `scripts/run_new_l2_swe_lite.py`. L3 uses the isolated online runner:

```bash
python scripts/run_formal_mica_online_swe_20260826.py \
  --method L3 \
  --dataset swe_lite \
  --config configs/formal_mica.example.yaml \
  --select data/splits/skills_train_mini50_protocol_20260824/swe_lite_test150.txt \
  --tasks /path/to/public/swebench_lite_tasks.json \
  --output-dir artifacts/methods/L3/swe_lite
```

`--limit` is smoke-test only: it records `run_scope=debug_prefix` and can only
create `.debug_generation_complete`; it cannot create the formal
`.generation_complete` marker.

Incremental skills migration and transaction repair use the retained evidence,
never test examples:

```bash
python scripts/seed_incremental_skills_continuation.py \
  --legacy-root artifacts/legacy_training \
  --destination-root artifacts/training/swe_verified \
  --dataset swe_verified \
  --train-ids data/splits/skills_train_mini50_protocol_20260824/swe_verified_train350.txt \
  --test-ids data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt

python scripts/backfill_recovered_skill_transactions.py \
  --root artifacts/training/swe_verified \
  --config configs/formal_mica.example.yaml \
  --library knowledge_base \
  --backup-dir artifacts/backups/swe_verified_before_transaction_backfill \
  --expected-cases N \
  --source-model MODEL_ID \
  --scope all-missing
```

The second command stages every mutation and atomically swaps the skills and
result ledger only after the complete backfill succeeds. Run
`scripts/validate_frozen_skills_artifact.py` afterwards; a publishable artifact
must have `successful_skill_commits == recovered_ca`,
`grandfathered_seed_recoveries == 0`, full branch coverage, and no audit errors.

The task metadata file is materialized from the public benchmark distribution
and is intentionally not bundled. See [`data/README.md`](data/README.md) for the
required schema and the ground-truth boundary.

Generation success is not an official benchmark result. Final outcomes must be
produced by the fixed external evaluator, and infrastructure failures must stay
separate from semantic failures.

## Release status

The package contains code and protocol definitions, not a claim that the held-out
formal L1/L2/L3 experiment matrix is complete. See
[`docs/RELEASE_INTEGRITY.md`](docs/RELEASE_INTEGRITY.md) for the synchronization
and privacy audit. Add an explicit project license before publishing if reuse
permissions are intended.
