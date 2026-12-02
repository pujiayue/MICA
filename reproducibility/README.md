# Result artifacts and reconstruction

Read the [formal tables and case dataset](../data/official_experiments/README.md) for
results generated directly from the case records. The [final evidence audit](FINAL_NINE_AUDIT.md) describes nine discrepancies between
the supplied [paper reference](paper/mica_experiment_tables_corrected.md) and the
archived runs. [Reconciliation](TABLE_RECONCILIATION.md) documents the complete
mapping between the reference and the run ledger. See the [retrospective report](REPORT.md),
[error-type analysis](ERROR_TYPE_GAINS.md), and [runtime analysis](RUNTIME_OVERHEAD.md).

| Path | Contents |
| --- | --- |
| `paper/` | Byte-preserved paper tables and CSV/JSON exports |
| `results/corrected_table1_evidence.csv`, `results/corrected_tables2_to_6_evidence.csv` | Paper values, archive checks, run identities and links into the raw archive |
| `results/source_closure_*.csv` | Completion records recovered during the second search |
| `datasets/` | Instance ID, repository, and base commit for all 300 Lite and 500 Verified tasks |
| `../data/splits/skills_train_mini50_protocol_20260824/` | Original frozen case lists and manifest for Lite train150/test150 and Verified train350/test50 |
| `results/benchmark_summary.csv` and `results/benchmark_case_outcomes.csv` | Per-cohort aggregates and each observed, missing, excluded, or conflicting case |
| `results/ablation_*`, `results/root_step_*`, `results/error_type_gain.csv`, `results/runtime_overhead.csv` | Paired analyses and per-case inclusion |
| `results/probe_recording_*` | Probe provenance and strata with attention, hidden-state norm, and top-k logits logs |
| `results/rank_retry_*`, `results/sensitivity_*`, `results/l2_r20_archived_results.csv` | Supplementary retry, budget sensitivity, and versioned snapshot results |
| `skills/`, `results/training_banks.csv` | Frozen train-derived skill definitions and per-bank manifests |
| `experience/self/`, `experience/generalized_lite/`, `experience/generalized_verified/` | Archived L3 experience manifests and libraries |
| `l3_r0016/`, `method_snapshots/` | Frozen L3 implementation and archived implementation files for the named experiment versions |
| `results/artifact_bindings.csv` | SHA-256, archive source, and release-relative path for each frozen artifact |
| `tools/` | Standard-library-only result rebuilding and verification |

Acquire the benchmark task metadata from the upstream SWE-bench datasets. [Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) [Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)

The result denominators distinguish the benchmark inventory, the frozen test cohort and the eligible baseline-failure subset. The latest verified scope for each experiment version is explicit in the ledger. The table records uncovered cases and competing verdicts as missing or conflicting. The available `L1-AdaMAST` method entry is documented in the source contract. Its training and test results require their own archived evidence before entry in the results table.

## Rebuild the result ledgers

Use Python 3.12 or newer. The original evidence bundle is `final_logs/`, a sibling of this checkout in the local release package. Set `MICA_FINAL_LOGS` to its absolute location when it lives elsewhere.

```bash
python reproducibility/tools/analyze.py
python reproducibility/tools/catalog.py
python reproducibility/tools/source_closure.py
python reproducibility/tools/stage_artifacts.py
python reproducibility/tools/render_report.py
python reproducibility/tools/release_tables.py
python reproducibility/tools/write_analysis_notes.py
python reproducibility/tools/verify_release.py
```

The SHA-256 manifest covers the private raw archive. The release CSVs refer to it by relative path. Benchmark aggregate checks, per-case evidence paths, membership/disjointness, and the frozen artifact byte hashes are checked by `verify_release.py`.

For optional external judge runs, set `MICA_JUDGE_API_KEY` (or `OPENAI_API_KEY`) and, if using a custom endpoint, `MICA_JUDGE_BASE_URL`. External strong localization uses `MICA_STRONG_API_KEY` and `MICA_STRONG_BASE_URL`. The published defaults contain no external credentials.
