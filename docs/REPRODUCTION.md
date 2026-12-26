# Reproducing the MRR studies

Use the [project environment](../README.md) from the repository root. The runners require your own data, original failed traces, result ledgers, model endpoints and frozen libraries. A successful run through a proxy only tests the implementation. It does not establish results for AgenTracer-8B.

## Skill selection

[One policy](../mirca/critical_agent/skill_policy.py) defines the main and Appendix D settings. Search the frozen diagnostic skills by exact inner product of unit vectors. Exclude entries with incompatible entity types or cosine similarity below 0.30. Keep at most the three highest remaining scores. With no match, record `no_skill_match`. The summarizer is excluded from the diagnostic index. A similar training example is retrieved independently. The cutoff has no role in choosing the error step, deciding a test verdict or assembling the VEP prefix.

We use 0.30 as a reference between 0.20 and 0.40. This convention does not establish an optimum. Freeze the protocol before evaluation and report the actual setting of each run. For each recovered task, consult `protocol.json` and `results.jsonl` for the input hashes, frozen step and rationale, selected card, raw readings, skill scores, feedback and replay paths. Raw values may be logged even when masked from the acting model.

## Lite ablation and sensitivity

Use GPT-OSS-20B, the complete baseline failure subset of the frozen 150 test tasks, and the two original locator ledgers. Use a JSON array for selected IDs and text files with one ID per line for the full train and test splits. Localizations must refer to the same original failed trajectories. Only use verified training examples and skills learned from the training split. A copied, incompatible older library cannot be used as a new formal library.

| Family | Vary | Hold fixed |
|---|---|---|
| Ablation | LLM-only, MI-only, skills-only, MI + skills | Frozen monitor, example, context, actor and budget |
| Cutoff | 0.20 and 0.40 around the main 0.30 | Up to 3 skills, 500 steps |
| Skill limit | 1, 3, 5, 7 | Cutoff 0.30, 500 steps |
| Steps per recovery round | 300, 400, 500 | Cutoff 0.30, up to 3 skills |
| Timing | Each ablation and each additional cutoff with its own monitor-only control | Probe audit and round limit |

The main arm appears once across the first four rows. Each locator has 4 ablation arms, 7 additional sensitivity arms and 12 timing arms. The monitor-only timing control receives the original feedback. LLM-only receives a diagnostic interpretation with MI and skills hidden. The independent auditor collects probe readings for both. For the main arms only the first failed trace is localized, then the same step and reason are reused for up to three attempts. Restore a fresh official image and execute all earlier supported actions before the selected step each round. A failed restore is an infrastructure failure. Interactive histories that cannot be reconstructed are rejected.

In Bash, use the following example after preparing the inputs. Inspect the plan before using the execution stages. Choose `--family ablation`, `sensitivity`, `timing` or `all`. Each stage uses the same arguments and output root.

~~~bash
args=(--family all --config config.gpt-oss.yaml --tasks runtime/tasks.json
      --trajectories runtime/failed_traces --select runtime/failed.json
      --train-ids runtime/train.txt --all-test-ids runtime/test.txt
      --skills-dir runtime/train/skills --memory-dir runtime/train/memory
      --mi-calibration runtime/train/calibration.json
      --at runtime/at/results.jsonl --judge runtime/judge/results.jsonl
      --output-dir runtime/study)
python scripts/run_study.py "${args[@]}" --stage plan
python scripts/run_study.py "${args[@]}" --stage run
python scripts/run_study.py "${args[@]}" --stage eval
python scripts/run_study.py "${args[@]}" --stage report
~~~

The evaluation stage uses the SWE-bench Lite harness. The report stage reads independent reports under the recorded run ID and checks prediction hashes. Empty predictions remain separate, have no official verdict and cannot increase the numerator. Pending cases prevent a final total. Report recovery over the supplied failure subset. Count the original baseline successes once in the combined test total. Supply every failed task, since the report treats the complement as the original successes. Differences in success sets are paired by task. Rates are accompanied by 95% Wilson intervals for complete outcomes. Timing uses the per-case elapsed time including in-loop checks, excluding later independent scoring. The controls are paired by task within each timing row. Keyword categories use the frozen initial diagnosis. Overlapping, ambiguous and verification diagnoses go to the compound category. Category contributions equal 100 times net gains divided by 150. See [study logic](../scripts/run_study.py) for the exact rules.

## Appendix D

The [case study](sequence-source-ablation.md) uses Qwen3.5-4B and a **single** failed task. It reports only that task. Supply the private case manifest and copy the verbatim earlier observation excerpt to a plain-text file. The three arms use the same frozen, three-view skill search and applicability list. Serve the acting model in bfloat16 and verify its deployment first. The precision variable records that confirmation. The actor service must support echoing prompts with token log probabilities.

~~~bash
export MIRCA_SERVING_PRECISION=bf16
case_args=(--config config.qwen4b.yaml --tasks runtime/tasks.json
           --trajectories runtime/case/traces --select runtime/case/one.json
           --train-ids runtime/train.txt --all-test-ids runtime/test.txt
           --skills-dir runtime/qwen4b/skills --memory-dir runtime/qwen4b/memory
           --mi-calibration runtime/qwen4b/calibration.json
           --at runtime/case/at.jsonl --excerpt runtime/case/excerpt.txt
           --case-spec runtime/case/spec.json
           --output-dir runtime/case-study)
python scripts/run_case_study.py "${case_args[@]}" --stage plan
python scripts/run_case_study.py "${case_args[@]}" --stage run --measure-only
python scripts/run_case_study.py "${case_args[@]}" --stage run
python scripts/run_case_study.py "${case_args[@]}" --stage eval
python scripts/run_case_study.py "${case_args[@]}" --stage report
~~~

Keep one writer per directory. Changing a frozen input requires a new directory. A run stops on invalid measurements, changed inputs, mismatched pairs or incomplete execution. Never infer a result from a cached prompt, a model's own success claim or a missing report.
