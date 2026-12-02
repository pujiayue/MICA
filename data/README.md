# Data contract

This directory contains only frozen split identities and hashes. Benchmark task
records, reference patches, container images, trajectories, and generated
results are not redistributed here.

`scripts/run_formal_mica_online_swe_20260826.py --tasks` expects a JSON array of
public benchmark records. Each record must contain at least:

- `instance_id`;
- repository/base-commit fields required by the configured benchmark runtime;
- the public problem statement required by the Act Agent.

Reference patches and test outcomes may be retained in the evaluator's private
record, but must never be rendered into a held-out Act/CA prompt. Ground truth
may reach only the explicitly gated training retry described in
[`docs/PAPER_CHAPTER_3_METHODS.md`](../docs/PAPER_CHAPTER_3_METHODS.md).

The files under `splits/skills_train_mini50_protocol_20260824/` freeze the
skills-training identities: Verified train350 and Lite train150. The historical
Verified mini-50 remains there only for provenance. Current paper evaluation
uses `splits/skills_eval_full150_protocol_20260902/`: Verified test150 is the
exact complement of train350 within the official 500 cases, while Lite reuses
the audited test150. Verify the manifest hashes before launching an experiment.
