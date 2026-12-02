# Data contract

The repository provides frozen split IDs and hashes. Use the upstream SWE-bench
datasets for benchmark task metadata. Run the bootstrap described in the [README](../README.md#getting-started)
to materialize the task file and prepare the matching Docker images.

The [split manifest](splits/skills_train_mini50_protocol_20260824/manifest.json)
defines Lite train150/test150 and Verified train350/test50. Keep reference patches
and grader metadata in the evaluator's workspace. The official held-out Act and
Critical Agent prompts use public task information. Train-only locator supervision
is described in the [method documentation](../docs/PAPER_CHAPTER_3_METHODS.md).

Historical experiment data and generated tables are maintained in the project
archive.
