#!/usr/bin/env bash
set -euo pipefail

# Retired compatibility entry point.  The old implementation trained on
# train50/train95 pools that overlap the new Verified-500/Lite-300 test sets
# and then evaluated unresolved-only subsets.  Running it would violate the
# frozen full-set protocol, so fail closed instead of silently producing data.
ROOT="/new_disk1/jiayue_pu_data/code_ready"
cat >&2 <<EOF
This launcher is retired: its train/test split and unresolved-only evaluation
are protocol-invalid under the 2026-08-10 full-set design.

Use:
  $ROOT/mica_project/scripts/run_qwen36_swegym_skills_training_20260810.sh
for zero-leakage supervised skills training, and
  $ROOT/mica_project/scripts/run_qwen36_fullset_feedback_arm_20260810.sh <method>
for the currently scheduled full-set method arms.
EOF
exit 2
