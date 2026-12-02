.PHONY: install test test-repro lint smoke preflight manifest

PYTHON ?= python3.12

install:
	uv sync --frozen --extra dev --link-mode copy

test:
	uv run --no-sync pytest -q \
		tests/test_feedback_baselines.py \
		tests/test_latest_experiment_automation.py \
		tests/test_method_contracts.py \
		tests/test_three_layer_scheduler.py \
		tests/test_workspace_checkpoint.py \
		tests/test_frozen_skill_retriever.py \
		tests/test_ground_truth_assisted_locator.py \
		tests/test_l2_entropy_calibration_extractor.py

test-repro:
	$(PYTHON) -m unittest discover -s tests/repro -v

lint:
	uv run --no-sync ruff check mica scripts tests

smoke:
	$(PYTHON) -m py_compile scripts/repro/*.py
	bash -n scripts/repro/bootstrap_online.sh scripts/repro/run_offline.sh scripts/repro/run_swe_recovery.sh scripts/repro/runtime_env.sh

preflight:
	$(PYTHON) scripts/repro/preflight.py --profile code

manifest:
	$(PYTHON) scripts/repro/release_manifest.py --write
