# Script map

Current formal/reproducibility entry points:

- `run_ca_rewind_loop.py`: formal L1 and the three retained post-failure analysis arms.
- `run_formal_mica_online_swe_20260826.py`: formal L2/L3 isolated SWE runner.
- `run_meta_harness_generator.py`: verified formal-L1 experience extraction/freeze.
- `calibrate_l2_entropy_threshold.py`: train-only L2 threshold calibration.
- `extract_l2_entropy_calibration_observations.py`: calibration observation extraction.
- `faiss_flat_ip_sidecar.py`: exact FAISS `IndexFlatIP` sidecar.
- `collect_papers.py`: rebuild the public MI paper metadata and optional FAISS cache.
- `prepare_skills_train_protocol_20260824.py`: historical constructor for the corrected Verified train350 and Lite train150 identities; current held-out test150 is frozen separately under `data/splits/skills_eval_full150_protocol_20260902/`.
- `seed_incremental_skills_continuation.py`: migrate compatible train-only skills, memory, results, and evidence to a corrected frozen split.
- `backfill_recovered_skill_transactions.py`: apply missing `NOPE/UPDATE/ADD` transactions to retained successful recoveries without rerunning Act or the official evaluator.
- `validate_train_test_isolation.py`: split leakage gate.
- `validate_frozen_skills_artifact.py` and `report_frozen_skills_artifact.py`: frozen-artifact gates, including exact result-to-skill transaction linkage and incremental before/after hashes.
- `preflight_formal_experiment_20260821.py`: environment-configured fail-closed runtime preflight.

Date suffixes identify the source protocol revision; they do not make older
ambiguous method IDs valid. Cluster-specific orchestration scripts are not part
of the public package.
