# Script map

Current formal/reproducibility entry points:

- `repro/run_swe_recovery.sh`: portable gate for formal L1 and the three
  retained post-failure analysis arms; it rejects formal L2/L3.
- `repro/run_formal_online_swe.sh`: portable formal L2/L3 online/pre-case gate.
- `run_ca_rewind_loop.py`: formal L1 and the three retained post-failure analysis arms.
- `run_formal_mica_online_swe_20260826.py`: formal L2/L3 isolated SWE runner.
- `run_meta_harness_generator.py`: verified formal-L1 experience extraction/freeze.
- `calibrate_l2_entropy_threshold.py`: train-only L2 threshold calibration.
- `calibrate_l2_adaptive_current_step.py`: train-only frozen threshold1/threshold2
  calibration for the current locator-free `L2` method.
- `run_new_l2_swe_lite.py --method L2`: prospective all-test adaptive
  current-step L2; use a new output directory, never the historical v2 directory.
- `extract_l2_entropy_calibration_observations.py`: calibration observation extraction.
- `faiss_flat_ip_sidecar.py`: exact FAISS `IndexFlatIP` sidecar.
- `collect_papers.py`: rebuild the public MI paper metadata and optional FAISS cache.
- `validate_train_test_isolation.py`: validate the released train/test identity and zero-overlap contract.
- `validate_frozen_skills_artifact.py` and `report_frozen_skills_artifact.py`: frozen-artifact gates.
- `preflight_formal_experiment_20260821.py`: environment-configured fail-closed runtime preflight.

Date suffixes identify the source protocol revision; they do not make older
ambiguous method IDs valid. Cluster-specific orchestration scripts are not part
of the public package.
