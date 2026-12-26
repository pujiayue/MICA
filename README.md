# MIRCA

Code for *Different Mechanisms, Same Failure: Using Internal Signals to Help Coding Agents Recover*.

<!-- Method figure -->

## Setup

```bash
uv sync --locked --python 3.12.10 --extra dev
uv run --no-sync python -m pytest -q
```

## [SWE-bench](docs/SWE.md)

Run the baselines, Mechanistic Root-cause Rewind (MRR) and Verified Experience Priming (VEP).

```bash
python scripts/run_swe.py Base --dataset lite --config config.local.yaml \
  --tasks runtime/tasks.json --select runtime/test.txt --output-dir runtime/base
```

## [HybridGym-Issue](docs/HybridGym.md)

Run the nine methods in the supplementary table using the [HybridGym environment](docs/HybridGym.md#setup).

```bash
python scripts/run_hybridgym.py --stage prepare
python scripts/run_hybridgym.py --model all --method all --stage plan
python scripts/run_hybridgym.py --model all --method all --stage run
```

## [Ablations, sensitivity and case studies](docs/REPRODUCTION.md)

```bash
uv run --no-sync python scripts/run_study.py --help
uv run --no-sync python scripts/run_case_study.py --help
```
