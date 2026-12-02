"""
生成合成失败轨迹，用于离线测试 Error Location Loop 管道。

每条轨迹模拟一个 SWE-Bench-Lite 任务的失败执行过程，包含：
- 真实的 action_type（CmdRunAction / FileEditAction / FileReadAction）
- 拟真的 observation（含错误信息）
- 一个明确的"关键失败步"（用于验证后续 Error Location 结果）

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready
    uv run python scripts/generate_mock_trajectories.py --count 40 --out data/trajectories/train
    uv run python scripts/generate_mock_trajectories.py --count 5  --out data/trajectories/train --seed 99
"""

import argparse
import json
import random
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mica.act_agent.trajectory_recorder import TrajectoryMeta, TrajectoryRecorder, TrajectoryStep


# ---------------------------------------------------------------------------
# Task templates (mimicking SWE-Bench-Lite task families)
# ---------------------------------------------------------------------------

TASK_TEMPLATES = [
    {
        "task_id": "pallets__flask-4045",
        "description": "Fix Blueprint name collision when registering multiple blueprints with the same name.",
        "steps": [
            ("FileReadAction", "cat src/flask/blueprints.py", "class Blueprint:\n    def __init__(self, name, ...): ..."),
            ("CmdRunAction", "grep -n 'register_blueprint' src/flask/app.py", "523:    self.blueprints[blueprint.name] = blueprint"),
            ("FileEditAction", "Edit blueprints.py to raise error on name collision",
             "Error: old_str not found in file. Check line endings."),  # ← 关键失败步（step 3）
            ("CmdRunAction", "python -c 'from flask import Flask; app = Flask(__name__); print(app)'",
             "Traceback: ImportError: cannot import name 'Blueprint'"),
            ("CmdRunAction", "pytest tests/test_blueprints.py -x", "FAILED: 5 tests failed"),
        ],
        "error_step_index": 3,
        "error_type": "wrong_tool_call",
    },
    {
        "task_id": "sympy__sympy-15345",
        "description": "Fix mathematica_code printer for Piecewise expressions.",
        "steps": [
            ("FileReadAction", "cat sympy/printing/mathematica.py", "class MathematicaPrinter:\n    ..."),
            ("FileEditAction", "Add _print_Piecewise method with wrong indent",
             "Success: file written"),
            ("CmdRunAction", "python -c 'from sympy import Piecewise; print(mathematica_code(Piecewise()))'",
             "SyntaxError: unexpected indent at line 412"),  # ← 关键失败步（step 3）
            ("FileEditAction", "Attempt to fix indent again", "Success: file written"),
            ("CmdRunAction", "pytest sympy/printing/tests/test_mathematica.py -x",
             "FAILED: test_mathematica_printer failed\nAssertionError: 'Which[...]' != 'Piecewise[...]'"),
        ],
        "error_step_index": 3,
        "error_type": "hallucination",
    },
    {
        "task_id": "django__django-11099",
        "description": "Usability fix: admin changelist filters should persist across pagination.",
        "steps": [
            ("FileReadAction", "cat django/contrib/admin/views/main.py", "class ChangeList:\n    def get_filters(self, request): ..."),
            ("CmdRunAction", "grep -rn 'preserve_filters' django/contrib/admin/", "5 results found"),
            ("FileEditAction", "Modify get_query_string to drop filter params",
             "Success: 2 lines changed"),  # ← 关键失败步: 错误地删除了 filter params
            ("CmdRunAction", "python manage.py test admin_changelist --keepdb",
             "ERROR: Django system check failed: admin.E108"),
            ("FileReadAction", "cat django/contrib/admin/options.py",
             "def response_change(self, request, obj): ..."),
            ("CmdRunAction", "python manage.py test admin_changelist --keepdb",
             "FAILED: test_filters_preserved (3 errors)"),
        ],
        "error_step_index": 3,
        "error_type": "wrong_tool_call",
    },
    {
        "task_id": "requests__requests-3362",
        "description": "Fix encoding detection when Content-Type header is missing charset.",
        "steps": [
            ("FileReadAction", "cat requests/utils.py", "def get_encoding_from_headers(headers): ..."),
            ("CmdRunAction", "python -c 'import requests; r = requests.get(\"http://httpbin.org/encoding/utf8\")'",
             "Connection refused: httpbin.org"),  # ← 关键失败步: 依赖外部网络
            ("FileEditAction", "Edit utils.py to add fallback encoding", "Success: file written"),
            ("CmdRunAction", "pytest tests/test_utils.py -k encoding", "FAILED: 2 tests"),
        ],
        "error_step_index": 2,
        "error_type": "missing_context",
    },
    {
        "task_id": "scikit-learn__scikit-learn-13496",
        "description": "Fix Pipeline.fit() not passing sample_weight to first step.",
        "steps": [
            ("FileReadAction", "cat sklearn/pipeline.py", "class Pipeline(BaseEstimator): ..."),
            ("FileReadAction", "cat sklearn/utils/validation.py", "def check_is_fitted(estimator): ..."),
            ("FileEditAction", "Modify Pipeline._fit() to forward sample_weight",
             "Success: file written"),
            ("CmdRunAction", "python -c 'from sklearn.pipeline import Pipeline; print(Pipeline.__mro__)'",
             "(<class 'sklearn.pipeline.Pipeline'>, ...)"),
            ("CmdRunAction", "pytest sklearn/tests/test_pipeline.py -x -v",
             "FAILED: test_pipeline_fit_params\nAttributeError: 'NoneType' object has no attribute 'fit_transform'"),  # ← 错误步（5）
            ("FileEditAction", "Try patching fit_transform instead", "Error: pattern not found"),
        ],
        "error_step_index": 5,
        "error_type": "incomplete_plan",
    },
    {
        "task_id": "matplotlib__matplotlib-24149",
        "description": "Fix contour label positioning when axes has log scale.",
        "steps": [
            ("FileReadAction", "cat lib/matplotlib/contour.py", "class ContourSet: ..."),
            ("CmdRunAction", "python -c 'import matplotlib; print(matplotlib.__version__)'", "3.6.0"),
            ("FileEditAction", "Modify clabel() to handle log scale transform",
             "Error: file lib/matplotlib/contours.py not found"),  # ← typo → 关键失败步（3）
            ("FileEditAction", "Correct path: contour.py not contours.py",
             "Error: old_str 'def clabel' not found"),
            ("CmdRunAction", "pytest lib/matplotlib/tests/test_contour.py -x",
             "FAILED: test_contour_log_scale (3 assertions failed)"),
        ],
        "error_step_index": 3,
        "error_type": "wrong_file",
    },
    {
        "task_id": "pylint-dev__pylint-5228",
        "description": "False positive W0611 (unused-import) when import used in type comment.",
        "steps": [
            ("FileReadAction", "cat pylint/checkers/variables.py", "class VariablesChecker: ..."),
            ("CmdRunAction", "grep -n 'type_comment' pylint/checkers/variables.py", "No matches"),
            ("FileEditAction", "Add type_comment parsing in _check_imports",
             "Success: 15 lines added"),
            ("CmdRunAction", "python -m pylint --disable=all --enable=unused-import tests/functional/u/unused_import.py",
             "W0611: 'os' imported but unused (line 3)"),  # ← still failing despite fix
            ("CmdRunAction", "pytest tests/test_functional.py -k unused_import",
             "FAILED: test_unused_import_type_comment"),
        ],
        "error_step_index": 3,
        "error_type": "incomplete_plan",
    },
    {
        "task_id": "astropy__astropy-13236",
        "description": "Fix Table.read() fails silently when format is not supported.",
        "steps": [
            ("FileReadAction", "cat astropy/table/connect.py", "class TableRead(UnifiedReadWrite): ..."),
            ("FileEditAction", "Add explicit error for unsupported formats",
             "Success: error message added"),
            ("CmdRunAction", "python -c \"from astropy.table import Table; t = Table.read('test.csv', format='parquet')\"",
             "TypeError: 'NoneType' object is not callable"),  # ← 根因：format registry lookup 错误
            ("CmdRunAction", "pytest astropy/table/tests/test_connect.py -x",
             "FAILED: test_read_unsupported_format (TypeError not raised)"),
        ],
        "error_step_index": 3,
        "error_type": "wrong_tool_call",
    },
]

# 额外的 error_type 多样性模板
EXTRA_STEPS_BY_TYPE = {
    "hallucination": (
        "FileEditAction",
        "Apply patch from memory (hallucinated function name)",
        "Error: AttributeError: module has no attribute 'parse_response_v2'",
    ),
    "missing_context": (
        "CmdRunAction",
        "pytest tests/ --ignore=tests/integration/",
        "FAILED: ModuleNotFoundError: No module named 'mica_fixtures'",
    ),
    "other": (
        "CmdRunAction",
        "git apply /tmp/fix.patch",
        "error: patch failed: src/core.py:42\nerror: src/core.py: patch does not apply",
    ),
}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def _make_trajectory(template: dict, traj_index: int, rng: random.Random) -> dict:
    """Generate a single synthetic trajectory from a template."""
    traj_id = str(uuid.uuid4())
    task_id = template["task_id"]

    # Add some jitter: occasionally append extra steps after the error
    steps_raw = list(template["steps"])
    if rng.random() < 0.3 and len(steps_raw) < 8:
        etype = template["error_type"]
        extra = EXTRA_STEPS_BY_TYPE.get(etype, EXTRA_STEPS_BY_TYPE["other"])
        steps_raw.append(extra)

    return {
        "traj_id": traj_id,
        "task_id": task_id,
        "task_description": template["description"],
        "steps": steps_raw,
        "error_step_index": template["error_step_index"],
        "error_type": template["error_type"],
    }


def write_trajectory(traj: dict, output_dir: Path, model: str = "mock-qwen3") -> Path:
    """Write one trajectory to a JSONL file using TrajectoryRecorder."""
    traj_id = traj["traj_id"]
    task_id = traj["task_id"]
    filename = f"{task_id}_{traj_id[:8]}.jsonl"
    # Sanitize filename (replace / with __)
    filename = filename.replace("/", "__").replace("\\", "__")
    out_path = output_dir / filename

    recorder = TrajectoryRecorder(out_path)
    recorder.start(
        trajectory_id=traj_id,
        task_id=task_id,
        task_description=traj["task_description"],
        benchmark="swebench_lite",
        model=model,
    )

    for i, (action_type, action_content, observation) in enumerate(traj["steps"], start=1):
        step = TrajectoryStep.create(
            step_index=i,
            action_type=action_type,
            action_content=action_content,
            observation=observation,
        )
        recorder.record_step(step)

    recorder.finish(success=False)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic failed trajectories for offline pipeline testing"
    )
    parser.add_argument("--count", type=int, default=40,
                        help="Number of trajectories to generate (default 40)")
    parser.add_argument("--out", default="data/trajectories/train",
                        help="Output directory (default data/trajectories/train)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--model", default="mock-qwen3", help="Model name to embed in metadata")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.count} synthetic failed trajectories → {out_dir}")

    generated = 0
    for i in range(args.count):
        template = TASK_TEMPLATES[i % len(TASK_TEMPLATES)]
        traj = _make_trajectory(template, traj_index=i, rng=rng)
        out_path = write_trajectory(traj, out_dir, model=args.model)
        print(f"  [{i+1}/{args.count}] {out_path.name}  "
              f"(error_step={traj['error_step_index']}, type={traj['error_type']})")
        generated += 1

    print(f"\nDone: {generated} trajectory files in {out_dir}")

    # Write a ground-truth manifest for later evaluation
    manifest_path = out_dir / "ground_truth.jsonl"
    print(f"Writing ground-truth manifest → {manifest_path}")
    # Rebuild by reading the JSONL files
    count = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for jsonl_path in sorted(out_dir.glob("*.jsonl")):
            if jsonl_path.name == "ground_truth.jsonl":
                continue
            try:
                lines = jsonl_path.read_text(encoding="utf-8").splitlines()
                meta_line = json.loads(lines[0])
                finish_line = json.loads(lines[-1])
                if finish_line.get("record_type") == "finish" and not finish_line.get("success"):
                    # Find the template to get ground truth
                    task_id = meta_line.get("task_id", "")
                    tmpl = next((t for t in TASK_TEMPLATES if t["task_id"] == task_id), None)
                    entry = {
                        "trajectory_id": meta_line.get("trajectory_id"),
                        "task_id": task_id,
                        "expected_error_step_index": tmpl["error_step_index"] if tmpl else None,
                        "expected_error_type": tmpl["error_type"] if tmpl else None,
                    }
                    mf.write(json.dumps(entry) + "\n")
                    count += 1
            except Exception as e:
                print(f"  [warn] skipping {jsonl_path.name}: {e}")
    print(f"Manifest: {count} entries")


if __name__ == "__main__":
    main()
