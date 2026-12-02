import json
import subprocess

from scripts.run_formal_mica_online_swe_20260826 import (
    capture_patch_against_base,
    generation_finished,
    task_instruction,
    write_predictions,
)


def test_empty_patch_is_never_generation_complete():
    assert not generation_finished({"generation_complete": True, "final_patch": ""})
    assert not generation_finished({"generation_complete": True, "final_patch": "  \n"})
    assert generation_finished({
        "generation_complete": True,
        "final_patch": "diff --git a/a.py b/a.py\n",
    })


def test_prediction_export_excludes_empty_patch(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(
        "".join([
            json.dumps({
                "task_id": "empty-case", "generation_complete": True,
                "final_patch": "",
            }) + "\n",
            json.dumps({
                "task_id": "patched-case", "generation_complete": True,
                "final_patch": "diff --git a/a.py b/a.py\n",
            }) + "\n",
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "predictions.jsonl"
    write_predictions(results, output, "model")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["instance_id"] for row in rows] == ["patched-case"]


def test_task_instruction_requires_an_implemented_nonempty_patch():
    text = task_instruction("/work/repo", "fix the issue", 2)
    assert "not a question-answering task" in text
    assert "absolute paths" in text
    assert "git diff" in text
    assert "non-empty" in text
    assert "attempt 2" in text


def test_patch_capture_survives_agent_commit(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=tmp_path, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=tmp_path, check=True,
    )
    target = tmp_path / "target.py"
    target.write_text("old = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "target.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=tmp_path, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    target.write_text("new = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "target.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "agent commit"], cwd=tmp_path, check=True)

    assert subprocess.run(
        ["git", "diff", "HEAD"], cwd=tmp_path, check=True,
        capture_output=True, text=True,
    ).stdout == ""
    patch = capture_patch_against_base(str(tmp_path), base)
    assert "-old = 1" in patch
    assert "+new = 2" in patch
