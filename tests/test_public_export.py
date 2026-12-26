"""Only synthetic, in-memory examples and disposable test directories."""

import json

import pytest

from scripts.check_public_tree import audit
from scripts.validate_frozen_skills_artifact import FEEDBACK_SKILL_ID, sha256_file, strict_audit


@pytest.mark.parametrize(
    "sample",
    [
        "gh" + "p_" + "X" * 32,
        "mailto:" + "tester" + "@" + "test.invalid",
        "/Us" + "ers/" + "test/project",
        "repo" + "__repo-" + "123",
        "skill_" + "999" + "_example",
    ],
)
def test_private_content_is_rejected(tmp_path, sample):
    (tmp_path / "README.md").write_text(sample)
    assert list(audit(tmp_path))


def test_independent_training_support(tmp_path):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    source = []
    results = {}
    for key in ("alpha", "beta"):
        path = tmp_path / key
        write(path, dict(task_id=key, trajectory_id=key))
        write(
            tmp_path / "memory" / (key + ".json"),
            dict(task_id=key, success=True, provenance={"unit": True}),
        )
        results[key] = dict(
            final_success=True,
            validation_protocol="unit",
            rounds=[dict(rewind_success=True, new_trajectory_path=str(path))],
        )
        source.append(
            dict(
                task_id=key,
                source_trajectory_path=str(path),
                source_trajectory_sha256=sha256_file(path),
                split_role="train",
                training_event="official_ca_recovery",
                validation_protocol="unit",
            )
        )

    write(
        tmp_path / "skills" / "summary" / "skill.json",
        dict(skill_id=FEEDBACK_SKILL_ID, provenance_status="system_fixed_id"),
    )

    def valid(support, test="held-out"):
        write(
            tmp_path / "skills" / "analysis" / "skill.json",
            dict(skill_id="example", name="example", source_cases=support),
        )
        return strict_audit(
            root=tmp_path,
            dataset="swe_lite",
            train=set(results),
            test={test},
            resolved=set(),
            requested=set(results),
            latest=results,
            outside_results=[],
        )["valid"]

    assert valid(source)
    assert not valid(source, test="alpha")
    assert not valid([source[0], source[0]])
    assert not valid([source[0], dict(source[1], split_role="test")])
    assert not valid(
        [source[0], dict(source[1], source_trajectory_sha256=source[0]["source_trajectory_sha256"])]
    )
    assert not valid([source[0], dict(source[1], training_event="estimated")])
