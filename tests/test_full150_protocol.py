"""Regression tests for the frozen full150 paper-evaluation protocol."""

import json
from pathlib import Path

import pytest

from scripts.run_formal_mica_online_swe_20260826 import (
    load_ids,
    validate_protocol_selection,
)


PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = PROJECT / "data/splits/skills_eval_full150_protocol_20260902"
TRAIN_ROOT = PROJECT / "data/splits/skills_train_mini50_protocol_20260824"


@pytest.mark.parametrize("dataset", ["swe_lite", "swe_verified"])
def test_full150_select_matches_manifest(dataset):
    manifest_path = PROTOCOL_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    select_path = PROTOCOL_ROOT / manifest["datasets"][dataset]["test_file"]
    selected = load_ids(select_path)

    contract = validate_protocol_selection(
        dataset=dataset,
        select_path=select_path,
        selected=selected,
        manifest_path=manifest_path,
    )

    assert contract["protocol_id"] == "skills_eval_full150_protocol_20260902"
    assert contract["test_count"] == 150


def test_verified_train350_and_test150_partition_official_500():
    train = set(load_ids(TRAIN_ROOT / "swe_verified_train350.txt"))
    test = set(load_ids(PROTOCOL_ROOT / "swe_verified_test150.txt"))

    assert len(train) == 350
    assert len(test) == 150
    assert not train & test
    assert len(train | test) == 500


def test_protocol_rejects_modified_select(tmp_path):
    source = PROTOCOL_ROOT / "swe_lite_test150.txt"
    modified = tmp_path / "modified.txt"
    modified.write_text(source.read_text(encoding="utf-8") + "extra__case\n")

    with pytest.raises(ValueError, match="count mismatch"):
        validate_protocol_selection(
            dataset="swe_lite",
            select_path=modified,
            selected=load_ids(modified),
            manifest_path=PROTOCOL_ROOT / "manifest.json",
        )
