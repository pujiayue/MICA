from scripts.calibrate_new_l2_multisignal import index_training_trajectories


def test_indexes_exact_and_recorder_suffixed_training_trajectories(tmp_path):
    exact = tmp_path / "repo__case-1.jsonl"
    suffixed = tmp_path / "repo__case-2_abcd1234.jsonl"
    unrelated = tmp_path / "repo__heldout_abcd1234.jsonl"
    for path in (exact, suffixed, unrelated):
        path.write_text("{}\n", encoding="utf-8")

    indexed = index_training_trajectories(
        tmp_path, ["repo__case-1", "repo__case-2"],
    )
    assert indexed == {
        "repo__case-1": exact,
        "repo__case-2": suffixed,
    }


def test_rejects_ambiguous_training_trajectory_versions(tmp_path):
    (tmp_path / "repo__case-1_first.jsonl").write_text("{}\n")
    (tmp_path / "repo__case-1_second.jsonl").write_text("{}\n")
    try:
        index_training_trajectories(tmp_path, ["repo__case-1"])
    except RuntimeError as exc:
        assert "ambiguous frozen training trajectories" in str(exc)
    else:
        raise AssertionError("ambiguous training trajectories must fail closed")
