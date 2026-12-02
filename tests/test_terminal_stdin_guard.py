from openhands.tools.terminal.impl import _stdin_wait_risk


def test_rejects_unterminated_heredoc():
    command = "python - <<'PY'\nprint('setup')\n"
    assert _stdin_wait_risk(command) == "unterminated heredoc PY"


def test_accepts_complete_heredoc():
    command = "python - <<'PY'\nprint('setup')\nPY\n"
    assert _stdin_wait_risk(command) is None


def test_rejects_leading_sed_without_input():
    assert (
        _stdin_wait_risk("sed -n '6,12p' | cat -A")
        == "sed has no input file or redirection"
    )


def test_accepts_sed_with_file_or_upstream_input():
    assert _stdin_wait_risk("sed -n '6,12p' /tmp/source.py | cat -A") is None
    assert _stdin_wait_risk("printf x | sed -n '1p'") is None
