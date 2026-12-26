"""Check the publishable file set without reading through symlinks."""

import argparse
from pathlib import Path
import re
import sys

ALLOWED = {
    "LICENSE",
    ".python-version",
    ".env.example",
    ".gitignore",
    "uv.lock",
    "pyproject.toml",
    "configs/formal_mirca.example.yaml",
    "configs/llm.example.json",
    "docs/mi_doc_library/index.yaml",
    "scripts/Dockerfile.export-testbed",
    "integrations/openhands-benchmarks/LICENSE",
    "integrations/openhands-benchmarks/requirements.txt",
    "integrations/openhands-benchmarks/benchmarks/utils/Dockerfile.agent-layer",
    "integrations/openhands-benchmarks/benchmarks/utils/Dockerfile.agent-layer-commit0",
    "integrations/openhands-benchmarks/benchmarks/swebench/Dockerfile.swebench-deps",
    "integrations/openhands-benchmarks/benchmarks/swebench/prompts/default.j2",
    "third_party/vLLM-Hook/LICENSE.txt",
    "third_party/vLLM-Hook/requirement.txt",
}
PRIVATE = {
    "data",
    "datasets",
    "splits",
    "private",
    "runs",
    "results",
    "runtime",
    "artifacts",
    "logs",
    "predictions",
    "evidence",
    "archives",
    "trajectories",
    "outputs",
    "checkpoints",
}
INSTANCE = re.compile(r"(?i)(?<![a-z0-9])([a-z0-9][a-z0-9_.-]*__[a-z0-9_.-]+-\d{2,})(?!\d)")


TEXT_CHECKS = {
    "local home or deployment path": re.compile(
        r"(?i)(?:/(?:Users|new_disk\d+|dfs/data|root/data\d*)/|/home/[a-z0-9_-]+/|[A-Z]:\\Users\\)"
    ),
    "address outside reserved examples": re.compile(
        r"(?i)[a-z0-9_.+-]+@(?!example\.(?:invalid|com|org|net)\b)[\w.-]+\.[a-z]{2,}"
    ),
    "embedded credential": re.compile(
        r"-----BEGIN [ A-Z]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-[a-z-]*|hf_)[A-Za-z0-9_-]{20,}"
        r"|AKIA[0-9A-Z]{16}|https?://[^/\s:@]+:[^/\s@]+@"
    ),
    "embedded instance or learned skill identifier": re.compile(
        r"(?i)(?:_1776_[a-z0-9_.-]+-\d+\b|\bskill_\d{3}_[a-z]\w+"
        r"|\b(?:django|sympy|astropy|matplotlib|scikit-learn|sphinx|pytest|pylint|xarray|requests|seaborn|flask)-\d{3,}\b)"
    ),
    "invisible control character": re.compile(r"[\u202a-\u202e\u2066-\u2069]"),
}


def audit(root):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if rel.parts[0] == ".git":
            continue
        if path.is_symlink() or PRIVATE.intersection(rel.parts):
            yield rel, "private path or symbolic link"
        elif path.is_file():
            if rel.as_posix() not in ALLOWED and path.suffix not in {".py", ".md"}:
                yield rel, "file type or name outside the release list"
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                yield rel, "binary content"
                continue
            if "\x00" in content or INSTANCE.search(str(rel)) or INSTANCE.search(content):
                yield rel, "possible benchmark instance or binary data"
            for reason, pattern in TEXT_CHECKS.items():
                if pattern.search(str(rel)) or pattern.search(content):
                    yield rel, reason


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    if not (root / "README.md").is_file():
        parser.error("provide a clean release directory")
    problems = list(audit(root))
    for path, reason in problems:
        print(path, reason, file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print("File, identifier and credential pattern checks passed. Review source text separately.")
