#!/usr/bin/env python3
"""Repair missing Git objects required by the frozen SWE-Gym training split.

The local repository keeps the authoritative commit and tree objects.  GitHub
codeload supplies file contents for a commit; every reconstructed index must
produce the original tree hash before the commit is accepted.  This script
does not change experiment outputs, task lists, branches, or Docker images.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
import urllib.parse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


DEFAULT_PARQUET = Path(
    "/new_disk4/jiayue_pu/data_disk1/datasets/SWE-Gym/SWE-Gym/"
    "data/train-00000-of-00001.parquet"
)
DEFAULT_TASKS = Path(
    "/new_disk1/jiayue_pu_data/code_ready/data/splits/"
    "mica_skills_training_20260810/swegym_train_valid_failures_299.json"
)
DEFAULT_REPOS = Path("/tmp/swebench_repos")


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
    capture: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=input_bytes,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture else subprocess.DEVNULL,
        check=check,
    )


def git_output(repo: Path, *args: str) -> bytes:
    return run(["git", "-C", str(repo), *args], capture=True).stdout


def object_exists(repo: Path, object_id: str) -> bool:
    return (
        run(
            ["git", "-C", str(repo), "cat-file", "-e", object_id],
            capture=True,
            check=False,
        ).returncode
        == 0
    )


def archive_ok(repo: Path, commit: str) -> bool:
    return (
        run(
            ["git", "-C", str(repo), "archive", commit],
            capture=False,
            check=False,
        ).returncode
        == 0
    )


def direct_network_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        env.pop(name, None)
    return env


def curl(url: str, output: Path) -> None:
    last_error = ""
    for _ in range(3):
        result = run(
            [
                "curl",
                "-L",
                "--fail",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "30",
                "--max-time",
                "180",
                "-o",
                str(output),
                url,
            ],
            env=direct_network_env(),
            capture=True,
            check=False,
        )
        if result.returncode == 0:
            return
        last_error = result.stderr.decode(errors="replace")
    raise RuntimeError(f"download failed after 3 attempts: {url}: {last_error}")


def ls_tree(repo: Path, tree: str) -> tuple[bytes, list[tuple[str, str, str, str]]]:
    raw = git_output(repo, "ls-tree", "-r", "-z", tree)
    entries: list[tuple[str, str, str, str]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, object_type, object_id = metadata.decode().split()
        entries.append((mode, object_type, object_id, path.decode(errors="surrogateescape")))
    index_info = b"".join(
        f"{mode} {object_type} {object_id}\t".encode()
        + path.encode(errors="surrogateescape")
        + b"\n"
        for mode, object_type, object_id, path in entries
    )
    return index_info, entries


def import_object_from_local(repo: Path, object_type: str, object_id: str) -> bool:
    source = run(
        ["git", "-C", str(repo), "cat-file", object_type, object_id],
        capture=True,
        check=False,
    )
    if source.returncode != 0:
        return False
    written = run(
        ["git", "-C", str(repo), "hash-object", "-t", object_type, "-w", "--stdin"],
        input_bytes=source.stdout,
        capture=True,
    ).stdout.decode().strip()
    return written == object_id


def repair_commit(repo_name: str, repo: Path, commit: str) -> None:
    expected_tree = git_output(repo, "show", "-s", "--format=%T", commit).decode().strip()
    index_info, expected_entries = ls_tree(repo, expected_tree)

    with tempfile.TemporaryDirectory(prefix="swegym_git_repair_") as temporary:
        temporary_path = Path(temporary)
        archive = temporary_path / "source.tar.gz"
        curl(
            f"https://codeload.github.com/{repo_name}/tar.gz/{commit}",
            archive,
        )
        extracted = temporary_path / "tree"
        extracted.mkdir()
        with tarfile.open(archive, "r:gz") as source:
            members = source.getmembers()
            prefix = members[0].name.split("/", 1)[0] + "/"
            for member in members:
                if not member.name.startswith(prefix) or member.name == prefix:
                    continue
                member.name = member.name[len(prefix) :]
                source.extract(member, extracted, filter="data")

        archive_index = temporary_path / "archive.index"
        git_env = dict(os.environ)
        git_env.update(
            {
                "GIT_DIR": str(repo / ".git"),
                "GIT_WORK_TREE": str(extracted),
                "GIT_INDEX_FILE": str(archive_index),
            }
        )
        run(["git", "read-tree", "--empty"], env=git_env)
        run(["git", "add", "-A"], env=git_env)
        run(["git", "write-tree"], env=git_env)

        for _, object_type, object_id, path in expected_entries:
            if object_exists(repo, object_id):
                continue
            if import_object_from_local(repo, object_type, object_id):
                continue
            if object_type != "blob":
                raise RuntimeError(f"missing non-blob object {object_id} for {path}")
            raw_file = temporary_path / "raw_missing"
            encoded_path = urllib.parse.quote(path, safe="/")
            curl(
                f"https://raw.githubusercontent.com/{repo_name}/{commit}/{encoded_path}",
                raw_file,
            )
            actual = run(["git", "hash-object", str(raw_file)], capture=True).stdout.decode().strip()
            if actual != object_id:
                raise RuntimeError(
                    f"raw blob mismatch for {repo_name}@{commit}:{path}: "
                    f"expected={object_id} actual={actual}"
                )
            run(["git", "-C", str(repo), "hash-object", "-t", "blob", "-w", str(raw_file)])

        expected_index = temporary_path / "expected.index"
        git_env["GIT_INDEX_FILE"] = str(expected_index)
        run(["git", "read-tree", "--empty"], env=git_env)
        run(["git", "update-index", "--index-info"], env=git_env, input_bytes=index_info)
        actual_tree = run(["git", "write-tree"], env=git_env, capture=True).stdout.decode().strip()
        if actual_tree != expected_tree:
            raise RuntimeError(
                f"tree mismatch for {repo_name}@{commit}: "
                f"expected={expected_tree} actual={actual_tree}"
            )
    if not archive_ok(repo, commit):
        raise RuntimeError(f"post-repair archive validation failed: {repo_name}@{commit}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPOS)
    args = parser.parse_args()

    selected = set(json.loads(args.task_file.read_text()))
    table = pq.read_table(args.parquet, columns=["instance_id", "repo", "base_commit"])
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in table.to_pylist():
        if row["instance_id"] in selected:
            grouped[str(row["repo"])].append(row)

    repaired = 0
    complete = 0
    for repo_name, rows in sorted(grouped.items()):
        repo = args.repo_root / repo_name.rsplit("/", 1)[-1]
        if not (repo / ".git").exists():
            raise RuntimeError(f"missing local Git repository: {repo}")
        print(f"[repo] {repo_name} cases={len(rows)} path={repo}", flush=True)
        for index, row in enumerate(rows, 1):
            commit = str(row["base_commit"])
            instance_id = str(row["instance_id"])
            if archive_ok(repo, commit):
                complete += 1
                print(f"  [{index}/{len(rows)}] complete {instance_id}", flush=True)
                continue
            print(f"  [{index}/{len(rows)}] repair {instance_id} {commit}", flush=True)
            repair_commit(repo_name, repo, commit)
            repaired += 1
            complete += 1
        print(f"[repo-ok] {repo_name}", flush=True)
    print(
        json.dumps(
            {"selected": len(selected), "validated": complete, "repaired": repaired},
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if complete == len(selected) else 2


if __name__ == "__main__":
    raise SystemExit(main())
