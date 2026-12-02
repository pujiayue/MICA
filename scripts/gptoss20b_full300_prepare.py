#!/usr/bin/env python3
"""Prepare and verify the local GPT-OSS-20B SWE-Lite full-300 baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def atomic_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text("\n".join(values) + ("\n" if values else ""))
    temporary.replace(path)


def model_files(model_root: Path) -> list[Path]:
    index_path = model_root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    names = sorted(set(index.get("weight_map", {}).values()))
    if not names:
        raise ValueError("model.safetensors.index.json has no weight_map")
    files = [model_root / name for name in names]
    missing = [str(path) for path in files if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError("missing or empty model shards: " + ", ".join(missing))
    return files


def verify_model(model_root: Path, model_alias: Path, hash_weights: bool) -> dict[str, object]:
    config_path = model_root / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "gpt_oss":
        raise ValueError(f"expected model_type=gpt_oss, found {config.get('model_type')}")
    if "GptOssForCausalLM" not in config.get("architectures", []):
        raise ValueError("GptOssForCausalLM architecture is missing")
    shards = model_files(model_root)
    if model_alias.is_symlink():
        if model_alias.resolve() != model_root.resolve():
            raise ValueError(f"model alias points to {model_alias.resolve()}, not {model_root}")
    elif model_alias.exists():
        if model_alias.resolve() != model_root.resolve():
            raise ValueError(f"model alias exists and is not {model_root}: {model_alias}")
    else:
        model_alias.symlink_to(model_root, target_is_directory=True)

    files: list[dict[str, object]] = []
    metadata_names = (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    for name in metadata_names:
        path = model_root / name
        if path.is_file():
            files.append({"name": name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    for path in shards:
        item: dict[str, object] = {"name": path.name, "bytes": path.stat().st_size}
        if hash_weights:
            item["sha256"] = sha256(path)
        files.append(item)
    return {
        "schema_version": 1,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "model_root": str(model_root),
        "served_alias": str(model_alias),
        "model_type": config["model_type"],
        "architectures": config["architectures"],
        "quantization_config": config.get("quantization_config"),
        "weight_shards": len(shards),
        "weight_bytes": sum(path.stat().st_size for path in shards),
        "weight_sha256_included": hash_weights,
        "files": files,
    }


def load_image_manifest(path: Path) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            result[row["instance_id"]] = (row["remote_image"], row["local_image"])
    return result


def verify_docker_images(
    ids: list[str], image_manifest: dict[str, tuple[str, str]], prefix: str
) -> dict[str, object]:
    output = subprocess.check_output(
        ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], text=True
    )
    inventory = set(output.splitlines())
    missing_official: list[str] = []
    missing_agent: list[str] = []
    for instance_id in ids:
        remote_image, local_image = image_manifest[instance_id]
        if remote_image not in inventory and local_image not in inventory:
            missing_official.append(instance_id)
        custom_tag = local_image.rsplit("/", 1)[-1].split(":", 1)[0]
        agent_image = (
            f"ghcr.io/openhands/eval-agent-server:{prefix}-{custom_tag}-source-minimal"
        )
        if agent_image not in inventory:
            missing_agent.append(instance_id)
    if missing_official or missing_agent:
        raise ValueError(
            f"Docker readiness failed: missing_official={len(missing_official)} "
            f"missing_agent={len(missing_agent)}"
        )
    return {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "official_images": len(ids),
        "agent_images": len(ids),
        "image_tag_prefix": prefix,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("/root/MICA/code_ready"))
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("/root/data/mica_experiments/gptoss20b_swe_lite_full300"),
    )
    parser.add_argument("--model-root", type=Path, default=Path("/root/data/models"))
    parser.add_argument("--model-alias", type=Path, default=Path("/root/data/gpt-oss-20b"))
    parser.add_argument("--gpu-indices", default="")
    parser.add_argument("--image-tag-prefix", default="unknown-a91330f")
    parser.add_argument("--verify-docker", action="store_true")
    parser.add_argument("--hash-weights", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    experiment_root = args.experiment_root.resolve()
    tasks_path = repo_root / "data/swebench_lite_tasks.json"
    rows = json.loads(tasks_path.read_text())
    ids = [str(row["instance_id"]) for row in rows]
    if len(ids) != 300 or len(set(ids)) != 300:
        raise ValueError(f"expected 300 unique SWE-Lite IDs, found {len(ids)}/{len(set(ids))}")

    image_manifest_path = repo_root / "data/swebench_lite_image_manifest.tsv"
    image_manifest = load_image_manifest(image_manifest_path)
    if set(ids) != set(image_manifest):
        raise ValueError("task snapshot and official image manifest contain different IDs")

    select_root = experiment_root / "preparation/select"
    full_select = select_root / "swe_lite_full300.txt"
    atomic_lines(full_select, ids)
    select_hash = sha256(full_select)
    dataset_hash = sha256(tasks_path)

    gpu_indices = [int(item) for item in args.gpu_indices.split(",") if item.strip()]
    if len(gpu_indices) != len(set(gpu_indices)):
        raise ValueError("GPU indices contain duplicates")
    shard_counts: dict[str, int] = {}
    if gpu_indices:
        for position, gpu in enumerate(gpu_indices):
            shard = ids[position :: len(gpu_indices)]
            atomic_lines(select_root / f"gpu{gpu}.txt", shard)
            shard_counts[str(gpu)] = len(shard)
        assigned = sum(shard_counts.values())
        if assigned != 300:
            raise ValueError(f"sharding assigned {assigned}, expected 300")

    runtime_data = experiment_root / "runtime/data/swe_lite"
    atomic_json(
        runtime_data / "manifest.json",
        {
            "schema_version": 1,
            "dataset": "swe_lite",
            "source": "princeton-nlp/SWE-bench_Lite",
            "requested_revision": "repository-frozen-snapshot",
            "resolved_revision": f"sha256:{dataset_hash}",
            "relative_root": "data/swebench_lite_tasks.json",
            "files": [
                {
                    "path": "data/swebench_lite_tasks.json",
                    "bytes": tasks_path.stat().st_size,
                    "sha256": dataset_hash,
                }
            ],
        },
    )

    model_provenance_path = experiment_root / "preparation/model-provenance.json"
    model_provenance = verify_model(
        args.model_root.resolve(), args.model_alias, args.hash_weights
    )
    if not args.hash_weights and model_provenance_path.is_file():
        previous = json.loads(model_provenance_path.read_text())
        previous_files = {
            (item.get("name"), item.get("bytes")): item.get("sha256")
            for item in previous.get("files", [])
            if item.get("sha256")
        }
        for item in model_provenance["files"]:
            old_hash = previous_files.get((item.get("name"), item.get("bytes")))
            if old_hash:
                item["sha256"] = old_hash
        model_provenance["weight_sha256_included"] = all(
            item.get("sha256")
            for item in model_provenance["files"]
            if str(item.get("name", "")).endswith(".safetensors")
        )
    atomic_json(model_provenance_path, model_provenance)

    docker_readiness: dict[str, object] | None = None
    if args.verify_docker:
        docker_readiness = verify_docker_images(ids, image_manifest, args.image_tag_prefix)
        atomic_json(experiment_root / "preparation/docker-readiness.json", docker_readiness)

    protocol = {
        "schema_version": 1,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "run_id": "gptoss20b-swe-lite-full300-base-seed20260727",
        "scope": "SWE-bench Lite official full test set (300/300)",
        "canonical_paper_test100": False,
        "scope_note": "This user-requested full-300 baseline is distinct from the frozen paper test100 split.",
        "method": "base",
        "agent": "OpenHands Act agent",
        "feedback": False,
        "rewind": False,
        "critic": "finish_with_production_patch",
        "critic_note": "Deterministic finish/patch validity check; not LLM-as-Judge.",
        "max_iterations": 500,
        "max_retries_per_command": 0,
        "condenser": {"enabled": True, "max_size": 240, "keep_first": 2},
        "seed": 20260727,
        "reasoning_effort": "high",
        "select": str(full_select),
        "select_count": 300,
        "select_sha256": select_hash,
        "dataset_sha256": dataset_hash,
        "gpu_indices": gpu_indices,
        "shard_counts": shard_counts,
        "image_tag_prefix": args.image_tag_prefix,
        "docker_readiness": docker_readiness,
    }
    atomic_json(experiment_root / "preparation/protocol.json", protocol)
    print(json.dumps(protocol, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
