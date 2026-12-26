#!/usr/bin/env python3
"""Induce a persistent A/B/C failure taxonomy from frozen training traces.

The production artifact requires all 50 training IDs.  ``--allow-partial`` is
reserved for integration smoke tests and marks the artifact provisional.  Test
IDs are accepted separately and treated as a hard exclusion list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from mirca.act_agent.trajectory_recorder import TrajectoryRecorder  # noqa: E402
from mirca.evaluation.adaptive_failure_monitor import (  # noqa: E402
    FailureCode,
    canonical_id_sha256,
)


ANALYSIS_SYSTEM = """\
You induce an evidence-grounded failure taxonomy for a software-engineering
agent. Use only the supplied failed training traces; never infer a reference
solution. Propose recurring failure strategies along the fixed intervention
axes: A=system/harness-level, B=agent role or execution-phase-specific,
C=software-engineering domain-specific. Names, definitions, evidence, and
mitigations must be induced from trace evidence. Avoid generic advice.

Keep the response compact: return at most 8 codes; each definition must be at
most 45 words, each evidence string at most 25 words, and each mitigation at
most 35 words. Use exactly two evidence strings per code. Do not emit Markdown.

Return exactly one JSON object:
{"codes": [{"axis":"A|B|C", "name":"UPPER_SNAKE_NAME",
"definition":"...", "evidence":["observable pattern", "observable pattern"],
"mitigation":"bounded action the agent can take at a runtime checkpoint"}]}
"""


CONSOLIDATION_SYSTEM = """\
Consolidate candidate software-agent failure codes induced independently from
training-trace batches. Merge semantic duplicates, reject unsupported or generic
codes, preserve the fixed axes A=system/harness, B=role/execution phase,
C=software-engineering domain, and retain compact evidence-grounded strategies
that an acting agent can monitor at runtime. Do not add a code absent from the
candidate evidence.

Keep the response compact: return at most 12 codes total; each definition must
be at most 45 words, each evidence string at most 25 words, and each mitigation
at most 35 words. Use exactly two evidence strings per code. Do not emit
Markdown, commentary, or fields outside the JSON object.

Return exactly one JSON object:
{"codes": [{"axis":"A|B|C", "name":"UPPER_SNAKE_NAME",
"definition":"...", "evidence":["observable pattern", "observable pattern"],
"mitigation":"bounded runtime repair"}]}
"""


def _read_ids(path: Path) -> list[str]:
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        ids = [str(item) for item in value]
    else:
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs in {path}")
    return ids


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_json(raw: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError(f"LLM returned no JSON object: {raw[:300]}")
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM returned invalid JSON: {raw[:300]}") from exc


def _compact_candidate_batches(
    candidate_batches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bound the consolidation prompt without changing candidate semantics."""
    compact: list[dict[str, Any]] = []
    for batch in candidate_batches:
        codes: list[dict[str, Any]] = []
        for raw in list(batch.get("codes", []))[:8]:
            if not isinstance(raw, dict):
                continue
            evidence = raw.get("evidence", [])
            if not isinstance(evidence, list):
                evidence = [evidence]
            codes.append({
                "axis": str(raw.get("axis", ""))[:1],
                "name": str(raw.get("name", ""))[:96],
                "definition": str(raw.get("definition", ""))[:600],
                "evidence": [str(item)[:320] for item in evidence[:2]],
                "mitigation": str(raw.get("mitigation", ""))[:480],
            })
        compact.append({
            "batch": batch.get("batch"),
            "task_ids": list(batch.get("task_ids", [])),
            "codes": codes,
        })
    return compact


def _fallback_candidates(candidate_batches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically deduplicate already LLM-induced batch codes."""
    by_axis: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    seen: set[tuple[str, str]] = set()
    for batch in candidate_batches:
        for item in batch.get("codes", []):
            if not isinstance(item, dict):
                continue
            axis = str(item.get("axis", "")).strip().upper()
            name = re.sub(
                r"[^A-Z0-9]+", "_", str(item.get("name", "")).upper()
            ).strip("_")
            key = (axis, name)
            if axis not in by_axis or not name or key in seen:
                continue
            seen.add(key)
            clean = dict(item)
            clean["axis"] = axis
            clean["name"] = name
            by_axis[axis].append(clean)
    # Round-robin preserves coverage of all three intervention axes.
    result: list[dict[str, Any]] = []
    for index in range(max((len(items) for items in by_axis.values()), default=0)):
        for axis in ("A", "B", "C"):
            if index < len(by_axis[axis]):
                result.append(by_axis[axis][index])
    return result


def _normalise_candidates(items: list[dict[str, Any]], max_codes: int) -> list[dict[str, Any]]:
    counts = {"A": 0, "B": 0, "C": 0}
    result: list[dict[str, Any]] = []
    for item in items:
        axis = str(item.get("axis", "")).strip().upper()
        if axis not in counts:
            continue
        counts[axis] += 1
        clean = dict(item)
        clean["axis"] = axis
        clean["code"] = f"{axis}.{counts[axis]}"
        # FailureCode validation rejects vague/incomplete artifacts.
        validated = FailureCode.from_dict(clean)
        result.append({
            "code": validated.code,
            "name": validated.name,
            "axis": validated.axis,
            "definition": validated.definition,
            "evidence": validated.evidence,
            "mitigation": validated.mitigation,
        })
        if len(result) >= max_codes:
            break
    if not result:
        raise ValueError("taxonomy induction yielded no valid codes")
    return result


def _trace_summary(path: Path, max_chars: int) -> tuple[str, str]:
    meta, steps = TrajectoryRecorder.load(path)
    blocks = [f"TASK_ID: {meta.task_id}", f"TASK: {meta.task_description[:1200]}"]
    for step in steps:
        blocks.append(
            f"STEP {step.step_index} [{step.action_type}]\n"
            f"ACTION: {step.action_content[:500]}\n"
            f"OBSERVATION: {step.observation[:700]}"
        )
    text = "\n\n".join(blocks)
    if len(text) > max_chars:
        half = max_chars // 2
        text = text[:half] + "\n\n[...middle omitted...]\n\n" + text[-half:]
    return meta.task_id, text


def _completion(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    *,
    attempts: int = 3,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        retry_instruction = ""
        if attempt > 1:
            retry_instruction = (
                "\n\nRETRY: The previous response was invalid or truncated. "
                "Return a substantially shorter complete JSON object."
            )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system + retry_instruction},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = response.choices[0].message.content or ""
        finish_reason = response.choices[0].finish_reason
        try:
            parsed = _parse_json(raw)
            if not isinstance(parsed.get("codes"), list):
                raise ValueError("LLM JSON object has no codes list")
            return parsed
        except (TypeError, ValueError) as exc:
            last_error = ValueError(
                f"attempt {attempt}/{attempts} finish_reason={finish_reason}: {exc}"
            )
    assert last_error is not None
    raise last_error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--traj-dir", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--forbidden-test-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-traces", type=int, default=50)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--trace-max-chars", type=int, default=7000)
    parser.add_argument("--max-codes", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()

    train_ids = _read_ids(args.train_ids)
    forbidden_ids = _read_ids(args.forbidden_test_ids)
    leakage = sorted(set(train_ids) & set(forbidden_ids))
    if leakage:
        parser.error(f"training IDs overlap forbidden Mini IDs: {leakage}")
    if len(train_ids) != args.expected_traces and not args.allow_partial:
        parser.error(
            f"expected exactly {args.expected_traces} frozen training IDs, got {len(train_ids)}"
        )

    by_task: dict[str, tuple[Path, str]] = {}
    rejected: list[str] = []
    for path in sorted(args.traj_dir.glob("*.jsonl")):
        try:
            task_id, summary = _trace_summary(path, args.trace_max_chars)
        except Exception as exc:
            rejected.append(f"{path.name}: {exc}")
            continue
        if task_id in train_ids:
            if task_id in forbidden_ids:
                parser.error(f"forbidden Mini trajectory selected for induction: {task_id}")
            by_task[task_id] = (path, summary)

    missing = sorted(set(train_ids) - set(by_task))
    if missing and not args.allow_partial:
        parser.error(f"missing {len(missing)} frozen training trajectories: {missing}")
    if len(by_task) < 5:
        parser.error(f"need at least 5 training traces even for smoke; found {len(by_task)}")

    config = yaml.safe_load(args.config.read_text())
    act = config["llm"]["act_agent"]
    model = str(act["model"])
    api_model = model.split("/", 1)[-1] if model.startswith("openai/") else model
    client = OpenAI(
        api_key=str(act.get("api_key", "local-placeholder")),
        base_url=str(act.get("base_url", "http://localhost:8000/v1")),
        http_client=httpx.Client(trust_env=False, timeout=300.0),
    )

    ordered = [by_task[task_id] for task_id in train_ids if task_id in by_task]
    batches = [ordered[i:i + args.batch_size] for i in range(0, len(ordered), args.batch_size)]
    candidate_batches: list[dict[str, Any]] = []
    for index, batch in enumerate(batches, start=1):
        user = (
            f"BATCH {index}/{len(batches)}. Failed training traces:\n\n"
            + "\n\n===== NEXT TRACE =====\n\n".join(summary for _, summary in batch)
        )
        data = _completion(client, api_model, ANALYSIS_SYSTEM, user, args.max_tokens)
        candidate_batches.append({
            "batch": index,
            "task_ids": [
                TrajectoryRecorder.load(path)[0].task_id for path, _ in batch
            ],
            "codes": data.get("codes", []),
        })

    compact_batches = _compact_candidate_batches(candidate_batches)
    consolidation_user = json.dumps(compact_batches, ensure_ascii=False)
    consolidation_mode = "llm_json_object"
    consolidation_error = None
    try:
        consolidated = _completion(
            client,
            api_model,
            CONSOLIDATION_SYSTEM,
            consolidation_user,
            args.max_tokens,
        )
    except ValueError as exc:
        # Do not trap the experiment in an infinite deterministic retry loop.
        # Batch-level summaries are already LLM outputs grounded in all frozen
        # traces, so deterministic deduplication remains LLM-induced and is
        # recorded explicitly in provenance.
        consolidation_mode = "deterministic_dedup_of_llm_batch_codes"
        consolidation_error = str(exc)
        consolidated = {"codes": _fallback_candidates(compact_batches)}
    codes = _normalise_candidates(list(consolidated.get("codes", [])), args.max_codes)

    source_ids = [task_id for task_id in train_ids if task_id in by_task]
    is_complete = len(source_ids) == args.expected_traces == len(train_ids)
    artifact = {
        "schema_version": 1,
        "method": "adamast_inspired_simplified_monitor",
        "status": "frozen" if is_complete else "provisional_smoke_only",
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_task_ids": source_ids,
        "source_task_ids_sha256": canonical_id_sha256(source_ids),
        "forbidden_test_ids_sha256": canonical_id_sha256(forbidden_ids),
        "codes": codes,
        "iaa_gate": {
            "passed": False,
            "annotators": 0,
            "mean_pairwise_cohen_kappa": None,
            "coverage": None,
            "note": (
                "Simplified user-requested arm: no four-annotator IAA gate. "
                "Do not label this artifact a full AdaMAST reproduction."
            ),
        },
        "provenance": {
            "train_ids_path": str(args.train_ids.resolve()),
            "train_ids_sha256": _sha256_file(args.train_ids),
            "forbidden_ids_path": str(args.forbidden_test_ids.resolve()),
            "forbidden_ids_file_sha256": _sha256_file(args.forbidden_test_ids),
            "trajectory_dir": str(args.traj_dir.resolve()),
            "expected_traces": args.expected_traces,
            "available_traces": len(source_ids),
            "missing_task_ids": missing,
            "rejected_files": rejected,
            "batch_size": args.batch_size,
            "analysis_batches": len(candidate_batches),
            "consolidation_mode": consolidation_mode,
            "consolidation_error": consolidation_error,
            "max_tokens": args.max_tokens,
            "runtime_extra_llm_calls": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "status": artifact["status"],
        "source_traces": len(source_ids),
        "missing_traces": len(missing),
        "codes": len(codes),
        "model": model,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
