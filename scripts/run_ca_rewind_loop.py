"""
run_ca_rewind_loop.py — CA → Rewind → Re-execute pipeline (E35).

OpenHands SDK 使用 append-only EventStream，没有原生回退 API。
本脚本通过 StepLevelReplayEngine 的 context-injection 模式实现等价语义：

  1. DirectLLMLocator v2: 定位错误步骤 error_step_id
  2. CriticalAgent: MI 探针分析 → 机制性解释 + 行动反馈
  3. prepare_workspace(): 准备干净 git worktree（base_commit 状态 = 回退基准）
  4. StepLevelReplayEngine.replay_until(traj, error_step_id):
       提取 prefix_steps（错误步之前的所有步骤）
  5. StepLevelReplayEngine.inject_and_continue(state, ca_feedback, workspace_override):
       - workspace_override 是 base_commit 干净 worktree（等价于 git reset --hard）
       - continuation_msg = prefix 步骤摘要 + CA 机制解释 + "从这里继续"
       - 启动新的 OpenHands Conversation，agent 重新应用前期工作并避开错误步
  6. 官方 SWE-bench TestSpec + grader 评估 FAIL_TO_PASS/PASS_TO_PASS
  7. 失败时：CA reflect_on_failure → 最多 max_rounds 轮

Usage:
  python scripts/run_ca_rewind_loop.py --limit 20
  python scripts/run_ca_rewind_loop.py --limit 5 --dry-run
  python scripts/run_ca_rewind_loop.py --limit 20 --max-rounds 2
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Any
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import yaml

HOST_REPO_CACHE = os.environ.get(
    "MIRCA_REPO_CACHE",
    str(Path.home() / ".cache" / "mirca" / "swebench_repos"),
)
_clone_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
WORKSPACE_VALIDATION_PROTOCOL = "official_instance_image_v1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
# DirectLLMLocator 在 scripts/ 中
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
# editable .pth missing for openhands-sdk in this venv; add paths explicitly
_SDK_ROOT = PROJECT_ROOT / "third_party" / "software-agent-sdk"
sys.path.insert(0, str(_SDK_ROOT / "openhands-sdk"))
sys.path.insert(0, str(_SDK_ROOT / "openhands-tools"))

from mirca.critical_agent.skill_policy import MAIN_CUTOFF
from mirca.evaluation.method_contracts import FORMAL_METHODS, NEW_L1_LOCATORS

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
              "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PIP_NO_INDEX", "1")
os.environ.setdefault("UV_OFFLINE", "1")
os.environ.setdefault("npm_config_offline", "true")
os.environ.setdefault("YARN_ENABLE_NETWORK", "0")
os.environ.setdefault("CARGO_NET_OFFLINE", "true")
os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")

MAX_ROUNDS = 3


def method_uses_contrastive_memory(method_contract: str | None) -> bool:
    """Retrieve one training example only after freezing the location in new L1."""
    return method_contract not in {
        "formal_l1", "old_L1",
        "analysis_direct_feedback_rewind",
        "analysis_mi_feedback_rewind",
    }


def _health_supports_direct_probe(
    health: dict,
    probe_kind: str,
    attention_endpoint: str,
    hidden_state_endpoint: str,
) -> bool:
    """Accept a dedicated hook or one audited combined attention/HS hook.

    The production Qwen3.6 probe exposes both measurements from one loaded
    model and advertises ``probe=attention+hidden_state``.  Treating that
    truthful combined capability as a non-hook endpoint caused a fail-closed
    startup regression after the current-step L2 code sync.  We still require
    the direct-internal evidence marker, exact hook service identity, combined
    mode, and identical endpoint URLs; an arbitrary health endpoint cannot
    pass this check.
    """
    observed_probe = str(health.get("probe") or "")
    same_combined_endpoint = bool(
        observed_probe == "attention+hidden_state"
        and health.get("mode") == "combined"
        and attention_endpoint.rstrip("/") == hidden_state_endpoint.rstrip("/")
        and probe_kind in {"attention", "hidden_state"}
    )
    return bool(
        health.get("service") == "mirca-real-mi-hook"
        and health.get("evidence") == "direct_model_internal"
        and (observed_probe == probe_kind or same_combined_endpoint)
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextlib.contextmanager
def _repository_lock(repo_name: str):
    """Serialize git metadata mutations across independent arm processes.

    ``threading.Lock`` only protected one Python process.  Skills training and
    the feedback arms are separate processes and were concurrently mutating the
    same base repository's worktree registry, producing exit 128 and 120-second
    timeouts.  A repository-scoped flock fixes the actual cross-process race.
    """
    lock_root = Path(HOST_REPO_CACHE) / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", repo_name)
    with open(lock_root / f"{safe_name}.lock", "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _dind_runtime_lock():
    """Serialize BuildKit operations when the provider's DinD is fragile.

    The lock is opt-in so environments with a normal Docker daemon retain
    their existing concurrency. LLM diagnosis and generation remain parallel;
    only calls that actively occupy the shared DinD/BuildKit daemon are gated.
    """
    lock_path = os.environ.get("MIRCA_DIND_RUNTIME_LOCK", "").strip()
    if not lock_path:
        yield
        return
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

# Rename orchestrator process so that `pkill python` from inner act agent sandboxes
# cannot match and kill the outer loop process.
try:
    from setproctitle import setproctitle as _setproctitle
    _setproctitle("mirca_orchestrator")
except Exception:
    pass

# ─────────────────────────────────────────────────────────────────────────────
# Three-layer Skill Evolution (SkillX + MIND-Skill + IBM Trajectory-Informed)
# ─────────────────────────────────────────────────────────────────────────────
# Per-error-type skill IDs (Layer 2: categorized storage).
# Replaces the single global FEEDBACK_SKILL_ID with one skill per error type.
FEEDBACK_SKILL_ID = "skill_feedback_summary"   # legacy fallback only

# Layer 3: in-memory delta buffer (per error_type, cleared when ≥ threshold)
_DELTA_MIN_AGREE = 2   # SkillX: ≥2 independent observations before UPDATE

# Markers for task-specific content that must never enter the skill library
_TASK_SPECIFIC_MARKERS = (
    "/tmp/", "swebench_repos", ".py:", "django__", "astropy__",
    "sympy__", "pytest__", "flask__", "requests__", "scikit__",
)

_ENABLE_THINKING = {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}

_TRANSIENT_LLM_ERROR_MARKERS = (
    "connection error",
    "connection refused",
    "connection reset",
    "remote protocol error",
    "server disconnected",
    "service unavailable",
    "temporarily unavailable",
    "timed out",
    "timeout",
    "rate limit",
    "too many requests",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
)


def _is_transient_llm_error(error: object) -> bool:
    """Return True for serving/transport failures that must not become outcomes."""
    text = str(error or "").lower()
    return any(marker in text for marker in _TRANSIENT_LLM_ERROR_MARKERS)


def _call_llm_with_retry(label: str, fn, attempts: int = 4, backoff_s: float = 5.0):
    """Retry only transient LLM transport failures without consuming a CA round."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_llm_error(exc) or attempt >= attempts:
                raise
            delay = backoff_s * attempt
            print(
                f"[WARN] {label}: transient serving failure "
                f"({attempt}/{attempts}): {exc}; retrying in {delay:.0f}s",
                flush=True,
            )
            time.sleep(delay)

# Qwen3 plain-text thinking leakage markers (safety net after <think> stripping)
_THINKING_LEAK_MARKERS = (
    "Here's a thinking process",
    "Here's my thinking",
    "Let me analyze",
    "**Analyze User Input",
    "**Deconstruct",
    "Step 1:",
)


def _strip_thinking(text: str) -> str:
    """Strip Qwen3 <think>...</think> blocks; keep only the final answer."""
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    if text.startswith("<think>"):
        text = re.sub(r"<think>[\s\S]*", "", text).strip()
    return text


def _feedback_skill_id(error_type: str) -> str:
    """Return the single global feedback-summarization skill ID."""
    return FEEDBACK_SKILL_ID


def _get_feedback_skill_content(ca, error_type: str = "") -> str | None:
    """Retrieve the single evolved feedback-summarization skill."""
    skill = ca.skills.get_skill(FEEDBACK_SKILL_ID)
    desc = skill.description if skill else None
    return desc if desc and len(desc) > 10 else None


# ── Layer 1: Generalization filter (MIND-Skill + IBM) ────────────────────────

def _layer1_generalize(ca, raw_feedback: str, error_type: str) -> str | None:
    """Generalize raw feedback into a task-agnostic principle.

    Step A: regex pre-clean (IBM entity abstraction)
      - strip /tmp/... paths, task IDs (django__...), backtick file names
    Step B: LLM Retain/Suppress/Eliminate (MIND-Skill taxonomy, thinking ON)
      - RETAIN:   generalizable reasoning patterns
      - SUPPRESS: content inferrable from error_type alone
      - ELIMINATE: task-specific detail (file paths, repo names, line numbers)

    Returns None if nothing generalizable remains or output is still task-specific.
    """
    # Step A: regex pre-clean
    text = raw_feedback
    text = re.sub(r"/tmp/[\w/\-\.]+", "<repo_path>", text)
    text = re.sub(r"`[\w_]+__[\w\-][\w\-/]*`", "<task_id>", text)
    text = re.sub(r"`[/\w\-\.]+\.py[:\d]*`", "<file>", text)
    text = re.sub(r"(?:django|astropy|sympy|flask|requests|pytest|scikit)__[\w\-]+",
                  "<task_id>", text)

    # Step B: LLM Retain/Suppress/Eliminate
    prompt = (
        "You maintain a reusable skill library for a software-engineering AI agent.\n"
        "Generalize the feedback below into a task-agnostic principle.\n\n"
        f"Error type: {error_type or 'unknown'}\n"
        f"Feedback:\n{text[:600]}\n\n"
        "Apply the taxonomy:\n"
        "  RETAIN:   Generalizable reasoning patterns applicable to any codebase\n"
        "  SUPPRESS: Knowledge directly inferrable from the error type (omit)\n"
        "  ELIMINATE: Task-specific details — file paths, repo names, variable names,\n"
        "             test names, line numbers, anything tied to this one task\n\n"
        "Output ONLY the retained content as 2-3 sentences.\n"
        "If nothing generalizable remains, output exactly: SKIP\n"
    )
    try:
        response = ca._client.chat.completions.create(
            model=ca.config["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.6,
            **_ENABLE_THINKING,
        )
        principle = _strip_thinking(response.choices[0].message.content or "").strip()
    except Exception:
        return None

    if not principle or principle.upper() == "SKIP" or len(principle) < 20:
        return None
    if any(m in principle for m in _THINKING_LEAK_MARKERS):
        return None
    if any(m in principle for m in _TASK_SPECIFIC_MARKERS):
        return None
    return principle


# ── Layer 2: Tip category (IBM Trajectory-Informed) ──────────────────────────

def _determine_tip_category(round_num: int) -> str:
    """Classify feedback outcome for IBM-style tip categorization.

    strategy:     Round-1 success — cleanest signal, highest value
    recovery:     Multi-round success — agent recovered after initial failure
    optimization: Succeeded but used many rounds — hints at inefficiency
    """
    if round_num == 1:
        return "strategy"
    elif round_num <= MAX_ROUNDS:
        return "recovery"
    return "optimization"


# ── Layer 3: Delta aggregation (SkillX) ──────────────────────────────────────

def _jaccard(a: str, b: str) -> float:
    """Word-level Jaccard similarity as a cheap semantic overlap proxy."""
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _aggregate_deltas(ca, existing: str, deltas: list[str],
                       error_type: str) -> str | None:
    """LLM: synthesize existing principle + ≥2 new observations into one unified principle."""
    delta_text = "\n".join(f"- {d}" for d in deltas)
    existing_section = f"Current principle:\n{existing}\n\n" if existing else ""
    prompt = (
        f"You are maintaining a feedback skill for error type '{error_type}'.\n\n"
        f"{existing_section}"
        f"New independently-verified observations:\n{delta_text}\n\n"
        "Synthesize into ONE unified principle (2-4 sentences).\n"
        "Rules:\n"
        "- Extract the COMMON PATTERN across all observations\n"
        "- No file paths, repo names, or task-specific details\n"
        "- Must be more general than any single observation\n"
        "- Start directly with the principle, no preamble\n"
    )
    try:
        response = ca._client.chat.completions.create(
            model=ca.config["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.6,
            **_ENABLE_THINKING,
        )
        merged = _strip_thinking(response.choices[0].message.content or "").strip()
    except Exception:
        return deltas[-1] if deltas else None

    if not merged or len(merged) < 20:
        return deltas[-1] if deltas else None
    if any(m in merged for m in _THINKING_LEAK_MARKERS):
        return deltas[-1] if deltas else None
    if any(m in merged for m in _TASK_SPECIFIC_MARKERS):
        return deltas[-1] if deltas else None
    return merged


def _layer3_accumulate(ca, error_type, principle, tip_category, task_id,source_case):
    from mirca.critical_agent.verified_support import support
    skill=ca.skills.get_skill(FEEDBACK_SKILL_ID)
    if not skill or source_case.get("task_id")!=task_id:
        raise ValueError("missing feedback skill or source")
    if _jaccard(principle,skill.description)>.70:
        ca.skills.nope(FEEDBACK_SKILL_ID,principle,source_case=source_case)
        return
    with support(ca.skills,"summary/"+error_type+"/"+tip_category,principle,source_case) as rows:
        if not rows:
            return
        merged=_aggregate_deltas(ca,skill.description,[r["text"] for r in rows],error_type)
        if not merged:
            raise ValueError("empty feedback summary")
        ca.skills.update(FEEDBACK_SKILL_ID,updated_description=merged,source_case=rows[0]["source"],
                         change_summary=f"Aggregated {len(rows)} verified tasks [{tip_category}]")
        for row in rows[1:]:
            ca.skills.nope(FEEDBACK_SKILL_ID,row["text"],source_case=row["source"])


def _save_feedback_skill(ca, raw_feedback: str, error_type: str = "",
                          task_id: str = "", round_num: int = 1, source_case=None) -> None:
    """Three-layer skill evolution pipeline.

    Layer 1 (MIND-Skill + IBM): regex pre-clean → LLM Retain/Suppress/Eliminate
    Layer 2 (IBM):              determine tip_category from round_num
    Layer 3 (SkillX):           buffer delta; UPDATE only when ≥ _DELTA_MIN_AGREE
    """
    principle = _layer1_generalize(ca, raw_feedback, error_type)
    if not principle:
        return  # nothing generalizable — safe no-op

    tip_category = _determine_tip_category(round_num)
    _layer3_accumulate(ca, error_type, principle, tip_category, task_id,source_case)


def _ensure_feedback_summary_skill(ca) -> None:
    """Keep the single feedback-summarization skill available in training mode.

    The mechanism-analysis skills are learned from successful supervised
    recoveries, but the act-facing feedback summarizer is a fixed pipeline
    capability.  Older runs could lose it when every LLM generalization was
    filtered as task-specific, which incorrectly blocked the frozen-library
    gate.  Create the deterministic, task-agnostic capability once; no case
    result or mechanism claim is fabricated by this fallback.
    """
    if ca.skills.get_skill(FEEDBACK_SKILL_ID) is not None:
        return
    ca.skills.add_with_id(
        FEEDBACK_SKILL_ID,
        {
            "skill_name": "feedback_summary",
            "applicable_error_types": ["feedback_summary"],
            "analysis_procedure": (
                "Summarize the verified error mechanism and the minimal corrective "
                "action for the Act agent. Preserve evidence and constraints, "
                "remove task-specific identifiers, and state what to retry from "
                "the failed step."
            ),
            "description": (
                "Summarize verified mechanism evidence into a concise corrective "
                "instruction that the Act agent can apply from the failed step."
            ),
            "tool_calls": [],
            "success_criteria": "The Act agent receives an evidence-grounded, actionable retry instruction.",
            "example": "",
        },
    )


# ---------------------------------------------------------------------------
# Workspace helpers (copied from run_ca_feedback_loop.py)
# ---------------------------------------------------------------------------

def _commit_exists(repo_path: Path, commit: str, env: dict) -> bool:
    r = subprocess.run(
        ["git", "-C", str(repo_path), "cat-file", "-e", f"{commit}^{{commit}}"],
        capture_output=True, timeout=10, env=env,
    )
    return r.returncode == 0


def _instance_image_candidates(instance_id: str) -> tuple[str, ...]:
    encoded_verified = instance_id.lower().replace("__", "_1776_")
    encoded_gym = instance_id.lower().replace("__", "_s_")
    candidates = [
        f"xingyaoww/sweb.eval.x86_64.{encoded_gym}:latest",
        f"docker.m.daocloud.io/xingyaoww/sweb.eval.x86_64.{encoded_gym}:latest",
        f"xingyaoww/sweb.eval.x86_64.{encoded_verified}:latest",
        f"swebench/sweb.eval.x86_64.{encoded_verified}:latest",
        # A prebuilt OpenHands eval image is also an immutable derivative of
        # the official instance image and contains the same /testbed checkout.
        # Use it only when it is already local; _local_instance_image never
        # pulls. This closes coverage for cases whose standalone base tag was
        # removed while its audited runtime remains in the prewarmed daemon.
        (
            "ghcr.io/openhands/eval-agent-server:"
            f"43376f1-7645fe5-sweb.eval.x86_64.{encoded_verified}-source-minimal"
        ),
        (
            "ghcr.io/openhands/eval-agent-server:"
            f"43376f1-sweb.eval.x86_64.{encoded_verified}-source-minimal"
        ),
    ]
    # The archive backend stores each audited OpenHands derivative in an OCI layout.
    # The Dockerfile hash/prefix is part of the immutable record and can differ
    # from the two historical prefixes above.  Admit that exact local tag only
    # when an explicit record root is configured; _local_instance_image still
    # performs inspect-only checks and never pulls from a registry.
    record_root = os.environ.get("MIRCA_AGENT_OCI_RECORD_ROOT", "")
    if record_root:
        record = Path(record_root) / f"{instance_id}.digest"
        if record.is_file():
            fields = record.read_text(encoding="utf-8", errors="replace").split()
            if len(fields) >= 2 and fields[1].startswith(
                "ghcr.io/openhands/eval-agent-server:"
            ):
                candidates.append(fields[1])
    return tuple(dict.fromkeys(candidates))


def _local_instance_image(instance_id: str) -> str | None:
    for image in _instance_image_candidates(instance_id):
        if subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=30,
        ).returncode == 0:
            return image
    if os.environ.get("MIRCA_AUTO_RESTORE_AGENT_IMAGE", "0") == "1":
        record_root = Path(
            os.environ.get(
                "MIRCA_AGENT_OCI_RECORD_ROOT",
                "runtime/oci/records",
            )
        )
        record = record_root / f"{instance_id}.digest"
        fields = record.read_text(encoding="utf-8", errors="replace").split() \
            if record.is_file() else []
        if len(fields) >= 2:
            image = fields[1]
            tag = image.split(":", 1)[-1]
            marker = "-sweb.eval.x86_64."
            prefix = tag.split(marker, 1)[0] if marker in tag else ""
            select_root = Path(
                os.environ.get("MIRCA_RESTORE_SELECT_ROOT", "/dev/shm/mirca-rewind-select")
            )
            select_root.mkdir(parents=True, exist_ok=True)
            select = select_root / f"{instance_id}.{os.getpid()}.{uuid.uuid4().hex}.txt"
            select.write_text(instance_id + "\n", encoding="utf-8")
            try:
                env = os.environ.copy()
                env.update(
                    {
                        "ROOT": str(PROJECT_ROOT),
                        "IMAGE_TAG_PREFIX": prefix,
                        # _ensure_agent_image() is called inside
                        # _dind_runtime_lock(). Re-locking the same path from
                        # the restore subprocess deadlocks against our own
                        # outer exclusive lease. When the outer lock is
                        # configured it already protects the entire restore;
                        # retain standalone restore locking otherwise.
                        "RESTORE_MANAGE_LOCKS": (
                            "0" if os.environ.get("MIRCA_DIND_RUNTIME_LOCK", "").strip()
                            else "1"
                        ),
                        "RESTORE_RUNTIME_LOCK": os.environ.get(
                            "MIRCA_DIND_RUNTIME_LOCK",
                            "runtime/locks/docker.lock",
                        ),
                        # The restore script serializes Docker imports with
                        # RESTORE_OPERATION_LOCK.  Waiting for an unrelated
                        # BuildKit eval to finish can idle the model workers
                        # for the entire eval timeout; allow the deployment
                        # to opt back into strict runtime blocking if needed.
                        "RESTORE_BLOCK_ACTIVE_RUNTIME": os.environ.get(
                            "MIRCA_RESTORE_BLOCK_ACTIVE_RUNTIME", "0"
                        ),
                    }
                )
                restored = subprocess.run(
                    [
                        str(PROJECT_ROOT / "scripts" / "persist_swebench_lite_agent_images.sh"),
                        "restore",
                        str(select),
                        "1",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=3600,
                )
                if restored.returncode == 0 and subprocess.run(
                    ["docker", "image", "inspect", image],
                    capture_output=True,
                    timeout=30,
                ).returncode == 0:
                    return image
                print(
                    f"[WARN] durable image restore failed for {instance_id}: "
                    f"rc={restored.returncode} output={(restored.stdout + restored.stderr)[-1000:]}",
                    flush=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(
                    f"[WARN] durable image restore exception for {instance_id}: {exc}",
                    flush=True,
                )
            finally:
                select.unlink(missing_ok=True)
    return None


def _workspace_from_persistent_oci(
    instance_id: str, base_commit: str, task_unique_id: str,
) -> str | None:
    """Materialize only ``/testbed`` from the audited persistent OCI image.

    On storage-constrained workers, loading entire images for every
    task delays inference. The immutable OCI archive is already the
    source of truth, so applying its layers directly to ``/testbed`` produces
    the same checkout without mutating or waiting for DinD.
    """
    if os.environ.get("MIRCA_DIRECT_OCI_TESTBED", "0") != "1":
        return None
    record_root = Path(
        os.environ.get(
            "MIRCA_AGENT_OCI_RECORD_ROOT",
            "runtime/oci/records",
        )
    )
    record = record_root / f"{instance_id}.digest"
    fields = (
        record.read_text(encoding="utf-8", errors="replace").split()
        if record.is_file() else []
    )
    if len(fields) < 2 or not fields[0].startswith("sha256:"):
        return None
    digest = fields[0].split(":", 1)[1]
    oci_root = record_root.parent
    manifest_path = oci_root / "blobs" / "sha256" / digest
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != digest:
        raise RuntimeError(f"OCI manifest digest mismatch for {instance_id}")
    manifest = json.loads(manifest_bytes)
    layers = list(manifest.get("layers") or [])
    if not layers:
        raise RuntimeError(f"OCI manifest contains no layers for {instance_id}")

    safe_uid = re.sub(r"[^A-Za-z0-9_.-]", "_", task_unique_id)
    cache_root = Path(HOST_REPO_CACHE)
    cache_root.mkdir(parents=True, exist_ok=True)
    worktree = cache_root / (
        f"image_oci_{safe_uid}_{base_commit[:8]}_{uuid.uuid4().hex[:8]}"
    )
    scratch = Path(tempfile.mkdtemp(prefix=".oci-testbed-", dir=cache_root))
    rootfs = scratch / "rootfs"
    rootfs.mkdir()
    try:
        for descriptor in layers:
            layer_digest = str(descriptor.get("digest") or "")
            if not layer_digest.startswith("sha256:"):
                raise RuntimeError(
                    f"unsupported OCI layer digest for {instance_id}: {layer_digest}"
                )
            layer = oci_root / "blobs" / "sha256" / layer_digest.split(":", 1)[1]
            if not layer.is_file():
                raise RuntimeError(f"missing OCI layer for {instance_id}: {layer}")
            with tarfile.open(layer, mode="r:*") as archive:
                relevant = []
                whiteouts: list[tuple[Path, str]] = []
                for member in archive.getmembers():
                    name = member.name
                    while name.startswith("./"):
                        name = name[2:]
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise RuntimeError(
                            f"unsafe OCI layer member for {instance_id}: {member.name}"
                        )
                    if name != "testbed" and not name.startswith("testbed/"):
                        continue
                    relative = Path(name).relative_to("testbed")
                    basename = relative.name
                    if basename.startswith(".wh."):
                        whiteouts.append((relative.parent, basename))
                    else:
                        relevant.append(member)

                # OCI whiteouts describe removals from earlier layers and are
                # applied before ordinary members from the current layer.
                testbed_root = rootfs / "testbed"
                for parent, basename in whiteouts:
                    directory = testbed_root / parent
                    if basename == ".wh..wh..opq":
                        if directory.is_dir():
                            for child in directory.iterdir():
                                if child.is_dir() and not child.is_symlink():
                                    shutil.rmtree(child)
                                else:
                                    child.unlink(missing_ok=True)
                    else:
                        target = directory / basename[4:]
                        if target.is_dir() and not target.is_symlink():
                            shutil.rmtree(target)
                        else:
                            target.unlink(missing_ok=True)
                if relevant:
                    archive.extractall(rootfs, members=relevant, filter="data")

        extracted = rootfs / "testbed"
        if not extracted.is_dir() or not (extracted / ".git").exists():
            raise RuntimeError(
                f"persistent OCI image lacks an extracted git /testbed: {instance_id}"
            )
        os.replace(extracted, worktree)
    except Exception:
        shutil.rmtree(worktree, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    checked = subprocess.run(
        ["git", "-C", str(worktree), "checkout", "--detach", base_commit],
        capture_output=True, text=True, timeout=180,
    )
    if checked.returncode != 0:
        shutil.rmtree(worktree, ignore_errors=True)
        raise RuntimeError(
            f"direct OCI testbed lacks {base_commit}: {checked.stderr[-1000:]}"
        )
    reset = subprocess.run(
        ["git", "-C", str(worktree), "reset", "--hard", base_commit],
        capture_output=True, text=True, timeout=300,
    )
    if reset.returncode != 0:
        shutil.rmtree(worktree, ignore_errors=True)
        raise RuntimeError(
            f"direct OCI testbed cannot reset to {base_commit}: {reset.stderr[-1000:]}"
        )
    return str(worktree)


def _wait_for_docker_ready(timeout_s: int | None = None) -> bool:
    """Wait for a replaced DinD sidecar to accept requests."""
    if timeout_s is None:
        timeout_s = int(os.environ.get("MIRCA_DIND_READY_TIMEOUT", "300"))
    deadline = time.monotonic() + max(1, timeout_s)
    while time.monotonic() < deadline:
        try:
            check = subprocess.run(
                ["docker", "info"], capture_output=True, text=True, timeout=20
            )
            if check.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(min(10, max(1, deadline - time.monotonic())))
    return False


def _transient_docker_failure(output: str) -> bool:
    text = output.lower()
    return any(
        marker in text
        for marker in (
            "cannot connect to the docker daemon",
            "connection reset by peer",
            "broken pipe",
            "failed to dial",
            "connection refused",
            "context canceled",
            "unexpected eof",
            "the docker client must be run with elevated privileges",
            "no such image",
            "not found",
        )
    )


def _workspace_from_local_image(
    instance_id: str, base_commit: str, task_unique_id: str
) -> str | None:
    """Extract an already-built official image; never pull during experiments."""
    if not instance_id:
        return None
    try:
        direct_workspace = _workspace_from_persistent_oci(
            instance_id, base_commit, task_unique_id
        )
        if direct_workspace is not None:
            return direct_workspace
    except Exception as exc:
        print(
            f"[WARN] direct OCI /testbed extraction failed for {instance_id}; "
            f"falling back to audited DinD restore: {exc}",
            flush=True,
        )
    # Image inspection and the optional durable-OCI restore are one DinD
    # mutation transaction.  Without this outer lease, two experiment arms
    # can both observe a cache miss and concurrently import the same
    # multi-gigabyte image.  Besides wasting I/O, that race has repeatedly
    # destabilized the provider's constrained DinD sidecar.  The restore
    # helper is told not to acquire the same lock recursively, so this does
    # not deadlock.
    with _dind_runtime_lock():
        image = _local_instance_image(instance_id)
    workspace_attempts = max(
        1, int(os.environ.get("MIRCA_DOCKER_WORKSPACE_ATTEMPTS", "6"))
    )
    if image is None and os.environ.get("MIRCA_AUTO_RESTORE_AGENT_IMAGE", "0") == "1":
        record_root = Path(
            os.environ.get(
                "MIRCA_AGENT_OCI_RECORD_ROOT",
                "runtime/oci/records",
            )
        )
        if (record_root / f"{instance_id}.digest").is_file():
            for attempt in range(2, workspace_attempts + 1):
                print(
                    f"[WARN] official image unavailable for {instance_id}; "
                    f"waiting for DinD (attempt {attempt}/{workspace_attempts})",
                    flush=True,
                )
                if _wait_for_docker_ready():
                    with _dind_runtime_lock():
                        image = _local_instance_image(instance_id)
                    if image is not None:
                        break
    if image is None:
        return None
    safe_uid = re.sub(r"[^A-Za-z0-9_.-]", "_", task_unique_id)
    worktree = Path(HOST_REPO_CACHE) / (
        f"image_{safe_uid}_{base_commit[:8]}_{uuid.uuid4().hex[:8]}"
    )
    container = ""
    try:
        worktree.mkdir(parents=True, exist_ok=False)
        if os.environ.get("MIRCA_BUILDKIT_ONLY", "0") == "1":
            created = subprocess.CompletedProcess(
                args=["docker", "create"], returncode=125,
                stdout="", stderr="containers/create disabled by MIRCA_BUILDKIT_ONLY",
            )
        else:
            created = subprocess.run(
                ["docker", "create", image, "sleep", "infinity"],
                capture_output=True, text=True, timeout=120,
            )
        if created.returncode == 0:
            container = created.stdout.strip()
            copied = subprocess.run(
                ["docker", "cp", f"{container}:/testbed/.", str(worktree)],
                capture_output=True, text=True, timeout=600,
            )
            if copied.returncode != 0:
                raise RuntimeError(copied.stderr[-1000:])
        else:
            # For BuildKit-only workers, export /testbed through a scratch stage
            # so formal recovery can still use the exact persisted image.
            last_export_output = ""
            for attempt in range(1, workspace_attempts + 1):
                if attempt > 1:
                    print(
                        f"[WARN] retrying BuildKit /testbed export for "
                        f"{instance_id} (attempt {attempt}/{workspace_attempts})",
                        flush=True,
                    )
                    if not _wait_for_docker_ready():
                        last_export_output = "DinD did not become ready before timeout"
                        continue
                    with _dind_runtime_lock():
                        refreshed_image = _local_instance_image(instance_id)
                    if refreshed_image is None:
                        last_export_output = (
                            "DinD recovered but the persistent official image "
                            "could not be restored"
                        )
                        continue
                    image = refreshed_image
                    shutil.rmtree(worktree, ignore_errors=True)
                    worktree.mkdir(parents=True, exist_ok=False)
                with _dind_runtime_lock():
                    exported = subprocess.run(
                        [
                            "docker", "build", "--network=none", "--progress=plain",
                            "--build-arg", f"INSTANCE_IMAGE={image}",
                            "--output", f"type=local,dest={worktree}",
                            "--file", str(PROJECT_ROOT / "scripts" / "Dockerfile.export-testbed"),
                            str(PROJECT_ROOT / "scripts"),
                        ],
                        capture_output=True, text=True, timeout=1800,
                    )
                if exported.returncode == 0:
                    break
                last_export_output = exported.stdout + exported.stderr
                if not _transient_docker_failure(last_export_output):
                    break
            else:
                exported = subprocess.CompletedProcess(
                    args=["docker", "build"], returncode=125,
                    stdout="", stderr=last_export_output,
                )
            if exported.returncode != 0:
                raise RuntimeError(
                    "BuildKit /testbed export failed after "
                    f"{workspace_attempts} allowed attempts: "
                    + last_export_output[-2000:]
                )
    finally:
        if container:
            subprocess.run(
                ["docker", "rm", "-f", container], capture_output=True, timeout=120
            )
    checked = subprocess.run(
        ["git", "-C", str(worktree), "checkout", "--detach", base_commit],
        capture_output=True, text=True, timeout=180,
    )
    if checked.returncode != 0:
        shutil.rmtree(worktree, ignore_errors=True)
        raise RuntimeError(
            f"local image {image} lacks {base_commit}: {checked.stderr[-1000:]}"
        )
    reset = subprocess.run(
        ["git", "-C", str(worktree), "reset", "--hard", base_commit],
        capture_output=True, text=True, timeout=300,
    )
    if reset.returncode != 0:
        shutil.rmtree(worktree, ignore_errors=True)
        raise RuntimeError(
            f"local image {image} cannot reset to {base_commit}: {reset.stderr[-1000:]}"
        )
    return str(worktree)


def _validate_patch_with_buildkit(
    image: str,
    patch: str,
    test_patch: str | None,
    fail_to_pass: list[str] | None,
    pass_to_pass: list[str] | None,
    task_meta: dict | None = None,
) -> tuple[bool, str, bool]:
    """Validate with the official repo-aware SWE-bench TestSpec via BuildKit.

    Formal runs must use the same repository/version-specific command and
    grading parser as the final official evaluation.  The legacy generic
    ``python -m pytest`` gate remains available only behind an explicit opt-out
    for old development jobs.
    """
    use_official_testspec = os.environ.get(
        "MIRCA_OFFICIAL_TESTSPEC_VALIDATION", "1"
    ) == "1"
    test_spec = None
    if use_official_testspec:
        if not task_meta:
            return False, "OFFICIAL_TESTSPEC_METADATA_MISSING", True
        try:
            import swebench.harness.test_spec.test_spec as test_spec_module

            original_make_env = test_spec_module.make_env_script_list
            test_spec_module.make_env_script_list = lambda *_args, **_kwargs: []
            try:
                test_spec = test_spec_module.make_test_spec(
                    task_meta, namespace="swebench"
                )
            finally:
                test_spec_module.make_env_script_list = original_make_env
        except Exception as exc:
            return (
                False,
                f"OFFICIAL_TESTSPEC_GENERATION_ERROR: {type(exc).__name__}: {exc}",
                True,
            )

    token = uuid.uuid4().hex
    root = Path(
        os.environ.get(
            "MIRCA_VALIDATION_TMP",
            str(Path.home() / ".cache" / "mirca" / "validation_tmp"),
        )
    ) / f"buildkit-{token}"
    context = root / "context"
    artifacts = root / "artifacts"
    context.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    (context / "model.patch").write_text(patch, encoding="utf-8")
    (context / "test.patch").write_text(test_patch or "", encoding="utf-8")
    quoted_ftp = " ".join(shlex.quote(str(value)) for value in (fail_to_pass or []))
    quoted_ptp = " ".join(
        shlex.quote(str(value)) for value in (pass_to_pass or [])[:50]
    )
    if test_spec is not None:
        (context / "eval.sh").write_text(test_spec.eval_script, encoding="utf-8")
        test_command = (
            "timeout --signal=TERM --kill-after=30s 1800s "
            "/bin/bash /tmp/eval.sh >> \"$artifact/output.txt\" 2>&1"
        )
    else:
        (context / "eval.sh").write_text("#!/bin/bash\nexit 2\n", encoding="utf-8")
        test_command = (
            "source /opt/miniconda3/etc/profile.d/conda.sh >/dev/null 2>&1 || true; "
            "conda activate testbed >/dev/null 2>&1 || true; "
            f"timeout --signal=TERM --kill-after=30s 1800s python -m pytest "
            f"{quoted_ftp} -x -q --tb=short >> \"$artifact/output.txt\" 2>&1"
        )

    runner = f"""#!/bin/bash
set -uo pipefail
artifact=/tmp/mirca-validation
mkdir -p "$artifact"
cd /testbed
git config core.fileMode false
: > "$artifact/output.txt"
applied=0
if git apply --whitespace=nowarn /tmp/model.patch >> "$artifact/output.txt" 2>&1; then
  applied=1
fi
printf '%s\n' "$applied" > "$artifact/patch_applied"
if [[ "$applied" != 1 ]]; then
  printf '%s\n' 1 > "$artifact/exit_code"
  exit 0
fi
if [[ {0 if test_spec is not None else 1} == 1 && -s /tmp/test.patch ]]; then
  if ! git apply --whitespace=nowarn /tmp/test.patch >> "$artifact/output.txt" 2>&1; then
    printf '%s\n' 2 > "$artifact/exit_code"
    exit 0
  fi
fi
set +e
{test_command}
rc=$?
if [[ {0 if test_spec is not None else 1} == 1 && "$rc" == 0 && -n {shlex.quote(quoted_ptp)} ]]; then
  source /opt/miniconda3/etc/profile.d/conda.sh >/dev/null 2>&1 || true
  conda activate testbed >/dev/null 2>&1 || true
  timeout --signal=TERM --kill-after=30s 1800s python -m pytest {quoted_ptp} -q --tb=short >> "$artifact/output.txt" 2>&1
  rc=$?
fi
set -e
printf '%s\n' "$rc" > "$artifact/exit_code"
exit 0
"""
    (context / "run.sh").write_text(runner, encoding="utf-8")
    (context / "Dockerfile").write_text(
        "ARG INSTANCE_IMAGE\n"
        "FROM ${INSTANCE_IMAGE} AS validation\n"
        "USER root\n"
        "COPY model.patch /tmp/model.patch\n"
        "COPY test.patch /tmp/test.patch\n"
        "COPY eval.sh /tmp/eval.sh\n"
        "COPY run.sh /tmp/run.sh\n"
        "RUN /bin/bash /tmp/run.sh\n"
        "FROM scratch AS export\n"
        "COPY --from=validation /tmp/mirca-validation/ /\n",
        encoding="utf-8",
    )
    fallback_transport = ""
    try:
        quota_exhausted = False
        try:
            uid_prefix = f"{os.getuid()}:"
            for line in Path("/proc/key-users").read_text().splitlines():
                fields = line.split()
                if fields and fields[0] == uid_prefix:
                    used, limit = fields[2].split("/", 1)
                    quota_exhausted = int(used) >= int(limit)
                    break
        except (OSError, ValueError, IndexError):
            quota_exhausted = False
        if quota_exhausted:
            completed = subprocess.CompletedProcess(
                args=["docker", "build"], returncode=125, stdout="",
                stderr=(
                    "MIRCA_KEYRING_PREFLIGHT: per-UID session-key quota is full; "
                    "skip BuildKit and use the audited no-new-keyring fallback"
                ),
            )
        else:
            with _dind_runtime_lock():
                completed = subprocess.run(
                    [
                        "docker", "build", "--no-cache", "--network=host",
                        "--progress=plain", "--build-arg", f"INSTANCE_IMAGE={image}",
                        "--output", f"type=local,dest={artifacts}",
                        "--file", str(context / "Dockerfile"), str(context),
                    ],
                    capture_output=True, text=True, timeout=4500,
                )
        build_output = completed.stdout + completed.stderr
        keyring_exhausted = (
            quota_exhausted
            or (
                completed.returncode != 0
                and "unable to create session key" in build_output.lower()
                and "disk quota exceeded" in build_output.lower()
            )
        )
        if keyring_exhausted:
            # BuildKit's internal OCI worker bypasses Docker's configured
            # runc-no-new-keyring runtime.  On shared hosts it can therefore
            # exhaust the per-UID session-key quota even though ordinary
            # containers remain healthy.  Re-run the identical Dockerfile
            # validation stage with the legacy Docker builder, which *does*
            # honor that runtime, then copy the same audit artifacts out of a
            # stopped container.  The official TestSpec, base image, patch and
            # grading parser are unchanged; only the transport is different.
            fallback_transport = "legacy_docker_no_new_keyring"
            fallback_file = context / "Dockerfile.no-new-keyring-fallback"
            fallback_file.write_text(
                "ARG INSTANCE_IMAGE\n"
                "FROM ${INSTANCE_IMAGE}\n"
                "USER root\n"
                "COPY model.patch /tmp/model.patch\n"
                "COPY test.patch /tmp/test.patch\n"
                "COPY eval.sh /tmp/eval.sh\n"
                "COPY run.sh /tmp/run.sh\n"
                "RUN /bin/bash /tmp/run.sh\n",
                encoding="utf-8",
            )
            tag = f"mirca-validation-no-keyring:{token}"
            container = ""
            fallback_env = dict(os.environ)
            fallback_env["DOCKER_BUILDKIT"] = "0"
            try:
                with _dind_runtime_lock():
                    built = subprocess.run(
                        [
                            "docker", "build", "--no-cache", "--network=host",
                            "--build-arg", f"INSTANCE_IMAGE={image}",
                            "--tag", tag, "--file", str(fallback_file),
                            str(context),
                        ],
                        env=fallback_env, capture_output=True, text=True,
                        timeout=4500,
                    )
                    if built.returncode == 0:
                        created = subprocess.run(
                            ["docker", "create", tag, "/bin/true"],
                            capture_output=True, text=True, timeout=120,
                        )
                        if created.returncode == 0:
                            container = created.stdout.strip()
                            copied = subprocess.run(
                                [
                                    "docker", "cp",
                                    f"{container}:/tmp/mirca-validation/.",
                                    str(artifacts),
                                ],
                                capture_output=True, text=True, timeout=600,
                            )
                        else:
                            copied = created
                    else:
                        copied = built
                completed = subprocess.CompletedProcess(
                    args=built.args,
                    returncode=(
                        built.returncode if built.returncode != 0
                        else copied.returncode
                    ),
                    stdout=(
                        "[MIRCA validation transport fallback: "
                        "legacy_docker_no_new_keyring]\n"
                        + built.stdout + copied.stdout
                    ),
                    stderr=build_output + built.stderr + copied.stderr,
                )
            finally:
                if container:
                    subprocess.run(
                        ["docker", "rm", "-f", container],
                        capture_output=True, text=True, timeout=120,
                    )
                subprocess.run(
                    ["docker", "rmi", "-f", tag],
                    capture_output=True, text=True, timeout=300,
                )
        if completed.returncode != 0:
            return (
                False,
                "BUILDKIT_VALIDATION_TRANSPORT_ERROR: "
                + (completed.stdout + completed.stderr)[-4000:],
                True,
            )
        required = (artifacts / "patch_applied", artifacts / "exit_code")
        if not all(path.is_file() for path in required):
            return False, "BUILDKIT_VALIDATION_ARTIFACTS_MISSING", True
        output_path = artifacts / "output.txt"
        full_output = output_path.read_text(
            encoding="utf-8", errors="replace"
        ) if output_path.is_file() else ""
        output = full_output[-4000:]
        if fallback_transport:
            output = (
                f"VALIDATION_TRANSPORT={fallback_transport}\n" + output
            )
        applied = (artifacts / "patch_applied").read_text().strip() == "1"
        try:
            returncode = int((artifacts / "exit_code").read_text().strip())
        except ValueError:
            return False, "BUILDKIT_VALIDATION_INVALID_EXIT_CODE", True
        if not applied:
            return False, "PATCH_APPLY_FAILED: " + output, False
        if test_spec is not None:
            if returncode in {124, 137}:
                return False, f"OFFICIAL_TESTSPEC_TIMEOUT rc={returncode}\n{output}", True
            try:
                from swebench.harness.grading import get_eval_report

                prediction = {
                    "instance_id": str(task_meta.get("instance_id") or ""),
                    "model_name_or_path": "mirca-rewind-intermediate-validation",
                    "model_patch": patch,
                }
                report = get_eval_report(
                    test_spec=test_spec,
                    prediction=prediction,
                    test_log_path=str(output_path),
                    include_tests_status=True,
                )
                case_report = report.get(prediction["instance_id"], {})
                return bool(case_report.get("resolved")), output, False
            except Exception as exc:
                return (
                    False,
                    f"OFFICIAL_GRADING_ERROR: {type(exc).__name__}: {exc}\n{output}",
                    True,
                )
        return returncode == 0, output, False
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"BUILDKIT_VALIDATION_ERROR: {exc}", True
    finally:
        shutil.rmtree(root, ignore_errors=True)


def validate_patch_in_instance_image(
    instance_id: str,
    patch: str,
    test_patch: str | None,
    fail_to_pass: list[str] | None,
    pass_to_pass: list[str] | None,
    task_meta: dict | None = None,
) -> tuple[bool, str, bool]:
    """Validate a recovery in the authoritative SWE-Gym instance image.

    Returns ``(passed, evidence, infrastructure_failure)``.  Missing images and
    Docker/runtime failures stay retryable; they must never become capability
    failures or contaminate skill statistics.
    """
    # The validation path can also trigger durable OCI restoration. Serialize
    # its cache-miss inspection/import just like workspace creation; otherwise
    # paired L1 workers can both docker-load the same multi-GB image at once.
    with _dind_runtime_lock():
        image = _local_instance_image(instance_id)
    if image is None:
        return (
            False,
            "MISSING_OFFICIAL_INSTANCE_IMAGE: " + _instance_image_candidates(instance_id)[0],
            True,
        )
    if not patch.strip():
        return False, "NO_PATCH: fresh rewind workspace is unchanged", False

    if (
        os.environ.get("MIRCA_BUILDKIT_VALIDATION", "0") == "1"
        or os.environ.get("MIRCA_BUILDKIT_ONLY", "0") == "1"
    ):
        return _validate_patch_with_buildkit(
            image, patch, test_patch, fail_to_pass, pass_to_pass, task_meta
        )

    container = ""
    temporary_root = Path(
        os.environ.get(
            "MIRCA_VALIDATION_TMP",
            str(Path.home() / ".cache" / "mirca" / "validation_tmp"),
        )
    )
    temporary_root.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    patch_path = temporary_root / f"{token}.patch"
    test_patch_path = temporary_root / f"{token}.test.patch"
    patch_path.write_text(patch, encoding="utf-8")
    if test_patch:
        test_patch_path.write_text(test_patch, encoding="utf-8")
    try:
        created = subprocess.run(
            ["docker", "create", image, "sleep", "infinity"],
            check=True, capture_output=True, text=True, timeout=120,
        )
        container = created.stdout.strip()
        subprocess.run(
            ["docker", "start", container], check=True, capture_output=True, timeout=120,
        )
        subprocess.run(
            ["docker", "cp", str(patch_path), f"{container}:/tmp/mirca.patch"],
            check=True, capture_output=True, timeout=120,
        )
        apply_parts = ["cd /testbed", "git apply --whitespace=nowarn /tmp/mirca.patch"]
        if test_patch:
            subprocess.run(
                ["docker", "cp", str(test_patch_path), f"{container}:/tmp/mirca.test.patch"],
                check=True, capture_output=True, timeout=120,
            )
            apply_parts.append("git apply --whitespace=nowarn /tmp/mirca.test.patch")
        quoted_ftp = " ".join(shlex.quote(str(value)) for value in (fail_to_pass or []))
        quoted_ptp = " ".join(shlex.quote(str(value)) for value in (pass_to_pass or [])[:50])
        activate = (
            "source /opt/miniconda3/etc/profile.d/conda.sh >/dev/null 2>&1 || true; "
            "conda activate testbed >/dev/null 2>&1 || true"
        )
        if quoted_ftp:
            apply_parts.append(f"{activate}; python -m pytest {quoted_ftp} -x -q --tb=short")
        if quoted_ptp:
            apply_parts.append(f"{activate}; python -m pytest {quoted_ptp} -q --tb=short")
        command = " && ".join(apply_parts)
        evaluated = subprocess.run(
            ["docker", "exec", container, "bash", "-lc", command],
            capture_output=True, text=True, timeout=1800,
        )
        output = (evaluated.stdout + evaluated.stderr)[-4000:]
        return evaluated.returncode == 0, output, False
    except (subprocess.SubprocessError, OSError) as exc:
        if os.environ.get("MIRCA_BUILDKIT_VALIDATION", "0") == "1":
            return _validate_patch_with_buildkit(
                image, patch, test_patch, fail_to_pass, pass_to_pass
            )
        return False, f"OFFICIAL_IMAGE_VALIDATION_ERROR: {exc}", True
    finally:
        if container:
            subprocess.run(
                ["docker", "rm", "-f", container], capture_output=True, timeout=120,
            )
        patch_path.unlink(missing_ok=True)
        test_patch_path.unlink(missing_ok=True)


def prepare_workspace(
    repo: str,
    base_commit: str,
    task_unique_id: str = "",
    instance_id: str = "",
) -> str:
    """Prepare a fresh git worktree at base_commit (= rewound state)."""
    if not repo or not base_commit:
        raise ValueError(
            f"missing SWE-bench metadata for {instance_id or task_unique_id}: "
            "repo/base_commit are required"
        )

    image_workspace = _workspace_from_local_image(
        instance_id, base_commit, task_unique_id
    )
    if image_workspace is not None:
        return image_workspace
    if os.environ.get("MIRCA_REQUIRE_OFFICIAL_INSTANCE_IMAGE", "0") == "1":
        expected = _instance_image_candidates(instance_id)[0] if instance_id else "(missing instance_id)"
        raise RuntimeError(
            "MISSING_OFFICIAL_INSTANCE_IMAGE: " + expected
            + "; formal MIRCA runs forbid host-repository fallback"
        )

    repo_name = repo.split("/")[-1]
    base_repo = Path(HOST_REPO_CACHE) / repo_name
    uid = f"_{task_unique_id}" if task_unique_id else ""
    # Always allocate a process-unique path.  L1 and L2 intentionally run in
    # parallel over the same task list, so an existence check alone has a TOCTOU
    # race where both processes can select the same worktree path.
    worktree_path = Path(HOST_REPO_CACHE) / (
        f"{repo_name}_{base_commit[:8]}{uid}_{uuid.uuid4().hex[:8]}"
    )

    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.noProxy"
    env["GIT_CONFIG_VALUE_0"] = "localhost,127.0.0.1"

    with _clone_locks[repo_name], _repository_lock(repo_name):
        if not base_repo.exists():
            raise RuntimeError(
                "OFFLINE_ASSET_MISSING: cached repository is required before "
                f"formal execution: {base_repo}. Run bootstrap_online.sh first."
            )

    with _clone_locks[repo_name], _repository_lock(repo_name):
        if not _commit_exists(base_repo, base_commit, env):
            raise RuntimeError(
                "OFFLINE_COMMIT_MISSING: cached repository does not contain "
                f"required commit {base_commit} for {repo}. "
                "Run bootstrap_online.sh first."
            )

    with _repository_lock(repo_name):
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "prune"],
            env=env, capture_output=True, timeout=120,
        )
        subprocess.run(
            ["git", "-C", str(base_repo), "worktree", "add", "--detach",
             str(worktree_path), base_commit],
            check=True, env=env, capture_output=True, timeout=600,
        )
    head = subprocess.run(
        ["git", "-C", str(worktree_path), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, timeout=10, env=env,
    ).stdout.strip()
    if not head.startswith(base_commit[:8]) or not (worktree_path / ".git").exists():
        raise RuntimeError(
            f"Invalid rewind worktree at {worktree_path}: expected {base_commit}, got {head}"
        )
    return str(worktree_path)


def cleanup_workspace(workspace: str) -> None:
    """Remove a per-round checkout after its patch is persisted in JSONL."""
    path = Path(workspace)
    try:
        resolved = path.resolve()
        cache = Path(HOST_REPO_CACHE).resolve()
        if resolved.parent != cache:
            return
    except Exception:
        return
    if path.name.startswith("image_"):
        shutil.rmtree(path, ignore_errors=True)
        return
    repo_name = path.name.split("_", 1)[0]
    with _repository_lock(repo_name):
        subprocess.run(
            ["git", "-C", str(path), "worktree", "remove", "--force", str(path)],
            capture_output=True, timeout=600,
        )
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _run_pytest_capture(worktree: str, fail_to_pass: list[str] | None,
                        timeout: int = 60) -> str:
    if not fail_to_pass or not worktree:
        return ""
    test_args = list(fail_to_pass[:3])
    env = os.environ.copy()
    try:
        r = subprocess.run(
            ["python", "-m", "pytest"] + test_args + ["-x", "--tb=short",
                                                       "-q", "--no-header"],
            capture_output=True, text=True, timeout=timeout,
            cwd=worktree, env=env,
        )
        output = (r.stdout + r.stderr).strip()
        if len(output) > 500:
            output = "...\n" + output[-496:]
        return output
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ""


def _execution_failure_kind(error: str) -> str:
    """Separate retryable serving/runtime failures from model capability."""
    text = (error or "").lower()
    infra_markers = (
        "replay_infrastructure:", "infrastructure:", "prefix diverged", "instance execution", "prefix failure", "unreplayable tool",
        "openhands sdk not available",
        "openhands replay runtime import failed",
        "badrequesterror",
        "connection",
        "timeout",
        "timed out",
        "rate limit",
        "service unavailable",
        "internal server error",
        "internalservererror",
        "unexpected tokens remaining in message header",
        "'messagetoolcall' object has no attribute",
        "context window",
        "unterminated string",
        "tool call",
    )
    return "infrastructure" if any(marker in text for marker in infra_markers) else "capability"


def load_task_metadata(
    data_dir: str | Path | None = None,
    additional_files: list[str] | None = None,
) -> dict[str, dict]:
    # Production starts this script from the repository root, so a relative
    # "data" path loads zero metadata. Always default to mirca_project/data.
    data_root = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
    tasks: dict[str, dict] = {}
    for name in ("swebench_lite_tasks.json", "swebench_verified_tasks.json"):
        cache = data_root / name
        if not cache.exists():
            continue
        with open(cache) as source:
            for task in json.load(source):
                instance_id = task.get("instance_id")
                if isinstance(instance_id, str):
                    tasks[instance_id] = task

    for raw_path in additional_files or []:
        path = Path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = list(payload.values()) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise ValueError(f"task metadata must be a JSON list/object: {path}")
        for task in rows:
            if not isinstance(task, dict):
                continue
            instance_id = task.get("instance_id") or task.get("task_id")
            if isinstance(instance_id, str):
                tasks[instance_id] = task
    return tasks


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RewindRoundResult:
    round_num: int
    error_step_id: str
    ca_feedback: str
    rewind_success: bool
    new_trajectory_path: str
    reflection_reason: str | None = None
    reflection_explanation: str | None = None
    revised_guidance: str | None = None
    elapsed_s: float = 0.0
    probe_results: dict | None = None    # MI 探针实际数值（T4 fix）
    stepwise_principle_injections: int = 0
    stepwise_principles: list[str] = field(default_factory=list)


@dataclass
class RewindLoopResult:
    trajectory_id: str
    task_id: str
    error_step_id: str
    error_step_index: int
    locate_reason: str
    error_type: str = "other"               # error type from locator (may be "other")
    predicted_error_type: str | None = None  # CA-predicted canonical error type after MI analysis
    candidates_info: str = ""               # Phase 1 候选步骤摘要 (multi_candidate mode)
    retrieved_skill_ids: list[str] = field(default_factory=list)
    retrieved_skill_scores: list[float] = field(default_factory=list)
    mi_doc_ids: list[str] = field(default_factory=list)
    candidate_analyses: list[dict] = field(default_factory=list)
    analysis_proposal: dict = field(default_factory=dict)
    feedback_method: str = "mirca_ca"
    feedback_model: str = ""
    agentracer_identity: dict = field(default_factory=dict)
    attribution_input_sha256: str = ""
    locator_raw_output: str = ""
    diagnostic_reused: bool = False
    diagnostic_source: str = ""
    ground_truth_assisted: bool = False
    ground_truth_source: str = ""
    ground_truth_sha256: str = ""
    ground_truth_prior_result_sha256: str = ""
    act_max_iterations: int = 500
    rounds: list[RewindRoundResult] = field(default_factory=list)
    final_success: bool = False
    final_failure_reason: str | None = None
    ca_analysis_failed: bool = False
    validation_protocol: str = WORKSPACE_VALIDATION_PROTOCOL
    method_id: str = ""
    localization_result: dict = field(default_factory=dict)
    localization_immutable_digest: str = ""
    localization_reused: bool = False
    localization_source: str = ""
    redo_evidence_audit: dict = field(default_factory=dict)
    successful_guidance: dict = field(default_factory=dict)
    training_write_error: str = ""
    act_feedback_chars: int = 0
    serving_provenance: dict = field(default_factory=dict)
    error: str | None = None
    elapsed_total_s: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rounds"] = [asdict(r) for r in self.rounds]
        return d


def current_serving_provenance(cfg: dict) -> dict:
    """Read the actual Act endpoint identity without inheriting host proxies.

    Result rows are upserted by task ID, so a line-number boundary cannot show
    which checkpoint served a retried case. Persist endpoint identity on every
    row and reject an in-case checkpoint/precision transition below.
    """
    llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    base_url = str(llm_cfg.get("base_url", "http://127.0.0.1:8010/v1")).rstrip("/")
    models_url = f"{base_url}/models" if base_url.endswith("/v1") else f"{base_url}/v1/models"
    api_key = str(llm_cfg.get("api_key", "local-placeholder"))
    result = {
        "observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": base_url,
        "served_model_id": "",
        "model_root": "",
        "precision": str(os.environ.get("MIRCA_SERVING_PRECISION", "")).lower(),
        "tensor_parallel_size": os.environ.get("MIRCA_SERVING_TP_SIZE", ""),
        "physical_gpus": [
            int(value)
            for value in os.environ.get("MIRCA_ACT_PHYSICAL_GPUS", "").split(",")
            if value.strip().isdigit()
        ],
        "error": "",
    }
    try:
        request = Request(
            models_url,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
        rows = payload.get("data") or []
        if rows:
            result["served_model_id"] = str(rows[0].get("id") or "")
            result["model_root"] = str(rows[0].get("root") or "")
        if not result["precision"]:
            result["precision"] = (
                "fp8" if "fp8" in result["model_root"].lower() else "bf16"
            )
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def serving_identity(provenance: dict) -> tuple[str, str, str]:
    return (
        str(provenance.get("served_model_id") or ""),
        str(provenance.get("model_root") or ""),
        str(provenance.get("precision") or ""),
    )


# ---------------------------------------------------------------------------
# Build agents
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class _LocatorAdapter:
    """统一 DirectLLMLocator / TracerV2Locator 的输出字段，暴露 .locate() → SimpleAttr。"""
    def __init__(self, inner, locator_type: str):
        self._inner = inner
        self._type = locator_type

    def locate(self, meta, steps):
        attr = self._inner.locate(meta, steps)
        # 统一为 (error_step_id, error_step_index, reason)
        if self._type == "tracerv2":
            attr.error_step_id    = attr.mistake_step_id
            attr.error_step_index = attr.mistake_step_index
            attr.reason           = attr.mistake_reason
        return attr


class _FeedbackProviderLocatorAdapter:
    """Use a comparison provider only for localization, never for final feedback."""

    def __init__(self, provider):
        self._provider = provider

    def locate(self, meta, steps):
        attr = self._provider.analyze(meta, steps)
        # FeedbackAttribution already exposes the normalized fields required by
        # freeze_localization. It is returned intact so raw output is auditable.
        return attr


class _MultiCandidateLocatorAdapter:
    """
    Phase 1+2 两阶段定位适配器：
    - Phase 1: MultiCandidateLocator 输出 4-6 个候选步骤（带 error_type_hint）
    - Phase 2: ErrorTypeClassifier 对每个候选精确分类，精化 error_type
    暴露与 _LocatorAdapter 相同的 .locate() → SimpleAttr 接口。

    当 use_multi_candidate_mi=True 时，返回的 attr.all_candidates 包含全部候选，
    供 CA.analyze_candidates() 对每个候选分别做 MI 分析（正确的 MI doc 使用方式）。
    """
    def __init__(self, phase1_locator, phase2_classifier,
                 use_multi_candidate_mi: bool = False):
        self._phase1 = phase1_locator
        self._phase2 = phase2_classifier
        self._use_multi_candidate_mi = use_multi_candidate_mi

    def locate(self, meta, steps, ground_truth_solution: str | None = None):
        from dataclasses import dataclass, field as dc_field

        @dataclass
        class _SimpleAttr:
            error_step_id: str
            error_step_index: int
            reason: str
            error_type: str = "other"
            candidates_info: str = ""
            # all_candidates: non-empty when use_multi_candidate_mi=True,
            # lets CA.analyze_candidates() run MI analysis per candidate
            all_candidates: list = dc_field(default_factory=list)

        # Phase 1: 召回 4-6 个候选步骤
        multi_attr = self._phase1.locate(
            meta,
            steps,
            ground_truth_solution=ground_truth_solution,
        )
        candidates = multi_attr.candidates

        if not candidates:
            last = steps[-1]
            return _SimpleAttr(
                error_step_id=last.step_id,
                error_step_index=last.step_index,
                reason="[multi_candidate fallback] no candidates returned",
            )

        # Phase 2: 对每个候选精化 error_type（ErrorTypeClassifier）
        steps_by_id = {s.step_id: s for s in steps}
        steps_by_idx = {s.step_index: s for s in steps}

        # 带精化 error_type 的完整候选列表（用于 CA.analyze_candidates）
        refined_candidates: list[dict] = []

        best_candidate = candidates[0]
        best_combined_score = candidates[0].confidence
        best_error_type = candidates[0].error_type_hint

        for candidate in candidates:
            step_obj = steps_by_id.get(candidate.step_id) or steps_by_idx.get(candidate.step_index)
            step_action = (step_obj.action_content or "")[:400] if step_obj else ""
            step_obs = (step_obj.observation or "")[:300] if step_obj else ""

            refined_type = candidate.error_type_hint
            refined_conf = candidate.confidence
            try:
                clf_result = self._phase2.classify(
                    reason_text=candidate.reason,
                    step_action=step_action,
                    step_obs=step_obs,
                )
                combined = candidate.confidence * 0.4 + clf_result.confidence * 0.6
                refined_type = clf_result.error_type
                refined_conf = combined
                if combined > best_combined_score:
                    best_combined_score = combined
                    best_candidate = candidate
                    best_error_type = clf_result.error_type
            except Exception:
                pass

            refined_candidates.append({
                "step_id": candidate.step_id,
                "step_index": candidate.step_index,
                "reason": candidate.reason,
                "error_type": refined_type,
                "confidence": refined_conf,
            })

        # 构建 candidates 摘要（日志用）
        cand_summary = " | ".join(
            f"step{c['step_index']}({c['error_type']},{c['confidence']:.2f})"
            for c in refined_candidates[:5]
        )

        return _SimpleAttr(
            error_step_id=best_candidate.step_id,
            error_step_index=best_candidate.step_index,
            reason=best_candidate.reason,
            error_type=best_error_type,
            candidates_info=cand_summary,
            # 当 use_multi_candidate_mi=True 时，传递全部候选给 CA
            all_candidates=refined_candidates if self._use_multi_candidate_mi else [],
        )


def generate_no_mi_feedback(
    error_step_index: int,
    reason: str,
    error_type: str = "other",
    task_description: str = "",
    feedback_skill_content: str = "",
) -> str:
    """Direct structured feedback without MI probe analysis.

    Used for the --no-mi baseline experiment: TracerV2/DirectLLM locator output
    formatted directly as Act Agent feedback, bypassing Critical Agent MI analysis.
    """
    type_hint = f" (error type: {error_type})" if error_type and error_type != "other" else ""
    skill_guide = ""
    if feedback_skill_content:
        skill_guide = (
            "\nApply this frozen train-derived feedback-writing skill:\n"
            f"{feedback_skill_content[:400]}\n"
        )
    return (
        f"CRITICAL ERROR IDENTIFIED{type_hint}\n\n"
        f"At step {error_step_index}, the agent made a critical mistake that caused "
        f"the task to fail.\n\n"
        f"What went wrong: {reason}\n\n"
        f"How to fix it: On your next attempt, avoid the approach taken at step "
        f"{error_step_index}. Before making any changes:\n"
        f"1. Re-read all relevant files carefully to understand the full context.\n"
        f"2. Verify your hypothesis matches the actual error message and test failures.\n"
        f"3. Choose a different approach than the one that failed.\n"
        f"{skill_guide}"
    )


def _strip_openai_provider(model: object) -> str:
    """Remove only LiteLLM's provider prefix, preserving absolute paths."""
    value = str(model)
    return value.split("/", 1)[-1] if value.startswith("openai/") else value


def build_locator(cfg: dict, locator_type: str = "direct_llm_v2", use_strong_locator: bool = True):
    llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    locator_cfg = {
        "model": _strip_openai_provider(
            llm_cfg.get("model", "Qwen3.6-35B-A3B")
        ),
        "base_url": llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": llm_cfg.get("api_key", "local-placeholder"),
        "max_tokens": 512,
    }

    # locator_strong: 外部强模型（GPT-5.5）用于 multi_candidate_mi Phase 1 召回
    # use_strong_locator=False（--no-strong-locator）时 fallback 到本地 error_locator 配置
    _el_raw = cfg.get("llm", {}).get("error_locator", {})
    _strong_raw = cfg.get("llm", {}).get("locator_strong", {}) if use_strong_locator else {}
    strong_cfg = {
        "model": _strong_raw.get("model") or _el_raw.get("model", "Qwen3.6-35B-A3B"),
        "base_url": (
            os.environ.get("MIRCA_STRONG_BASE_URL")
            or _strong_raw.get("base_url")
            or _el_raw.get("base_url", "http://localhost:8000/v1")
        ),
        "api_key": (
            os.environ.get("MIRCA_STRONG_API_KEY")
            or _strong_raw.get("api_key")
            or _el_raw.get("api_key", "local-placeholder")
        ),
        "max_tokens": _strong_raw.get("max_tokens", 2048),
        "temperature": _strong_raw.get("temperature", 0.0),
    }

    if locator_type == "llm_judge":
        from mirca.evaluation.feedback_baselines import build_feedback_provider

        provider = build_feedback_provider(
            "llm_judge", cfg.get("llm", {}).get("act_agent", {})
        )
        return _FeedbackProviderLocatorAdapter(provider)
    if locator_type == "tracerv2":
        from mirca.error_locator.tracerv2_locator import TracerV2Locator
        locator_cfg["max_tokens"] = 1024
        inner = TracerV2Locator(locator_cfg)
        print("[INFO] Locator: TracerV2 (MIRCA direct attribution)")
        return _LocatorAdapter(inner, locator_type)
    elif locator_type == "multi_candidate":
        from mirca.error_locator.multi_candidate_locator import MultiCandidateLocator
        from mirca.error_locator.error_type_classifier import ErrorTypeClassifier
        phase1_cfg = {**locator_cfg, "max_tokens": 1024}
        phase2_cfg = {**locator_cfg, "max_tokens": 512}
        phase1 = MultiCandidateLocator(phase1_cfg)
        phase2 = ErrorTypeClassifier(phase2_cfg)
        print("[INFO] Locator: MultiCandidate (Phase1=recall 4-6 steps, Phase2=LLM classifier)")
        return _MultiCandidateLocatorAdapter(phase1, phase2, use_multi_candidate_mi=False)
    elif locator_type == "multi_candidate_mi":
        # Phase-1 使用强模型（GPT-5.5）召回 4-6 候选步骤
        # Phase-2 走本地 error_locator 做 MI 分析（ErrorTypeClassifier）
        from mirca.error_locator.multi_candidate_locator import MultiCandidateLocator
        from mirca.error_locator.error_type_classifier import ErrorTypeClassifier
        phase1_cfg = {**strong_cfg, "max_tokens": strong_cfg.get("max_tokens", 2048)}
        phase2_cfg = {**locator_cfg, "max_tokens": 512}
        phase1 = MultiCandidateLocator(phase1_cfg)
        phase2 = ErrorTypeClassifier(phase2_cfg)
        print(f"[INFO] Locator: MultiCandidate-MI (Phase1={phase1_cfg['model']}@{phase1_cfg['base_url']}, Phase2=MI analysis)")
        return _MultiCandidateLocatorAdapter(phase1, phase2, use_multi_candidate_mi=True)
    else:
        from run_direct_llm_localization import DirectLLMLocator
        inner = DirectLLMLocator(locator_cfg, prompt_version=2)
        print("[INFO] Locator: DirectLLM v2")
        return _LocatorAdapter(inner, locator_type)


def build_critical_agent(cfg: dict, skills_dir: str, library_path: str | None,
                         enable_thinking: bool = True,
                         memory_dir: str = "data/contrastive_memory",
                         use_contrastive_memory: bool = True,
                         require_real_mi_hooks: bool = False,
                         skill_retrieval_top_k: int = 0,
                         require_faiss_skills: bool = False):
    from mirca.critical_agent.critical_agent import CriticalAgent
    from mirca.critical_agent.skill_manager import SkillManager
    from mirca.critical_agent.knowledge_base import MIKnowledgeBase
    from mirca.critical_agent.contrastive_memory import ContrastiveMemory
    from mirca.probes.base_probe import ProbeToolRegistry
    from mirca.skills.gep_bridge import GEPRuntime

    probes = ProbeToolRegistry()
    _hook_dir = os.environ.get("MIRCA_VLLM_HOOK_PATH", "vLLM-Hook")
    _llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    _model_name = _strip_openai_provider(
        _llm_cfg.get("model", "Qwen3.6-35B-A3B")
    )
    _probes_cfg = cfg.get("probes", {})
    _probe_config = {
        "base_url": _llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": _llm_cfg.get("api_key", "local-placeholder"),
        "served_model_name": _model_name,
        "train_layer_norms": _probes_cfg.get("train_layer_norms", {}),
        "attn_hook_server_url": _probes_cfg.get("attn_hook_server_url", ""),
        "hs_hook_server_url":   _probes_cfg.get("hs_hook_server_url", ""),
        "require_direct_internal_hooks": bool(require_real_mi_hooks),
    }
    frozen_mi_cache = os.environ.get("MIRCA_FROZEN_MI_CACHE", "").strip()
    if require_real_mi_hooks:
        import json as _json
        import urllib.request as _urlrequest

        expected_model_path = (
            str(Path(_model_name).resolve()) if Path(_model_name).is_absolute()
            else _model_name
        )
        if frozen_mi_cache:
            from mirca.probes.frozen_probe_cache import validate_frozen_probe_cache

            validate_frozen_probe_cache(
                frozen_mi_cache,
                model_name=expected_model_path,
            )
        else:
            expected = {
                "attention": _probe_config["attn_hook_server_url"],
                "hidden_state": _probe_config["hs_hook_server_url"],
            }
            # vLLM can expose a short served ID while the probe uses the absolute
            # checkpoint path. Resolve only an exact, unique advertised mapping.
            if not Path(_model_name).is_absolute():
                import httpx
                with httpx.Client(trust_env=False, timeout=10) as client:
                    response = client.get(
                        _probe_config["base_url"].rstrip("/") + "/models",
                        headers={"Authorization": "Bearer " + str(_probe_config["api_key"])},
                    )
                    response.raise_for_status()
                    rows = [r for r in response.json()["data"] if r["id"] == _model_name]
                if len(rows) != 1:
                    raise RuntimeError("unknown or ambiguous Act model for MI")
                advertised_root = rows[0].get("root") or _model_name
                if Path(advertised_root).is_absolute():
                    expected_model_path = str(Path(advertised_root).resolve())
            for probe_kind, endpoint in expected.items():
                if not endpoint:
                    raise RuntimeError(f"formal MI requires a real {probe_kind} hook endpoint")
                try:
                    opener = _urlrequest.build_opener(_urlrequest.ProxyHandler({}))
                    with opener.open(f"{endpoint.rstrip('/')}/health", timeout=5) as response:
                        health = _json.loads(response.read().decode("utf-8"))
                except Exception as exc:
                    raise RuntimeError(
                        f"formal MI hook preflight failed for {probe_kind} at {endpoint}: {exc}"
                    ) from exc
                if not _health_supports_direct_probe(
                    health,
                    probe_kind,
                    _probe_config["attn_hook_server_url"],
                    _probe_config["hs_hook_server_url"],
                ):
                    raise RuntimeError(
                        f"formal MI rejected non-hook endpoint for {probe_kind}: {health!r}"
                    )
                observed_model = str(health.get("model") or "")
                observed_model_path = (
                    str(Path(observed_model).resolve())
                    if observed_model and Path(observed_model).is_absolute()
                    else observed_model
                )
                if observed_model_path != expected_model_path:
                    raise RuntimeError(
                        f"formal MI hook model mismatch for {probe_kind}: "
                        f"expected={expected_model_path!r} observed={observed_model_path!r}"
                    )
    try:
        from mirca.probes.attention_probe import AttentionProbe
        from mirca.probes.logits_probe import LogitsEntropyProbe
        from mirca.probes.hidden_state_probe import HiddenStateProbe
        probes.register(AttentionProbe(hook_dir=_hook_dir, model_name=_model_name,
                                       config=_probe_config))
        probes.register(LogitsEntropyProbe(hook_dir=_hook_dir, model_name=_model_name,
                                            config=_probe_config))
        probes.register(HiddenStateProbe(hook_dir=_hook_dir, model_name=_model_name,
                                          config=_probe_config))
        probe_mode = (
            "audited frozen direct attention/hidden-state cache plus live logits"
            if require_real_mi_hooks and frozen_mi_cache
            else "required direct attention/hidden-state hooks"
            if require_real_mi_hooks
            else "non-formal development mode (fallbacks permitted)"
        )
        print(f"[INFO] Probes registered ({probe_mode})")
    except Exception as e:
        if require_real_mi_hooks:
            raise RuntimeError(f"formal MI probe registration failed: {e}") from e
        print(f"[WARN] Probe registration failed: {e}")

    sm = SkillManager(skills_dir=skills_dir)
    frozen_skill_retriever = None
    if skill_retrieval_top_k:
        if skill_retrieval_top_k not in (1, 3, 5, 7):
            raise ValueError("invalid k")
        try:
            from mirca.critical_agent.frozen_skill_retriever import (
                FrozenDiagnosticSkillRetriever,
            )
            from mirca.skills.embedding_service import make_embedding_service

            frozen_skill_retriever = FrozenDiagnosticSkillRetriever(
                sm.list_skills(), make_embedding_service(mock=False)
            )
        except Exception:
            if require_faiss_skills:
                raise
            print("[WARN] Frozen FAISS diagnostic-skill index unavailable")
    kb = MIKnowledgeBase(root_dir=PROJECT_ROOT / "knowledge_base")
    cm = ContrastiveMemory(memory_dir=memory_dir) if use_contrastive_memory else None

    if library_path:
        try:
            gep = GEPRuntime(library_path=library_path)
        except Exception:
            gep = None
    else:
        gep = None

    ca_llm_cfg = cfg.get("llm", {}).get("critical_agent",
                         cfg.get("llm", {}).get("act_agent", {}))
    ca_config = {
        "model": _strip_openai_provider(
            ca_llm_cfg.get("model", "Qwen3.6-35B-A3B")
        ),
        "base_url": ca_llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": ca_llm_cfg.get("api_key", "local-placeholder"),
        "max_tokens": int(ca_llm_cfg.get("max_tokens", 8192)),
    }
    judge_cfg = cfg.get("llm", {}).get("judge", ca_config)

    return CriticalAgent(
        config=ca_config,
        probe_registry=probes,
        skill_manager=sm,
        knowledge_base=kb,
        contrastive_memory=cm,
        judge_config=judge_cfg,
        log_dir=os.environ.get(
            "MIRCA_PHASE_LOG_DIR",
            "artifacts/logs/ca_rewind",
        ),
        gep_runtime=gep,
        enable_thinking=enable_thinking,
        frozen_skill_retriever=frozen_skill_retriever,
        skill_retrieval_top_k=skill_retrieval_top_k,
    )


def build_replay_engine(
    cfg: dict,
    rewind_temperature: float | None = None,
    act_max_iterations: int | None = None,
):
    from mirca.act_agent.replay_engine import StepLevelReplayEngine
    llm_cfg = cfg.get("llm", {}).get("act_agent", {})
    engine_cfg = {
        "model": llm_cfg.get("model", "Qwen3.6-35B-A3B"),
        "base_url": llm_cfg.get("base_url", "http://localhost:8000/v1"),
        "api_key": llm_cfg.get("api_key", "local-placeholder"),
        "max_tokens": llm_cfg.get("max_tokens", 4096),
        "max_iteration_per_run": int(
            act_max_iterations
            if act_max_iterations is not None
            else llm_cfg.get("act_max_iterations", 500)
        ),
        "obs_max_chars": llm_cfg.get("obs_max_chars", 4000),
        "obs_smart_truncate": llm_cfg.get("obs_smart_truncate", True),
        "temperature": llm_cfg.get("temperature", 1.0),
        "top_p": llm_cfg.get("top_p", 0.95),
        "top_k": llm_cfg.get("top_k"),
        "condenser_enabled": llm_cfg.get("condenser_enabled", True),
        "condenser_max_size": int(llm_cfg.get("condenser_max_size", 30)),
        "condenser_keep_first": int(llm_cfg.get("condenser_keep_first", 2)),
    }
    # E39: override temperature for rewind execution (default 0.7 → 0.3 for determinism)
    if rewind_temperature is not None:
        engine_cfg["temperature"] = rewind_temperature
    return StepLevelReplayEngine(engine_cfg, trajectory_dir="data/trajectories/rewind")


# ---------------------------------------------------------------------------
# Collect failed trajectories (no labels needed)
# ---------------------------------------------------------------------------

_SWEB_LITE_ORGS = {
    "astropy", "django", "flask", "matplotlib", "mwaskom", "pallets", "psf",
    "pydata", "pylint-dev", "pytest-dev", "scikit-learn", "scipy",
    "sphinx-doc", "sympy", "xarray",
}

def _is_swebench_task(task_id: str) -> bool:
    """True only for official SWE-bench-lite tasks: {org}__{repo}-{issue}.
    Rejects swemaster_swe_gym_*, sds_*, icpc_*, tau_airline_*, etc.
    """
    if "__" not in task_id:
        return False
    org = task_id.split("__")[0]
    return org in _SWEB_LITE_ORGS


def collect_failures(traj_dir: str, limit: int | None, start: int = 0,
                     seen_task_ids: set | None = None,
                     swebench_only: bool = False,
                     allowed_task_ids: set | None = None):
    """Load failed trajectories from traj_dir, skipping duplicates by task_id.

    start: skip the first N failure files (0-indexed) — use to continue from
           a previous partial run without re-processing the same trajectories.
    seen_task_ids: if provided, skip trajectories whose task_id is already in
                   this set (deduplication across multiple calls / result files).
    swebench_only: if True, only load trajectories whose task_id matches the
                   SWE-bench-lite pattern (contains '__').  Filters out sds_*,
                   ic_bash_*, icpc_*, tau_airline_*, etc.
    allowed_task_ids: if provided, only load trajectories whose task_id is in
                      this set (used with --task-file to restrict to a specific
                      task set).
    """
    from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
    all_failures = []
    for fp in sorted(Path(traj_dir).glob("*.jsonl")):
        try:
            meta, steps = TrajectoryRecorder.load(str(fp))
        except Exception:
            continue
        if meta.success or not steps:
            continue
        if swebench_only and not _is_swebench_task(meta.task_id):
            continue
        if allowed_task_ids is not None and meta.task_id not in allowed_task_ids:
            continue
        all_failures.append((fp, meta, steps))

    # Apply start offset (skip already-processed entries)
    all_failures = all_failures[start:]

    # Optionally deduplicate by task_id (keep first occurrence per task)
    if seen_task_ids is not None:
        deduped = []
        for item in all_failures:
            tid = item[1].task_id
            if tid not in seen_task_ids:
                seen_task_ids.add(tid)
                deduped.append(item)
        all_failures = deduped

    if limit:
        all_failures = all_failures[:limit]
    return all_failures


def validate_trajectory_repository(
    meta,
    steps: list,
    task_meta: dict | None,
    known_repository_names: set[str] | None = None,
) -> None:
    """Fail closed only for an explicit reference to another known repository.

    OpenHands may mount a repository directly at ``/workspace``.  Paths such
    as ``/workspace/data`` and ``/workspace/workspace_test.py`` therefore name
    files/directories inside the current repository, not repository roots.
    Treating every first path component as a repository produced false
    positives for SWE-Gym.  Cross-repository rejection is still strict when a
    path component matches a different repository in the frozen metadata.
    """
    if not task_meta:
        return
    repo = str(task_meta.get("repo") or "").strip().rstrip("/")
    expected = repo.rsplit("/", 1)[-1] if repo else ""
    if not expected:
        return
    chunks = [str(getattr(meta, "task_description", "") or "")]
    for step in steps:
        chunks.extend(
            [
                str(getattr(step, "action_content", "") or ""),
                str(getattr(step, "observation", "") or ""),
            ]
        )
    observed = set(re.findall(r"/workspace/([^/\s'\"]+)", "\n".join(chunks)))
    known = known_repository_names or set()
    explicit_other_repositories = (observed & known) - {expected}
    if explicit_other_repositories:
        raise ValueError(
            f"trajectory repository mismatch for {meta.task_id}: expected "
            f"/workspace/{expected}/, observed known repositories="
            f"{sorted(explicit_other_repositories)}"
        )


def upsert_result_row(path: Path, row: dict) -> None:
    """Atomically keep one latest row per task, including parallel lanes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        existing: list[dict] = []
        if path.exists():
            for line in path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(value, dict)
                    and value.get("task_id") != row.get("task_id")
                ):
                    existing.append(value)
        existing.append(row)
        temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            "".join(
                json.dumps(value, ensure_ascii=False) + "\n"
                for value in existing
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


_FEEDBACK_METHOD_ALIASES = {
    "agenttracer": {"agentracer_pair_v1"},
    "llm_judge": {"llm_judge", "llm_as_judge"},
    "adamast": {"adamast", "adamast_inspired", "adamast_inspired_recovery"},
    "adamast_inspired": {
        "adamast", "adamast_inspired", "adamast_inspired_recovery"
    },
}


def load_reusable_diagnoses(paths: list[str]) -> dict[str, dict]:
    """Load the latest complete diagnosis per task from immutable JSONL ledgers."""
    diagnoses: dict[str, dict] = {}
    for source in paths:
        path = Path(source).resolve()
        if not path.is_file():
            raise ValueError(f"diagnosis ledger does not exist: {path}")
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid diagnosis JSON at {path}:{line_number}: {exc}"
                ) from exc
            task_id = str(row.get("task_id") or "")
            rounds = row.get("rounds") or []
            if not task_id or not rounds or not isinstance(rounds[0], dict):
                continue
            feedback = str(rounds[0].get("ca_feedback") or "").strip()
            initial_error_step_id = str(
                rounds[0].get("error_step_id") or row.get("error_step_id") or ""
            ).strip()
            if not (
                initial_error_step_id
                and isinstance(row.get("error_step_index"), int)
                and str(row.get("locate_reason") or "").strip()
                and feedback
            ):
                continue
            copied = dict(row)
            # Top-level fields may point at a later re-diagnosed recovery
            # trajectory. Replay repair always reuses round-1 diagnosis over
            # the immutable original Act trajectory.
            copied["error_step_id"] = initial_error_step_id
            diagnosis_match = re.search(
                r"Diagnosis:\s*(.*?)\nCorrective guidance:",
                feedback,
                flags=re.DOTALL,
            )
            if row.get("feedback_method") == "agentracer_pair_v1":
                if task_id in diagnoses or row.get("error_step_id")!=initial_error_step_id:
                    raise ValueError("ambiguous AgenTracer first round")
            elif diagnosis_match:
                copied["locate_reason"] = diagnosis_match.group(1).strip()
            copied["_diagnostic_source"] = str(path)
            if task_id in diagnoses and diagnoses[task_id].get("feedback_method")=="agentracer_pair_v1":
                raise ValueError("ambiguous AgenTracer ledger")
            diagnoses[task_id] = copied
    return diagnoses


def validate_reusable_diagnosis(
    row: dict,
    *,
    task_id: str,
    trajectory_id: str,
    steps: list,
    requested_method: str,
) -> None:
    """Fail closed before replay if a cached diagnosis belongs to another arm."""
    if str(row.get("task_id") or "") != task_id:
        raise ValueError(f"cached diagnosis task mismatch for {task_id}")
    cached_trajectory = str(row.get("trajectory_id") or "")
    if cached_trajectory and cached_trajectory != trajectory_id:
        raise ValueError(
            f"cached diagnosis trajectory mismatch for {task_id}: "
            f"cached={cached_trajectory}, frozen={trajectory_id}"
        )
    method = str(row.get("feedback_method") or "").lower().replace("-", "_")
    allowed = _FEEDBACK_METHOD_ALIASES.get(requested_method, {requested_method})
    if method not in allowed:
        raise ValueError(
            f"cached diagnosis method mismatch for {task_id}: {method!r} not in {sorted(allowed)}"
        )
    target = next(
        (step for step in steps if str(step.step_id) == str(row.get("error_step_id"))),
        None,
    )
    if target is None:
        raise ValueError(f"cached rewind step is absent from frozen trajectory: {task_id}")
    row["error_step_index"] = int(target.step_index)


# ---------------------------------------------------------------------------
# Core: process one trajectory
# ---------------------------------------------------------------------------

def process_one(
    traj_path: Path,
    meta,
    steps: list,
    ca,
    locator,
    replay_engine,
    dry_run: bool,
    max_rounds: int,
    output_root: Path,
    task_meta: dict | None,
    no_mi: bool = False,
    no_skill_evol: bool = False,
    freeze_skills: bool = False,
    stepwise_principle_injector=None,
    feedback_provider=None,
    cached_diagnosis: dict | None = None,
    no_rediagnose: bool = False,
    training_mode: bool = False,
    ground_truth_solution: str | None = None,
    ground_truth_prior_result_sha256: str = "",
    ground_truth_source: str = "swebench_reference_solution_patch_train_only",
    validation_protocol: str = WORKSPACE_VALIDATION_PROTOCOL,
    method_contract: str | None = None,
    localization_artifact_root: Path | None = None,
    frozen_localization_diagnosis: dict | None = None,
    mi_calibration: dict | None = None,
    skill_min_similarity: float | None = MAIN_CUTOFF,
) -> RewindLoopResult:
    """
    Full CA→Rewind→Re-execute pipeline for one failed trajectory.

    Phase 1: Locator (DirectLLM/TracerV2/MultiCandidate) → error_step_id
    Phase 2: CriticalAgent MI analysis → mechanistic feedback
             (skipped when no_mi=True; direct reason→feedback used instead)
    Phase 3: StepLevelReplayEngine rewind + context injection + re-execute
    """
    t0 = time.time()
    task_id = meta.task_id
    traj_id = meta.trajectory_id

    result = RewindLoopResult(
        trajectory_id=traj_id,
        task_id=task_id,
        error_step_id="",
        error_step_index=-1,
        locate_reason="",
        feedback_method=getattr(feedback_provider, "name", "mirca_ca"),
        feedback_model=getattr(feedback_provider, "model", ""),
        diagnostic_reused=cached_diagnosis is not None,
        diagnostic_source=str(
            (cached_diagnosis or {}).get("_diagnostic_source") or ""
        ),
        ground_truth_assisted=ground_truth_solution is not None,
        ground_truth_source=(
            ground_truth_source
            if ground_truth_solution is not None else ""
        ),
        ground_truth_sha256=(
            hashlib.sha256(ground_truth_solution.encode("utf-8")).hexdigest()
            if ground_truth_solution is not None else ""
        ),
        ground_truth_prior_result_sha256=ground_truth_prior_result_sha256,
        act_max_iterations=int(
            getattr(replay_engine, "config", {}).get(
                "max_iteration_per_run", 500
            )
        ),
        validation_protocol=validation_protocol,
        method_id=method_contract or "",
        localization_reused=frozen_localization_diagnosis is not None,
        localization_source=str(
            (frozen_localization_diagnosis or {}).get("_diagnostic_source") or ""
        ),
    )

    # --- Phase 1 (+2): Locate error step ---
    try:
        if cached_diagnosis is not None:
            rounds = cached_diagnosis.get("rounds") or []
            baseline_attr = type("CachedFeedbackAttribution", (), {
                "error_step_id": str(cached_diagnosis["error_step_id"]),
                "error_step_index": int(cached_diagnosis["error_step_index"]),
                "reason": str(cached_diagnosis["locate_reason"]),
                "feedback": str(rounds[0]["ca_feedback"]),
            })()
            result.feedback_method = str(
                cached_diagnosis.get("feedback_method") or result.feedback_method
            )
            result.feedback_model = str(
                cached_diagnosis.get("feedback_model") or result.feedback_model
            )
            result.error_step_id = baseline_attr.error_step_id
            result.error_step_index = baseline_attr.error_step_index
            result.locate_reason = baseline_attr.reason
            result.error_type = str(cached_diagnosis.get("error_type") or "other")
            if result.feedback_method == "agentracer_pair_v1":
                for key in ("agentracer_identity","attribution_input_sha256","locator_raw_output"):
                    setattr(result,key,cached_diagnosis[key])
            result.candidates_info = ""
        elif feedback_provider is not None:
            baseline_attr = feedback_provider.analyze(meta, steps)
            if result.feedback_method == "agentracer_pair_v1":
                from mirca.error_locator.agentracer import digest
                result.agentracer_identity = feedback_provider.identity
                result.attribution_input_sha256 = digest(meta,steps)
                result.locator_raw_output = baseline_attr.raw_output
            result.error_step_id = baseline_attr.error_step_id
            result.error_step_index = baseline_attr.error_step_index
            result.locate_reason = baseline_attr.reason
            result.error_type = "other"
            result.candidates_info = ""
        else:
            localization = None
            new_l1_contract = method_contract in NEW_L1_LOCATORS
            if new_l1_contract:
                from mirca.evaluation.localized_redo import (
                    FrozenLocalizationResult,
                    assert_reused_pure_localization,
                    freeze_localization,
                    load_frozen_localization,
                    persist_frozen_localization,
                )

                if localization_artifact_root is None:
                    raise RuntimeError("new L1 requires immutable localization storage")
                if frozen_localization_diagnosis is None:
                    raise RuntimeError(
                        "new L1 requires this case's frozen pure-method localization; "
                        "calling a new locator is forbidden"
                    )
                backend = FORMAL_METHODS[method_contract].locator_backend
                if backend == "agenttracer":
                    result.agentracer_identity=frozen_localization_diagnosis.get("agentracer_identity",{})
                    result.attribution_input_sha256=frozen_localization_diagnosis.get("attribution_input_sha256","")
                    result.locator_raw_output=frozen_localization_diagnosis.get("locator_raw_output","")
                trajectory_payload = [{
                    "step_id": step.step_id,
                    "step_index": step.step_index,
                    "action_type": step.action_type,
                    "action_content": step.action_content,
                    "observation": step.observation,
                } for step in steps]
                localization_path = localization_artifact_root / f"{task_id}.json"
                if localization_path.is_file():
                    localization = load_frozen_localization(
                        localization_path,
                        locator_backend=backend,
                        trajectory_payload=trajectory_payload,
                    )
                else:
                    if frozen_localization_diagnosis is not None:
                        rounds = frozen_localization_diagnosis.get("rounds") or []
                        locator_feedback = str(
                            (rounds[0] if rounds else {}).get("ca_feedback")
                            or frozen_localization_diagnosis.get("locate_reason")
                            or ""
                        )
                        immutable_raw = json.dumps(
                            {
                                "source": frozen_localization_diagnosis.get(
                                    "_diagnostic_source", ""
                                ),
                                "task_id": frozen_localization_diagnosis.get("task_id"),
                                "trajectory_id": frozen_localization_diagnosis.get(
                                    "trajectory_id"
                                ),
                                "feedback_method": frozen_localization_diagnosis.get(
                                    "feedback_method"
                                ),
                                "error_step_id": frozen_localization_diagnosis.get(
                                    "error_step_id"
                                ),
                                "error_step_index": frozen_localization_diagnosis.get(
                                    "error_step_index"
                                ),
                                "error_type": frozen_localization_diagnosis.get(
                                    "error_type", "other"
                                ),
                                "locate_reason": frozen_localization_diagnosis.get(
                                    "locate_reason"
                                ),
                                **({
                                    "provider_raw_output": frozen_localization_diagnosis.get(
                                        "locator_raw_output", ""
                                    ),
                                } if backend in {"adamast","agenttracer"} else {}),
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        attr = type("ReusedPureMethodLocalization", (), {
                            "error_step_id": str(
                                frozen_localization_diagnosis["error_step_id"]
                            ),
                            "error_step_index": int(
                                frozen_localization_diagnosis["error_step_index"]
                            ),
                            "reason": str(
                                frozen_localization_diagnosis["locate_reason"]
                            ),
                            "error_type": str(
                                frozen_localization_diagnosis.get("error_type") or "other"
                            ),
                            "feedback": locator_feedback,
                            "recommendation": "",
                            "raw_output": immutable_raw,
                            "confidence": frozen_localization_diagnosis.get(
                                "locator_confidence"
                            ),
                            "abstained": False,
                        })()
                    else:
                        attr = _call_llm_with_retry(
                            "error localization",
                            lambda: locator.locate(
                                meta,
                                steps,
                                ground_truth_solution=ground_truth_solution,
                            ) if ground_truth_solution is not None else locator.locate(meta, steps),
                        )
                    localization = freeze_localization(
                        locator_backend=backend,
                        attribution=attr,
                        trajectory_payload=trajectory_payload,
                        locator_feedback=(
                            getattr(attr, "feedback", "")
                            or getattr(attr, "recommendation", "")
                            or attr.reason
                        ),
                        window_start_step=(steps[0].step_index if steps else None),
                        window_end_step=(steps[-1].step_index if steps else None),
                    )
                    persist_frozen_localization(localization_path, localization)
                if frozen_localization_diagnosis is not None:
                    assert_reused_pure_localization(
                        localization, frozen_localization_diagnosis
                    )
                attr = type("FrozenExternalAttribution", (), {
                    "error_step_id": localization.error_step_id,
                    "error_step_index": localization.error_step,
                    "reason": localization.error_reason,
                    "error_type": localization.error_type,
                    "candidates_info": "",
                    "feedback": localization.locator_feedback,
                    "recommendation": "",
                    "raw_output": localization.locator_raw_output,
                    "confidence": localization.confidence,
                    "abstained": localization.abstained,
                })()
            else:
                attr = _call_llm_with_retry(
                    "error localization",
                    lambda: locator.locate(
                        meta,
                        steps,
                        ground_truth_solution=ground_truth_solution,
                    ) if ground_truth_solution is not None else locator.locate(meta, steps),
                )
            result.error_step_id = attr.error_step_id
            result.error_step_index = attr.error_step_index
            result.locate_reason = attr.reason
            result.error_type = getattr(attr, "error_type", "other") or "other"
            result.candidates_info = getattr(attr, "candidates_info", "")
            if new_l1_contract:
                result.localization_result = asdict(localization)
                result.localization_immutable_digest = localization.immutable_digest
                if localization.abstained:
                    result.final_failure_reason = "locator_abstain"
                    result.elapsed_total_s = time.time() - t0
                    return result
        if result.candidates_info:
            print(f"     Phase1 candidates: {result.candidates_info}")
    except Exception as e:
        result.ca_analysis_failed = True
        result.error = f"Locator failed: {e}"
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Phase 2: CA mechanistic analysis (or direct feedback for --no-mi baseline) ---
    analysis = None
    _current_probe_results: dict | None = None
    frozen_redo_evidence = None
    all_candidates = (
        []
        if cached_diagnosis is not None or feedback_provider is not None
        else getattr(attr, "all_candidates", [])
    )

    if cached_diagnosis is not None or feedback_provider is not None:
        feedback = baseline_attr.feedback
    elif no_mi:
        # L1 deliberately disables MI analysis, but still consumes the single
        # frozen feedback-summary skill learned on the train split.
        _fb_skill = _get_feedback_skill_content(ca, error_type=result.error_type)
        feedback = generate_no_mi_feedback(
            error_step_index=result.error_step_index,
            reason=result.locate_reason,
            error_type=result.error_type,
            task_description=meta.task_description,
            feedback_skill_content=_fb_skill or "",
        )
    else:
        try:
            if method_contract in NEW_L1_LOCATORS:
                if all_candidates:
                    raise AssertionError("new L1 cannot receive MIRCA candidate lists")
                localization_step_id = result.error_step_id
                localization_step_index = result.error_step_index
                analysis = _call_llm_with_retry(
                    "frozen-location MI/skills analysis",
                    lambda: ca.analyze_frozen_location(
                        trajectory_path=str(traj_path),
                        error_step_id=localization_step_id,
                        error_step_index=localization_step_index,
                        locator_reason=result.locate_reason,
                        error_type=result.error_type,
                        skill_min_similarity=skill_min_similarity,
                        mi_calibration=mi_calibration,
                    ),
                )
                if analysis.error_step_id != localization_step_id:
                    raise AssertionError("CriticalAgent changed frozen locator step")
            elif all_candidates:
                # Multi-candidate MI analysis: CA selects the most fundamental error
                # by running MI analysis on each candidate with the appropriate MI doc.
                # This is the correct use of MI doc library: error_type is from Phase-1
                # (not inferred from "other"), so MI doc selection is accurate.
                print(f"     Multi-candidate MI: analyzing {len(all_candidates)} candidates")
                analysis = _call_llm_with_retry(
                    "CA candidate analysis",
                    lambda: ca.analyze_candidates(
                        trajectory_path=str(traj_path),
                        candidates=all_candidates,
                    ),
                )
                if training_mode:
                    # Multi-candidate selection is a read-only diagnostic pass
                    # and returns the transport marker MULTI_CANDIDATE.  Run
                    # the existing supervised evolution transaction on the
                    # selected step/type so the same-model judge can propose a
                    # real NOPE/UPDATE/ADD action.  Persistence still occurs
                    # only after the official rewind validation succeeds.
                    selected = analysis
                    analysis = _call_llm_with_retry(
                        "CA selected-candidate training proposal",
                        lambda: ca.evolve(
                            trajectory_path=str(traj_path),
                            error_step_id=selected.error_step_id,
                            ground_truth_error_type=(
                                selected.predicted_error_type
                                or result.error_type
                                or "other"
                            ),
                        ),
                    )
                    analysis.tracer_mistake_reason = selected.tracer_mistake_reason
                    analysis.retrieved_skill_ids = list(selected.retrieved_skill_ids)
                    analysis.retrieved_skill_scores = list(selected.retrieved_skill_scores)
                    analysis.mi_doc_ids = list(selected.mi_doc_ids)
                    analysis.candidate_analyses = list(selected.candidate_analyses)
            else:
                # Single candidate: evaluate the locator prediction read-only.
                # evolve() is training-only and would leak held-out test cases
                # into the frozen/zero-skill library.
                analysis = _call_llm_with_retry(
                    "CA analysis",
                    lambda: ca.analyze_at_step(
                        trajectory_path=str(traj_path),
                        error_step_id=result.error_step_id,
                        locator_reason=result.locate_reason,
                        error_type=result.error_type,
                        training_research=training_mode,
                    ),
                )
            # Sync result fields with CA's final selection
            if analysis:
                result.analysis_proposal = asdict(analysis)
                if method_contract not in NEW_L1_LOCATORS:
                    result.error_step_id = analysis.error_step_id
                if analysis.predicted_error_type:
                    result.predicted_error_type = analysis.predicted_error_type
                result.retrieved_skill_ids = list(analysis.retrieved_skill_ids)
                result.retrieved_skill_scores = list(analysis.retrieved_skill_scores)
                result.mi_doc_ids = list(analysis.mi_doc_ids)
                result.candidate_analyses = list(analysis.candidate_analyses)
        except Exception as e:
            result.ca_analysis_failed = True
            result.error = f"CA analysis failed: {e}"
            if "MI_INFRASTRUCTURE:" in str(e):
                result.final_failure_reason = "infrastructure"
            result.elapsed_total_s = time.time() - t0
            return result

        # T4: capture probe_results for writing into RewindRoundResult
        _current_probe_results = (
            analysis.probe_results if analysis and hasattr(analysis, "probe_results") else None
        )

        # Load evolved feedback principles (per-error-type, task-agnostic)
        mode = getattr(ca, "evidence_mode", "full")
        include_summary=(not no_skill_evol and mode in ("full","skills-only") and
                         (method_contract not in NEW_L1_LOCATORS or bool(analysis.retrieved_skill_ids)))
        _fb_skill = _get_feedback_skill_content(ca, error_type=result.error_type) if include_summary else None
        # freeze_skills: read skill lib (injected above) but skip writes — Phase B eval mode
        try:
            generated_guidance = "monitor" if mode=="monitor" or getattr(ca,"source_ablation",None) else _call_llm_with_retry(
                "CA feedback generation",
                lambda: ca.generate_act_feedback(
                    str(traj_path), analysis,
                    feedback_skill_content=_fb_skill,
                ),
            )
            if method_contract in NEW_L1_LOCATORS:
                from mirca.evaluation.localized_redo import (
                    FrozenLocalizationResult,
                    RedoEvidence,
                    SkillMatch,
                    compose_redo_feedback,
                )

                localization = FrozenLocalizationResult(**result.localization_result)
                probe_values = dict(analysis.probe_results or {})
                probe_ran = bool(probe_values) and all(
                    not bool((metrics or {}).get("_mock") or (metrics or {}).get("_approx"))
                    for metrics in probe_values.values()
                    if isinstance(metrics, dict)
                )
                skills = tuple(
                    SkillMatch(
                        skill_id=skill_id,
                        similarity=float(
                            analysis.retrieved_skill_scores[index]
                            if index < len(analysis.retrieved_skill_scores) else 0.0
                        ),
                        applicability="cosine rank, check prerequisites before use",
                        guidance=(
                            analysis.retrieved_skill_guidance[index]
                            if index < len(analysis.retrieved_skill_guidance) else ""
                        ),
                        entity_types=tuple(
                            analysis.retrieved_skill_entity_types[index]
                            if index < len(analysis.retrieved_skill_entity_types) else []
                        ),
                    )
                    for index, skill_id in enumerate(analysis.retrieved_skill_ids)
                )
                evidence = RedoEvidence(
                    mi_probe_ran=probe_ran,
                    mi_doc_ids=tuple(analysis.mi_doc_ids),
                    mi_raw_values=probe_values,
                    mi_interpretation=analysis.mechanism_explanation,
                    skill_retrieval_ran=analysis.skill_retrieval_ran,
                    skills=skills,
                    no_skill_match=(
                        analysis.skill_retrieval_ran and not analysis.retrieved_skill_ids
                    ),
                    entity_type_check_passed=analysis.entity_type_check_passed,
                    skill_query=analysis.skill_query,
                    execution_phase=analysis.execution_phase,
                    mi_calibration=analysis.mi_calibration,
                    skill_min_similarity=analysis.skill_min_similarity,
                )
                result.redo_evidence_audit = {**evidence.to_audit_dict(), "arm":mode,
                    "training_example":getattr(analysis,"training_example",""),
                    "source_ablation":getattr(analysis,"source_evidence",{}),
                    "diagnosis_seconds":time.time()-t0}
                frozen_redo_evidence = evidence
                if getattr(ca,"source_ablation",None):
                    from mirca.evaluation.source_ablation import case_feedback
                    feedback=case_feedback(localization,evidence,analysis.source_evidence)
                else:
                    feedback = compose_redo_feedback(
                        localization, evidence, next_actions=generated_guidance, mode=mode
                    )
            else:
                feedback = generated_guidance
        except Exception as e:
            result.error = f"Feedback generation failed: {e}"
            result.elapsed_total_s = time.time() - t0
            return result

    result.act_feedback_chars = len(feedback)

    if dry_run:
        result.rounds.append(RewindRoundResult(
            round_num=1,
            error_step_id=result.error_step_id,
            ca_feedback=feedback,
            rewind_success=False,
            new_trajectory_path="(dry-run)",
        ))
        result.elapsed_total_s = time.time() - t0
        return result

    # --- Phase 3: Rewind + Re-execute loop ---
    _repo = (task_meta or {}).get("repo", "")
    _commit = (task_meta or {}).get("base_commit", "")
    _ftp = (task_meta or {}).get("FAIL_TO_PASS") or (task_meta or {}).get("fail_to_pass")
    if isinstance(_ftp, str):
        _ftp = json.loads(_ftp)
    fail_to_pass = list(_ftp) if _ftp else None
    _ptp = (task_meta or {}).get("PASS_TO_PASS") or (task_meta or {}).get("pass_to_pass")
    if isinstance(_ptp, str):
        _ptp = json.loads(_ptp)
    pass_to_pass = list(_ptp) if _ptp else None
    test_patch = (task_meta or {}).get("test_patch") or None

    if not fail_to_pass or not _repo or not _commit or (os.environ.get("MIRCA_FORMAL_SWE") and (
            not test_patch or not task_meta.get("version") or
            not any(task_meta.get(key) is not None for key in ("PASS_TO_PASS","pass_to_pass")))):
        result.error = "Infrastructure: incomplete SWE-bench task or official TestSpec metadata"
        result.final_failure_reason = "infrastructure"
        return result
    current_feedback = feedback
    earlier_prefix=[]
    current_traj_path = Path(traj_path)
    current_error_step_id = result.error_step_id
    last_pytest_output: str = ""
    any_candidate_patch = False

    for round_num in range(1, max_rounds + 1):
        t_round = time.time()
        output_traj_dir = output_root / traj_id[:8] / f"round{round_num}"
        output_traj_dir.mkdir(parents=True, exist_ok=True)

        # Step 3a: prepare fresh workspace (= git reset equivalent)
        try:
            workspace = prepare_workspace(
                repo=_repo, base_commit=_commit,
                task_unique_id=f"{task_id}_rewind_r{round_num}",
                instance_id=task_id,
            )
        except Exception as e:
            result.rounds.append(RewindRoundResult(
                round_num=round_num,
                error_step_id=result.error_step_id,
                ca_feedback=current_feedback,
                rewind_success=False,
                new_trajectory_path="",
                reflection_reason="infrastructure",
                reflection_explanation=f"Workspace preparation failed: {e}",
                elapsed_s=time.time() - t_round,
            ))
            result.final_failure_reason = "infrastructure"
            break

        # Step 3b: replay_until — extract prefix steps before error step
        try:
            sandbox_state = replay_engine.replay_until(
                trajectory_path=str(current_traj_path),
                step_id=current_error_step_id,
                workspace=None,  # no snapshot needed — fresh workspace used instead
            )
        except ValueError as e:
            # error_step_id not found in trajectory (rare edge case)
            result.ca_analysis_failed = True
            result.error = f"replay_until failed: {e}"
            result.elapsed_total_s = time.time() - t0
            return result

        # Step 3c: inject_and_continue — OpenHands context injection
        # continuation_msg = prefix summary + CA mechanistic explanation
        # workspace_override = fresh worktree at base_commit
        try:
            from mirca.act_agent.instance_tools import instance_tools
            sandbox_state.prefix_steps = earlier_prefix + list(sandbox_state.prefix_steps)
            with instance_tools(task_id,_commit,workspace,output_traj_dir/"instance.jsonl",sandbox_state.prefix_steps) as box:
                task_result = replay_engine.inject_and_continue(
                    state=sandbox_state,
                    intervention=current_feedback,
                    output_dir=str(output_traj_dir),
                    workspace_override=workspace,
                    skill_step_injector=stepwise_principle_injector,
                )
                if task_result.error is None:
                    box.record_final_diff(task_result.final_patch)
            new_traj_path = task_result.trajectory_path
            candidate_patch = str(task_result.final_patch or "")
            any_candidate_patch = any_candidate_patch or bool(candidate_patch.strip())
            _stepwise_count = (
                stepwise_principle_injector.injection_count
                if stepwise_principle_injector is not None
                and hasattr(stepwise_principle_injector, "injection_count")
                else 0
            )
            _stepwise_names = (
                list(stepwise_principle_injector.injected_names)
                if stepwise_principle_injector is not None
                and hasattr(stepwise_principle_injector, "injected_names")
                else []
            )
            if task_result.error:
                failure_kind = _execution_failure_kind(task_result.error)
                result.rounds.append(RewindRoundResult(
                    round_num=round_num,
                    error_step_id=result.error_step_id,
                    ca_feedback=current_feedback,
                    rewind_success=False,
                    new_trajectory_path=new_traj_path,
                    reflection_reason=failure_kind,
                    reflection_explanation=f"inject_and_continue failed: {task_result.error}",
                    elapsed_s=time.time() - t_round,
                    stepwise_principle_injections=_stepwise_count,
                    stepwise_principles=_stepwise_names,
                ))
                result.final_failure_reason = failure_kind
                break
            # For SWE-bench, never accept the agent's self-declared success.
            # Apply the benchmark test patch and require FAIL_TO_PASS (plus a
            # PASS_TO_PASS regression sample) to pass.  The official Docker
            # evaluator remains the final paper-result authority.
            if fail_to_pass and not candidate_patch.strip():
                # An official SWE-bench recovery must change the fresh rewind
                # worktree. This blocks stale-overlay and stale-/workspace false
                # positives before the host smoke tests run.
                rewind_success = False
                last_pytest_output = "NO_PATCH: fresh rewind worktree is unchanged"
            elif fail_to_pass:
                rewind_success, last_pytest_output, validation_infra = (
                    validate_patch_in_instance_image(
                        task_id,
                        candidate_patch,
                        test_patch,
                        fail_to_pass,
                        pass_to_pass,
                        task_meta,
                    )
                )
                if validation_infra:
                    result.rounds.append(RewindRoundResult(
                        round_num=round_num,
                        error_step_id=result.error_step_id,
                        ca_feedback=current_feedback,
                        rewind_success=False,
                        new_trajectory_path=new_traj_path,
                        reflection_reason="infrastructure",
                        reflection_explanation=last_pytest_output,
                        elapsed_s=time.time() - t_round,
                        stepwise_principle_injections=_stepwise_count,
                        stepwise_principles=_stepwise_names,
                    ))
                    result.final_failure_reason = "infrastructure"
                    break
            else:
                raise RuntimeError("Infrastructure: missing SWE-bench evaluation metadata")
        except Exception as e:
            tb = traceback.format_exc()
            failure_kind = _execution_failure_kind(str(e))
            result.rounds.append(RewindRoundResult(
                round_num=round_num,
                error_step_id=result.error_step_id,
                ca_feedback=current_feedback,
                rewind_success=False,
                new_trajectory_path="",
                reflection_reason=failure_kind,
                reflection_explanation=f"inject_and_continue failed: {e}\n{tb}",
                elapsed_s=time.time() - t_round,
            ))
            result.final_failure_reason = failure_kind
            break
        finally:
            cleanup_workspace(workspace)

        if rewind_success:
            recovery_path = Path(new_traj_path)
            recovery_trajectory_sha256 = _sha256_file(recovery_path)
            source_case = {
                "schema_version": 1,
                "task_id": task_id,
                "trajectory_id": result.trajectory_id,
                "source_trajectory_path": str(recovery_path),
                "source_trajectory_sha256": recovery_trajectory_sha256,
                "training_event": "official_ca_recovery",
                "split_role":"train",
                "ground_truth_assisted":result.ground_truth_assisted,
                "recovery_round": round_num,
                "validation_protocol": result.validation_protocol,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            result.rounds.append(RewindRoundResult(
                round_num=round_num,
                error_step_id=result.error_step_id,
                ca_feedback=current_feedback,
                rewind_success=True,
                new_trajectory_path=new_traj_path,
                elapsed_s=time.time() - t_round,
                probe_results=_current_probe_results,
                stepwise_principle_injections=_stepwise_count,
                stepwise_principles=_stepwise_names,
            ))
            result.final_success = True
            result.final_failure_reason = None  # clear intermediate round reason on success
            if feedback_provider is None and analysis is not None:
                result.successful_guidance = {
                    "diagnosis":result.locate_reason,
                    "mechanism":analysis.mechanism_explanation,
                    "correction":current_feedback.rsplit("4. Redo and verification [PRESERVE]",1)[-1].strip(),
                    "round":round_num,
                }
            # Layer 1-3 skill evolution: distill → categorize → delta-aggregate
            if training_mode and feedback_provider is None and not (no_skill_evol or freeze_skills):
                try:
                    if training_mode and analysis is not None:
                        ca.commit_training_outcome(
                            analysis,
                            recovered=True,
                            observation=last_pytest_output,
                            source_case=source_case,
                        )
                    _save_feedback_skill(
                        ca, current_feedback,
                        error_type=result.predicted_error_type or result.error_type,
                        task_id=task_id,
                        round_num=round_num, source_case=source_case,
                    )
                except Exception as exc:
                    result.training_write_error=str(exc)

            # Only supervised training may persist successful trajectories.
            # Test-time recovery must remain read-only across cases; otherwise
            # later test cases would observe earlier test trajectories.
            if training_mode and feedback_provider is None:
                try:
                    if ca.memory is not None:
                        probe_states = {}
                        if analysis is not None and analysis.probe_results:
                            probe_states[result.error_step_id] = analysis.probe_results
                        ca.memory.add_trajectory(
                            trajectory_path=new_traj_path,
                            internal_states=probe_states,
                            success=True,
                            provenance={
                                "schema_version": 1,
                                "split_role": "train",
                                "branch": "ca_recovered",
                                "task_id": task_id,
                                "source_trajectory_path": str(new_traj_path),
                                "source_trajectory_sha256": recovery_trajectory_sha256,
                                "original_trajectory_id": result.trajectory_id,
                                "error_step_id": result.error_step_id,
                                "recovery_round": round_num,
                                "validation_protocol": result.validation_protocol,
                                "recorded_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                except Exception as exc:
                    result.training_write_error+=f" Memory write failed: {exc}"
            break

        # Still failed — reflect
        reflection: dict = {}
        if round_num < max_rounds and feedback_provider is None and getattr(ca,"evidence_mode","full")!="monitor" and not getattr(ca,"source_ablation",None):
            try:
                reflection = _call_llm_with_retry(
                    "CA failure reflection",
                    lambda: ca.reflect_on_failure(
                        task_description=meta.task_description,
                        ca_feedback=current_feedback,
                        new_trajectory_path=new_traj_path,
                    ),
                )
            except Exception as exc:
                # A serving outage is infrastructure, not evidence that the Act
                # model lacks task capability. Keep the row retryable.
                if _is_transient_llm_error(exc):
                    result.ca_analysis_failed = True
                    result.error = f"CA reflection failed: {exc}"
                    result.final_failure_reason = "infrastructure"
                    result.elapsed_total_s = time.time() - t0
                    return result
                reflection = {"failure_reason": "capability",
                              "explanation": f"reflection error: {exc}",
                              "revised_guidance": None}

        result.rounds.append(RewindRoundResult(
            round_num=round_num,
            error_step_id=result.error_step_id,
            ca_feedback=current_feedback,
            rewind_success=False,
            new_trajectory_path=new_traj_path,
            reflection_reason=reflection.get("failure_reason"),
            reflection_explanation=(
                reflection.get("explanation")
                or (last_pytest_output if feedback_provider is not None else None)
            ),
            revised_guidance=reflection.get("revised_guidance"),
            elapsed_s=time.time() - t_round,
            probe_results=_current_probe_results,
            stepwise_principle_injections=_stepwise_count,
            stepwise_principles=_stepwise_names,
        ))
        failure_reason = reflection.get("failure_reason", "capability")
        result.final_failure_reason = failure_reason

        if feedback_provider is not None:
            if round_num >= max_rounds or not new_traj_path:
                break
            if no_rediagnose:
                # Replay-only repair: reuse the frozen trajectory, rewind step,
                # and diagnosis.  This deliberately makes no provider/LLM call.
                result.final_failure_reason = "feedback_retry"
                continue
            try:
                from mirca.act_agent.trajectory_recorder import TrajectoryRecorder
                retry_meta, retry_steps = TrajectoryRecorder.load(new_traj_path)
                retry_attr = feedback_provider.analyze(
                    retry_meta,
                    retry_steps,
                    previous_feedback=current_feedback,
                    test_failure_output="External validation failed.",
                )
                current_feedback = retry_attr.feedback
                earlier_prefix=list(sandbox_state.prefix_steps)
                current_traj_path = Path(new_traj_path)
                current_error_step_id = retry_attr.error_step_id
                result.error_step_id = retry_attr.error_step_id
                result.error_step_index = retry_attr.error_step_index
                result.locate_reason = retry_attr.reason
                result.final_failure_reason = "feedback_retry"
                continue
            except Exception as exc:
                result.final_failure_reason = "feedback_provider_error"
                result.error = f"{result.feedback_method} retry analysis failed: {exc}"
                break

        # §六 三轮反思逻辑：根据失败原因选择不同的恢复策略
        if method_contract in NEW_L1_LOCATORS and (mode=="monitor" or getattr(ca,"source_ablation",None)):
            continue
        if failure_reason == "capability" and method_contract not in NEW_L1_LOCATORS:
            # A no-op on a fresh SWE-bench rewind workspace is not sufficient
            # evidence of an irrecoverable capability failure.  Honour the
            # configured retry budget while keeping the frozen locator, MI and
            # skills evidence unchanged; only the bounded redo instructions
            # may be revised on the next round.  Non-empty failed patches keep
            # the established capability-stop behaviour.
            empty_swe_patch = bool(fail_to_pass) and not candidate_patch.strip()
            if empty_swe_patch and round_num < max_rounds:
                failure_reason = "feedback"
                result.final_failure_reason = "feedback_retry"
            else:
                break

        if no_mi:
            # no-mi 模式下无法重做 MI 分析，直接 break
            if not reflection.get("revised_guidance"):
                break
            current_feedback = generate_no_mi_feedback(
                error_step_index=result.error_step_index,
                reason=reflection.get("revised_guidance", result.locate_reason),
                error_type=result.error_type,
            )
        elif method_contract in NEW_L1_LOCATORS:
            # The paired new-L1 protocol freezes both the pure-method
            # localization and the post-location evidence. Later rounds may
            # replace only the bounded redo instructions; they must not call a
            # second locator, select another step, or inject the full audit text.
            if frozen_redo_evidence is None:
                raise AssertionError("new L1 lost its frozen redo evidence")
            revised_actions = str(reflection.get("revised_guidance") or "").strip()
            if not revised_actions:
                revised_actions = _call_llm_with_retry(
                    "CA bounded retry guidance",
                    lambda: ca.generate_act_feedback(
                        str(traj_path), analysis,
                        previous_attempts=[{
                            "feedback": current_feedback,
                            "reflection": reflection.get("explanation", ""),
                        }],
                        test_failure_output="External validation failed.",
                        feedback_skill_content=None,
                    ),
                )
            from mirca.evaluation.localized_redo import (
                FrozenLocalizationResult,
                compose_redo_feedback,
            )
            current_feedback = compose_redo_feedback(
                FrozenLocalizationResult(**result.localization_result),
                frozen_redo_evidence, mode=mode,
                next_actions=revised_actions,
            )
        elif failure_reason == "analysis":
            # 分析方向错（定位到错误步骤/原因不对）→ 重新运行 MI 分析
            try:
                analysis = _call_llm_with_retry(
                    "CA revised analysis",
                    lambda: ca.analyze_at_step(
                        trajectory_path=str(traj_path),
                        error_step_id=result.error_step_id,
                        locator_reason=(
                            reflection.get("revised_guidance")
                            or result.locate_reason
                        ),
                        error_type=result.error_type,
                        training_research=training_mode,
                    ),
                )
                if analysis and analysis.predicted_error_type:
                    result.predicted_error_type = analysis.predicted_error_type
                # T4: update probe_results for next round
                _current_probe_results = (
                    analysis.probe_results if analysis and hasattr(analysis, "probe_results") else None
                )
                current_feedback = _call_llm_with_retry(
                    "CA revised feedback generation",
                    lambda: ca.generate_act_feedback(
                        str(traj_path), analysis,
                        previous_attempts=[{
                            "feedback": current_feedback,
                            "reflection": reflection.get("explanation", ""),
                        }],
                        test_failure_output="External validation failed.",
                        feedback_skill_content=None if no_skill_evol else _get_feedback_skill_content(
                            ca, error_type=result.predicted_error_type or result.error_type),
                    ),
                )
            except Exception:
                break
        else:
            # failure_reason == "feedback"：分析正确但反馈细节不足
            if not reflection.get("revised_guidance") and round_num >= max_rounds - 1:
                result.final_failure_reason = "capability"
                break
            revised = reflection.get("revised_guidance", "")
            # Evolve skill with revised_guidance (Layer 1-3 pipeline)
            # Supervised training is transactional: a case that has not yet
            # recovered may use revised guidance for the next attempt, but it
            # must not mutate the persistent feedback-summary skill.  The
            # analysis and feedback skills are committed together only in the
            # rewind_success branch above.
            _fb_skill_updated = None if no_skill_evol else _get_feedback_skill_content(
                ca, error_type=result.predicted_error_type or result.error_type)  # freeze_skills: reads ok
            try:
                current_feedback = ca.generate_act_feedback(
                    str(traj_path), analysis,
                    previous_attempts=[{
                        "feedback": current_feedback,
                        "reflection": reflection.get("explanation", ""),
                        "revised_guidance": revised,
                    }],
                    test_failure_output="External validation failed.",
                    feedback_skill_content=_fb_skill_updated,
                )
            except Exception:
                break

    # A completed empty run is terminal. Track it separately from graded
    # patches and infrastructure errors. Resuming must not reset its budget.
    if (
        fail_to_pass
        and not result.final_success
        and not any_candidate_patch
        and result.final_failure_reason != "infrastructure"
        and not result.ca_analysis_failed
    ):
        result.final_failure_reason = "empty_patch"

    result.elapsed_total_s = time.time() - t0
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="E35/E36: CA→Rewind→Re-execute pipeline")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--traj-dir", default="data/trajectories/train")
    ap.add_argument("--skills-dir", default="data/critical_agent_skills")
    ap.add_argument("--evidence", choices=("full","llm-only","mi-only","skills-only","monitor"), default="full")
    ap.add_argument("--source-ablation",type=Path)
    ap.add_argument("--memory-dir", default="data/contrastive_memory")
    ap.add_argument("--library", default="data/skills/library_diverse.json")
    ap.add_argument("--principle-library", default=None,
                    help="Principle-level skill library JSON for step-wise replay injection.")
    ap.add_argument("--stepwise-principles", action="store_true", default=False,
                    help="Enable step-wise principle injection during CA Rewind replay.")
    ap.add_argument("--principle-top-k", type=int, default=1,
                    help="Max principle skills injected per step retrieval call.")
    ap.add_argument("--principle-threshold", type=float, default=None,
                    help="Minimum retrieval score for step-wise principle injection.")
    ap.add_argument("--principle-max-injections", type=int, default=4,
                    help="Max step-wise principle injections per rewind round.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0,
                    help="Skip the first N failure files (0-indexed). "
                         "Use to continue a partial run without re-processing. "
                         "Use the stored file offset.")
    ap.add_argument("--swebench-only", action="store_true", default=False,
                    help="Only process SWE-bench-lite trajectories (task_id contains '__'). "
                         "Excludes sds_*, ic_bash_*, icpc_*, tau_airline_* etc.")
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument(
        "--act-max-iterations", type=int, default=None,
        help=("Act Agent action budget per replay round; formal runs pass 500 "
              "explicitly to match the Act-only baseline."),
    )
    ap.add_argument("--dry-run", action="store_true",
                    help="Locate + CA analysis only, skip rewind re-execution")
    ap.add_argument("--no-thinking", dest="enable_thinking",
                    action="store_false", default=True)
    ap.add_argument("--locator",
                    choices=["direct_llm_v2", "agentracer", "tracerv2", "llm_judge", "multi_candidate",
                             "multi_candidate_mi", "adamast"],
                    default="direct_llm_v2",
                    help="Error localization method. "
                         "multi_candidate_mi: Phase-1 recalls 4-6 candidates with error_type, "
                         "CA runs MI analysis on each using the matching MI doc, "
                         "then selects the most fundamental error (legacy or training only).")
    ap.add_argument("--no-mi", action="store_true", default=False,
                    help="Skip MI probe analysis; use locator reason directly as feedback "
                         "(baseline experiment: E38 = tracerv2+no-mi)")
    ap.add_argument(
        "--method-contract",
        choices=[
            "formal_l1", "old_L1", *NEW_L1_LOCATORS,
            "analysis_direct_feedback_rewind",
            "analysis_mi_feedback_rewind",
            "analysis_memory_feedback_rewind",
        ],
        default=None,
        help="Canonical paper/analysis identity used to validate incompatible flags.",
    )
    ap.add_argument(
        "--skill-retrieval-top-k",
        type=int,
        default=0,
        help="FAISS cosine skill limit. Main L1 uses 3. Sensitivity accepts 1, 3, 5 or 7.",
    )
    ap.add_argument(
        "--require-faiss-skills",
        action="store_true",
        default=False,
        help="Fail closed if the frozen FAISS diagnostic-skill index cannot be built.",
    )
    ap.add_argument(
        "--feedback-baseline",
        choices=["agenttracer", "llm_judge", "adamast", "adamast_inspired"],
        default=None,
        help=(
            "Run a feedback-recovery comparison without CriticalAgent, MI probes, "
            "skills, or CA reflection. All baselines use the same replay engine."
        ),
    )
    ap.add_argument(
        "--adaptive-taxonomy",
        default=None,
        help="Frozen train-only taxonomy required by the AdaMAST recovery arm.",
    )
    ap.add_argument(
        "--reuse-diagnoses-from",
        action="append",
        default=[],
        help=(
            "Existing feedback results.jsonl whose task diagnoses must be reused. "
            "Repeat for multiple immutable ledgers. Missing/mismatched tasks fail "
            "before any provider call; diagnoses are never silently regenerated."
        ),
    )
    ap.add_argument(
        "--reuse-localizations-from",
        action="append",
        default=[],
        help=(
            "Pure AgentTracer/LLM-as-Judge diagnosis ledger used only as the "
            "immutable localization source for new L1. MI/skills still run "
            "after that step; the locator is never called or reselected."
        ),
    )
    ap.add_argument(
        "--mi-calibration",
        default=None,
        help=(
            "Frozen train/dev multi-signal calibration JSON used to turn full "
            "MI probes into the bounded Act-facing summary."
        ),
    )
    ap.add_argument(
        "--validate-localization-cache-only",
        action="store_true",
        default=False,
        help=(
            "Validate complete task/trajectory/step/method coverage for "
            "--reuse-localizations-from, then exit before constructing providers."
        ),
    )
    ap.add_argument(
        "--skill-min-similarity",
        type=float,
        default=MAIN_CUTOFF,
        help=(
            "Frozen cosine threshold for diagnostic skills. Retrieval below "
            "this value yields the explicit no_skill_match outcome."
        ),
    )
    ap.add_argument(
        "--no-rediagnose",
        action="store_true",
        default=False,
        help=(
            "Replay-only mode: after a failed recovery attempt, reuse the same "
            "frozen diagnosis and original trajectory for the next rewind round."
        ),
    )
    ap.add_argument(
        "--validate-diagnosis-cache-only",
        action="store_true",
        default=False,
        help="Validate complete cached-diagnosis coverage and exit before building a provider.",
    )
    ap.add_argument("--no-strong-locator", action="store_true", default=False,
                    help="Force multi_candidate_mi Phase-1 to use local error_locator config "
                         "instead of locator_strong (GPT-5.5). Used for A/B ablation.")
    ap.add_argument("--no-skill-evol", action="store_true", default=False,
                    help="Disable skill evolution (ablation: E54b = multi_candidate_mi + no skill evol)")
    ap.add_argument("--freeze-skills", action="store_true", default=False,
                    help="Read skill library but disable all writes (Phase B evaluation after warm-up: E57)")
    ap.add_argument(
        "--training-mode",
        action="store_true",
        default=False,
        help=(
            "Supervised skill induction: search the frozen MI paper library and "
            "commit analysis/feedback skills only after recovery succeeds."
        ),
    )
    ap.add_argument(
        "--ground-truth-assisted-training-retry",
        action="store_true",
        default=False,
        help=(
            "Training-only second pass. Reprocess only prior valid-but-unrecovered "
            "rows and expose the SWE-bench reference solution patch to the LLM "
            "multi-candidate locator. CA/MI/replay remain unchanged."
        ),
    )
    ap.add_argument(
        "--training-ids",
        default=None,
        help="Frozen training-ID file required by ground-truth-assisted retries.",
    )
    ap.add_argument(
        "--forbidden-test-ids",
        default=None,
        help="Frozen held-out test-ID file; any overlap fails before provider calls.",
    )
    ap.add_argument("--rewind-temperature", type=float, default=None,
                    help="Temperature for Act Agent during rewind re-execution. "
                         "E39: 0.3 (more deterministic); default=None (uses model default 0.7)")
    ap.add_argument("--exp-tag", type=str, default=None,
                    help="Override auto-generated experiment tag for output directory naming.")
    ap.add_argument(
        "--evaluation-root",
        default="data/evaluation",
        help="Parent directory for timestamped result folders.",
    )
    ap.add_argument(
        "--rewind-root",
        default="data/trajectories/rewind",
        help="Parent directory for timestamped rewind trajectories.",
    )
    ap.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Exact, stable result directory. When set, results.jsonl is appended "
            "in place and automatically used as the resume ledger."
        ),
    )
    ap.add_argument(
        "--rewind-output-dir",
        default=None,
        help="Exact, stable directory for rewind trajectories.",
    )
    ap.add_argument("--resume-results", type=str, default=None,
                    help="Path to an existing results.jsonl to resume from. "
                         "task_ids already in that file are skipped (deduplication). "
                         "Use to continue a partial run without re-processing done tasks.")
    ap.add_argument("--task-file", type=str, default=None,
                    help="JSON file with list of task IDs to process (e.g. data/e57a_train_tasks.json). "
                         "Only trajectories whose task_id appears in this list are loaded. "
                         "Overrides --limit/--start for task selection.")
    ap.add_argument(
        "--task-metadata",
        action="append",
        default=[],
        help=(
            "Additional JSON task metadata list/object. This supports frozen "
            "non-SWE training adapters without changing the built-in SWE metadata."
        ),
    )
    ap.add_argument(
        "--ground-truth-field",
        default="patch",
        help="Task-metadata field exposed only during the supervised retry pass.",
    )
    ap.add_argument(
        "--ground-truth-source",
        default="swebench_reference_solution_patch_train_only",
        help="Auditable provenance label stored for supervised ground truth.",
    )
    ap.add_argument(
        "--validation-protocol",
        default=WORKSPACE_VALIDATION_PROTOCOL,
        help="Outcome-validation protocol expected by resume and retry routing.",
    )
    ap.add_argument(
        "--resume-compatible-validation-protocol",
        action="append",
        default=[],
        help=(
            "Prior validation-protocol label whose valid completed rows may be "
            "kept when resuming. Repeat for multiple labels. Infrastructure or "
            "CA-analysis failures remain retryable."
        ),
    )
    args = ap.parse_args()

    if args.feedback_baseline in {"agenttracer", "llm_judge"}:
        args.no_rediagnose = True
    if args.locator=="agentracer" and args.method_contract!="L1-AgentTracer":
        ap.error("agentracer locator requires frozen L1-AgentTracer")
    if args.locator == "adamast" and args.method_contract != "L1-AdaMAST":
        ap.error("--locator adamast requires --method-contract L1-AdaMAST")
    if args.feedback_baseline and args.stepwise_principles:
        ap.error("--feedback-baseline cannot be combined with --stepwise-principles")
    if args.feedback_baseline and (args.no_mi or args.no_skill_evol or args.freeze_skills):
        ap.error(
            "--feedback-baseline already disables CA/MI/skills; remove "
            "--no-mi/--no-skill-evol/--freeze-skills"
        )
    if args.training_mode and (
        args.feedback_baseline or args.no_mi or args.no_skill_evol or args.freeze_skills
    ):
        ap.error(
            "--training-mode requires MIRCA analysis with writable skills; remove "
            "feedback/no-mi/no-skill/freeze options"
        )
    if args.ground_truth_assisted_training_retry:
        if not args.training_mode:
            ap.error("ground-truth-assisted retry requires --training-mode")
        if args.locator != "multi_candidate_mi":
            ap.error(
                "ground-truth-assisted retry requires --locator multi_candidate_mi"
            )
        if not args.task_file or not args.training_ids or not args.forbidden_test_ids:
            ap.error(
                "ground-truth-assisted retry requires --task-file, --training-ids, "
                "and --forbidden-test-ids"
            )
        retry_ledger = Path(
            args.resume_results
            or (Path(args.output_dir) / "results.jsonl" if args.output_dir else "")
        )
        if not retry_ledger.is_file():
            ap.error(
                "ground-truth-assisted retry requires an existing prior results ledger"
            )
    if args.reuse_diagnoses_from and not args.feedback_baseline:
        ap.error("--reuse-diagnoses-from requires --feedback-baseline")
    if args.reuse_localizations_from and args.method_contract not in NEW_L1_LOCATORS:
        ap.error("--reuse-localizations-from is only valid for new L1")
    if args.reuse_localizations_from and (
        args.feedback_baseline or args.reuse_diagnoses_from
    ):
        ap.error(
            "--reuse-localizations-from cannot be combined with a feedback baseline "
            "or --reuse-diagnoses-from"
        )
    if args.validate_localization_cache_only and not args.reuse_localizations_from:
        ap.error(
            "--validate-localization-cache-only requires --reuse-localizations-from"
        )
    if args.source_ablation and (args.method_contract!="L1-AgentTracer" or args.evidence!="full"
            or args.skill_min_similarity!=MAIN_CUTOFF or args.skill_retrieval_top_k!=3
            or args.act_max_iterations!=500 or args.max_rounds!=3):
        ap.error("Appendix D requires fixed L1-AgentTracer, cosine >= 0.30, k=3, 3 x 500 steps")
    if args.skill_min_similarity is not None and not 0.0 <= args.skill_min_similarity <= 1.0:
        ap.error("--skill-min-similarity must be within [0, 1]")
    if args.validate_diagnosis_cache_only and not args.reuse_diagnoses_from:
        ap.error("--validate-diagnosis-cache-only requires --reuse-diagnoses-from")
    if (
        args.no_rediagnose
        and not args.reuse_diagnoses_from
        and args.feedback_baseline not in {"adamast", "adamast_inspired", "agenttracer", "llm_judge"}
    ):
        ap.error(
            "--no-rediagnose requires a feedback baseline or --reuse-diagnoses-from"
        )
    if args.feedback_baseline in {"adamast", "adamast_inspired"} and not args.adaptive_taxonomy:
        ap.error("AdaMAST feedback-recovery requires --adaptive-taxonomy")
    if args.require_faiss_skills and args.skill_retrieval_top_k not in (1, 3, 5, 7):
        ap.error("--require-faiss-skills requires an allowed retrieval depth")
    if args.method_contract in {"formal_l1", "old_L1"}:
        from mirca.evaluation.method_contracts import validate_old_l1_runtime

        try:
            validate_old_l1_runtime(
                locator=args.locator,
                skill_top_k=args.skill_retrieval_top_k,
                mi_enabled=not args.no_mi,
                memory_enabled=False,
            )
        except ValueError as exc:
            ap.error(str(exc))
        if not args.freeze_skills or not args.require_faiss_skills:
            ap.error("old_L1 requires --freeze-skills and --require-faiss-skills")
    if args.method_contract in NEW_L1_LOCATORS:
        from mirca.evaluation.method_contracts import validate_new_l1_runtime

        try:
            validate_new_l1_runtime(
                method_id=args.method_contract,
                locator=args.locator,
                mi_enabled=not args.no_mi,
                skills_enabled=args.freeze_skills and args.require_faiss_skills,
                multi_candidate_enabled=args.locator.startswith("multi_candidate"),
                memory_enabled=True,
            )
        except ValueError as exc:
            ap.error(str(exc))
        if not args.mi_calibration:
            ap.error("new L1 requires --mi-calibration from frozen train/dev data")
    if (
        args.locator in {"multi_candidate", "multi_candidate_mi"}
        and args.method_contract not in {"formal_l1", "old_L1"}
        and not args.training_mode
    ):
        ap.error("MIRCA candidate generation/scoring is available only to old_L1")
    if args.method_contract == "analysis_direct_feedback_rewind" and not args.no_mi:
        ap.error("analysis_direct_feedback_rewind requires --no-mi")
    if args.method_contract in {
        "analysis_mi_feedback_rewind",
        "analysis_memory_feedback_rewind",
    } and args.no_mi:
        ap.error(f"{args.method_contract} requires MI")

    cfg = load_config(args.config)
    mi_calibration: dict[str, Any] = {}
    if args.mi_calibration:
        from mirca.evaluation.localized_redo import load_frozen_mi_calibration

        try:
            mi_calibration = load_frozen_mi_calibration(args.mi_calibration)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            ap.error(f"invalid --mi-calibration: {exc}")
    replay_engine = build_replay_engine(
        cfg, rewind_temperature=args.rewind_temperature,
        act_max_iterations=args.act_max_iterations,
    )
    if not args.dry_run:
        try:
            replay_engine.validate_runtime()
        except RuntimeError as exc:
            print(f"[FATAL] {exc}", file=sys.stderr, flush=True)
            print(
                "[FATAL] No trajectory was processed. Use the validated formal "
                "benchmark Python environment; do not convert this failure into "
                "an empty patch or an unresolved method outcome.",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(5)
        print("[INFO] Replay runtime preflight: OK", flush=True)
    task_meta_index = load_task_metadata(additional_files=args.task_metadata)
    print(f"[INFO] Loaded metadata for {len(task_meta_index)} tasks")

    # Pre-populate seen_ids from an existing results file (for resume/dedup).
    # The supervised retry mode deliberately reopens exactly one class of row:
    # a prior valid semantic recovery failure that has not already consumed GT.
    seen_ids: set[str] = set()
    ground_truth_retry_rows: dict[str, dict] = {}
    if args.output_dir and not args.resume_results:
        args.resume_results = str(Path(args.output_dir) / "results.jsonl")
    if args.resume_results:
        import json as _json
        rpath = Path(args.resume_results)
        if rpath.exists():
            for line in rpath.read_text().splitlines():
                line = line.strip()
                if line:
                    try:
                        resume_row = _json.loads(line)
                        # A CA analysis exception is not a supervised method
                        # outcome.  This includes serving failures, ENOSPC,
                        # parser/write failures and other infrastructure
                        # exceptions.  Never freeze or skip a training case
                        # merely because an earlier CA invocation crashed.
                        retryable_ca_failure = bool(
                            resume_row.get("ca_analysis_failed")
                        )
                        from mirca.evaluation.training_retry_policy import (
                            has_structured_infrastructure_failure,
                        )
                        retryable_infrastructure_failure = (
                            has_structured_infrastructure_failure(resume_row)
                        )
                        resume_protocol = resume_row.get("validation_protocol")
                        accepted_resume_protocols = {
                            args.validation_protocol,
                            *args.resume_compatible_validation_protocol,
                        }
                        stale_validation_protocol = (
                            resume_protocol not in accepted_resume_protocols
                        )
                        # Serving failures are never method outcomes, even if a
                        # prior semantic round completed before the endpoint
                        # dropped. upsert_result_row replaces the stale row after
                        # recovery, so they must remain outside seen_ids.
                        from mirca.evaluation.training_retry_policy import (
                            should_retry_locator_with_ground_truth,
                        )
                        valid_prior_semantic_failure = should_retry_locator_with_ground_truth(
                            attempted_redo=any(x.get("new_trajectory_path") and x.get("new_trajectory_path")!="(dry-run)"
                                and x.get("rewind_success") is False for x in resume_row.get("rounds",[])),
                            final_success=bool(resume_row.get("final_success")),
                            ground_truth_assisted=bool(resume_row.get("ground_truth_assisted")),
                            ca_analysis_failed=retryable_ca_failure,
                            infrastructure_failure=retryable_infrastructure_failure,
                            stale_validation_protocol=stale_validation_protocol,
                        )
                        retry_interrupted_ground_truth_pass = (
                            bool(resume_row.get("ground_truth_assisted"))
                            and bool(resume_row.get("ground_truth_prior_result_sha256"))
                            and not bool(resume_row.get("final_success"))
                            and (
                                retryable_ca_failure
                                or retryable_infrastructure_failure
                                or stale_validation_protocol
                            )
                        )
                        if (
                            args.ground_truth_assisted_training_retry
                            and (
                                valid_prior_semantic_failure
                                or retry_interrupted_ground_truth_pass
                            )
                        ):
                            ground_truth_retry_rows[str(resume_row["task_id"])] = resume_row
                        elif not (
                            retryable_ca_failure
                            or retryable_infrastructure_failure
                            or stale_validation_protocol
                        ):
                            seen_ids.add(resume_row["task_id"])
                    except Exception:
                        pass
            print(f"[INFO] Resuming: skipping {len(seen_ids)} task_ids from {args.resume_results}")

    allowed_task_ids = None
    if args.task_file:
        import json as _json
        allowed_task_ids = set(_json.loads(Path(args.task_file).read_text()))
        print(f"[INFO] Task file filter: {len(allowed_task_ids)} task IDs from {args.task_file}")

    if args.training_mode:
        if not (args.training_ids and args.forbidden_test_ids and allowed_task_ids):
            raise SystemExit("Training requires frozen split IDs and an explicit case list")
        from study_protocol import ids as read_split
        os.environ.update(MIRCA_FORMAL_SWE="1", MIRCA_OFFICIAL_TESTSPEC_VALIDATION="1",
                          MIRCA_REQUIRE_OFFICIAL_INSTANCE_IMAGE="1", MIRCA_BUILDKIT_VALIDATION="1")
        train, test=read_split(args.training_ids),read_split(args.forbidden_test_ids)
        from study_protocol import check_reference
        check_reference(args.config,train)
        if train & test or not allowed_task_ids <= train:
            raise SystemExit("Training split overlaps test or contains unassigned tasks")
    if args.ground_truth_assisted_training_retry:
        training_ids, forbidden_test_ids = train, test
        requested_ids = allowed_task_ids or set()
        leakage = requested_ids & forbidden_test_ids
        outside_training = requested_ids - training_ids
        train_test_overlap = training_ids & forbidden_test_ids
        if leakage or outside_training or train_test_overlap:
            raise SystemExit(
                "GROUND_TRUTH_LEAKAGE_GUARD: "
                f"requested_test_overlap={sorted(leakage)} "
                f"requested_outside_train={sorted(outside_training)} "
                f"frozen_train_test_overlap={sorted(train_test_overlap)}"
            )
        allowed_task_ids = requested_ids & set(ground_truth_retry_rows)
        if not allowed_task_ids:
            print(
                "[INFO] No prior valid-but-unrecovered training rows require "
                "ground-truth-assisted localization"
            )
            return
        missing_reference_patches = sorted(
            task_id for task_id in allowed_task_ids
            if not str(
                (task_meta_index.get(task_id) or {}).get(args.ground_truth_field) or ""
            ).strip()
        )
        if missing_reference_patches:
            raise SystemExit(
                "GROUND_TRUTH_PREFLIGHT_FAILED: missing reference solutions for "
                + ",".join(missing_reference_patches)
            )
        eligibility = "prior semantic failures"
        print(
            "[INFO] Ground-truth-assisted retry eligibility: "
            f"{len(allowed_task_ids)} {eligibility}; held-out overlap=0"
        )

    pairs = collect_failures(args.traj_dir, args.limit, start=args.start,
                             seen_task_ids=seen_ids,
                             swebench_only=args.swebench_only,
                             allowed_task_ids=allowed_task_ids)
    known_repository_names = {
        str(value.get("repo") or "").strip().rstrip("/").rsplit("/", 1)[-1]
        for value in task_meta_index.values()
        if str(value.get("repo") or "").strip()
    }
    if args.feedback_baseline == "agenttracer" or args.method_contract == "L1-AgentTracer":
        from mirca.error_locator.agentracer import check_actor
        for _, pair_meta, _ in pairs:
            check_actor(pair_meta, cfg["llm"]["act_agent"])
    repository_errors: list[str] = []
    for _, pair_meta, pair_steps in pairs:
        try:
            validate_trajectory_repository(
                pair_meta,
                pair_steps,
                task_meta_index.get(pair_meta.task_id),
                known_repository_names,
            )
        except ValueError as exc:
            repository_errors.append(str(exc))
    if repository_errors:
        print("[ERROR] Refusing cross-repository trajectories:")
        for error in repository_errors:
            print(f"  - {error}")
        sys.exit(4)
    if not pairs:
        if args.task_file and seen_ids:
            requested = set(_json.loads(Path(args.task_file).read_text()))
            if requested.issubset(seen_ids):
                print(
                    f"[INFO] Stable run already complete: {len(requested)} task IDs "
                    f"are present in {args.resume_results}"
                )
                return
        print(f"[ERROR] No failed trajectories in {args.traj_dir}")
        sys.exit(1)
    filter_tag = " [SWE-bench-lite only]" if args.swebench_only else ""
    print(f"[INFO] Processing {len(pairs)} failed trajectories "
          f"(start={args.start}, unique task_ids={len(seen_ids)}){filter_tag}")

    cached_diagnoses: dict[str, dict] = {}
    if args.reuse_diagnoses_from:
        try:
            cached_diagnoses = load_reusable_diagnoses(args.reuse_diagnoses_from)
            for _, pair_meta, pair_steps in pairs:
                cached = cached_diagnoses.get(pair_meta.task_id)
                if cached is None:
                    raise ValueError(
                        f"missing reusable diagnosis for {pair_meta.task_id}"
                    )
                if args.feedback_baseline == "agenttracer":
                    from mirca.error_locator.agentracer import verify
                    verify(cached,pair_meta,pair_steps,cfg["llm"]["agentracer"])
                validate_reusable_diagnosis(
                    cached,
                    task_id=pair_meta.task_id,
                    trajectory_id=pair_meta.trajectory_id,
                    steps=pair_steps,
                    requested_method=args.feedback_baseline,
                )
        except ValueError as exc:
            print(f"[FATAL] Diagnosis reuse preflight failed: {exc}", file=sys.stderr)
            print(
                "[FATAL] Replay was not started and no diagnosis was regenerated.",
                file=sys.stderr,
            )
            sys.exit(6)
        print(
            f"[INFO] Replay-only diagnosis cache validated: {len(pairs)}/"
            f"{len(pairs)} tasks from {len(args.reuse_diagnoses_from)} ledger(s)"
        )
        if args.validate_diagnosis_cache_only:
            return

    frozen_localizations: dict[str, dict] = {}
    if args.method_contract in NEW_L1_LOCATORS \
            and not args.reuse_localizations_from:
        print(
            "[FATAL] New L1 requires --reuse-localizations-from; "
            "the frozen diagnosis is required for replay.",
            file=sys.stderr,
        )
        sys.exit(6)
    if args.reuse_localizations_from:
        expected_method = FORMAL_METHODS[args.method_contract].locator_backend
        try:
            frozen_localizations = load_reusable_diagnoses(
                args.reuse_localizations_from
            )
            for _, pair_meta, pair_steps in pairs:
                frozen = frozen_localizations.get(pair_meta.task_id)
                if frozen is None:
                    raise ValueError(
                        f"missing pure-method localization for {pair_meta.task_id}"
                    )
                if expected_method == "agenttracer":
                    from mirca.error_locator.agentracer import verify
                    verify(frozen,pair_meta,pair_steps,cfg["llm"]["agentracer"])
                validate_reusable_diagnosis(
                    frozen,
                    task_id=pair_meta.task_id,
                    trajectory_id=pair_meta.trajectory_id,
                    steps=pair_steps,
                    requested_method=expected_method,
                )
        except ValueError as exc:
            print(
                f"[FATAL] Pure-method localization preflight failed: {exc}",
                file=sys.stderr,
            )
            print(
                "[FATAL] No locator or replay was started; paired localization "
                "cannot silently drift.",
                file=sys.stderr,
            )
            sys.exit(6)
        print(
            f"[INFO] Immutable pure-method localization validated: {len(pairs)}/"
            f"{len(pairs)} tasks from {len(args.reuse_localizations_from)} ledger(s)"
        )
        if args.validate_localization_cache_only:
            return

    feedback_provider = None
    if args.feedback_baseline:
        from mirca.evaluation.feedback_baselines import build_feedback_provider
        act_cfg = cfg.get("llm", {}).get("act_agent", {})
        feedback_provider = build_feedback_provider(
            args.feedback_baseline,
            act_cfg,
            taxonomy_path=args.adaptive_taxonomy,
            attribution_config=cfg.get("llm",{}).get("agentracer"),
        )
        locator = None
        ca = None
        print(
            f"[INFO] Feedback baseline: {feedback_provider.name}; "
            f"model={feedback_provider.model}; CA/MI/skills disabled"
        )
    else:
        locator = None if args.method_contract in NEW_L1_LOCATORS else build_locator(
            cfg, locator_type=args.locator, use_strong_locator=not args.no_strong_locator,
        )
        ca = build_critical_agent(
            cfg,
            args.skills_dir,
            None if args.method_contract in {
                "formal_l1", "old_L1", *NEW_L1_LOCATORS,
            } else args.library,
            enable_thinking=args.enable_thinking,
            memory_dir=args.memory_dir,
            use_contrastive_memory=method_uses_contrastive_memory(args.method_contract),
            require_real_mi_hooks=not args.no_mi,
            skill_retrieval_top_k=args.skill_retrieval_top_k,
            require_faiss_skills=args.require_faiss_skills,
        )
        ca.evidence_mode = args.evidence
        ca.source_ablation = args.source_ablation
        if args.training_mode:
            _ensure_feedback_summary_skill(ca)
    print(f"[INFO] Act iteration budget: {replay_engine.config['max_iteration_per_run']} per rewind round")
    stepwise_principle_injector = None
    if args.stepwise_principles:
        if not args.principle_library:
            print("[ERROR] --stepwise-principles requires --principle-library")
            sys.exit(1)
        from mirca.skills.principle_skill import PrincipleStepInjector
        stepwise_principle_injector = PrincipleStepInjector(
            library_path=args.principle_library,
            top_k=args.principle_top_k,
            threshold=args.principle_threshold,
            max_injections=args.principle_max_injections,
        )
        print(
            "[INFO] Step-wise principle injection enabled: "
            f"{args.principle_library} top_k={args.principle_top_k} "
            f"threshold={args.principle_threshold} max={args.principle_max_injections}"
        )

    # 实验编号：
    if args.exp_tag:
        exp_tag = args.exp_tag
    elif args.feedback_baseline:
        exp_tag = f"baseline_{args.feedback_baseline}"
    else:
        temp_tag = f"_temp{str(args.rewind_temperature).replace('.','p')}" if args.rewind_temperature is not None else ""
        rounds_tag = f"_r{args.max_rounds}" if args.max_rounds != MAX_ROUNDS else ""
        if args.no_mi and args.rewind_temperature is not None:
            exp_tag = f"e40_nomi{temp_tag}"
        elif args.no_mi:
            exp_tag = f"e38_nomi{rounds_tag}" if rounds_tag else "e38_nomi"
        elif args.rewind_temperature is not None:
            loc_tag = {"direct_llm_v2": "e43_llm_etype", "tracerv2": "e41b_realmi_tracerv2"}.get(
                args.locator, "e39"
            )
            exp_tag = f"{loc_tag}{temp_tag}"
        else:
            exp_tag = {"direct_llm_v2": "e35", "tracerv2": "e36", "multi_candidate": "e37"}.get(
                args.locator, "e35"
            )
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.evaluation_root) / f"ca_rewind_{exp_tag}_{ts}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_out_root = (
        Path(args.rewind_output_dir)
        if args.rewind_output_dir
        else Path(args.rewind_root) / exp_tag / ts
    )
    traj_out_root.mkdir(parents=True, exist_ok=True)

    results: list[RewindLoopResult] = []
    n_success = 0
    n_ca_failed = 0

    for i, (traj_path, meta, steps) in enumerate(pairs, 1):
        task_meta = task_meta_index.get(meta.task_id)
        print(f"\n  [{i}/{len(pairs)}] {meta.task_id}", flush=True)
        serving_before = current_serving_provenance(cfg)

        res = process_one(
            traj_path=traj_path,
            meta=meta,
            steps=steps,
            ca=ca,
            locator=locator,
            replay_engine=replay_engine,
            dry_run=args.dry_run,
            max_rounds=args.max_rounds,
            output_root=traj_out_root,
            task_meta=task_meta,
            no_mi=args.no_mi,
            no_skill_evol=args.no_skill_evol,
            freeze_skills=args.freeze_skills,
            stepwise_principle_injector=stepwise_principle_injector,
            feedback_provider=feedback_provider,
            cached_diagnosis=cached_diagnoses.get(meta.task_id),
            no_rediagnose=args.no_rediagnose,
            training_mode=args.training_mode,
            ground_truth_solution=(
                str((task_meta or {}).get(args.ground_truth_field) or "")
                if args.ground_truth_assisted_training_retry else None
            ),
            ground_truth_prior_result_sha256=(
                hashlib.sha256(
                    json.dumps(
                        ground_truth_retry_rows[meta.task_id],
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                if (
                    args.ground_truth_assisted_training_retry
                    and meta.task_id in ground_truth_retry_rows
                ) else ""
            ),
            ground_truth_source=args.ground_truth_source,
            validation_protocol=args.validation_protocol,
            method_contract=args.method_contract,
            localization_artifact_root=out_dir / "localizations",
            frozen_localization_diagnosis=frozen_localizations.get(meta.task_id),
            mi_calibration=mi_calibration,
            skill_min_similarity=args.skill_min_similarity,
        )
        serving_after = current_serving_provenance(cfg)
        stable_serving_identity = (
            not serving_before.get("error")
            and not serving_after.get("error")
            and serving_identity(serving_before) == serving_identity(serving_after)
        )
        res.serving_provenance = {
            "before": serving_before,
            "after": serving_after,
            "stable_identity": stable_serving_identity,
        }
        if (
            not serving_before.get("error")
            and not serving_after.get("error")
            and not stable_serving_identity
        ):
            res.final_success = False
            res.final_failure_reason = "infrastructure"
            res.error = (
                "SERVING_IDENTITY_CHANGED_DURING_CASE: "
                f"before={serving_identity(serving_before)!r} "
                f"after={serving_identity(serving_after)!r}"
            )
        results.append(res)

        status = "✓ SUCCESS" if res.final_success else (
            "✗ ca_failed" if res.ca_analysis_failed else
            f"✗ {res.final_failure_reason or 'unknown'}"
        )
        n_rounds = len(res.rounds)
        t_s = res.elapsed_total_s
        loc_info = f"step={res.error_step_index}" if res.error_step_index > 0 else "locate_fail"
        print(f"     {status}  [{n_rounds} rounds, {t_s:.0f}s]  {loc_info}")

        if res.final_success:
            n_success += 1
        if res.ca_analysis_failed:
            n_ca_failed += 1

        # Persist results incrementally without allowing supervisor retries or
        # duplicate source trajectories to inflate the experiment denominator.
        upsert_result_row(out_dir / "results.jsonl", res.to_dict())
        if res.training_write_error:
            raise RuntimeError("training artifact write failed, inspect ledger before freezing: "+res.training_write_error)

    # Summary
    n = len(results)
    n_infrastructure_failed = sum(
        res.final_failure_reason == "infrastructure"
        or any(
            round_result.reflection_reason == "infrastructure"
            for round_result in res.rounds
        )
        for res in results
    )
    n_invalid_outcomes = sum(
        res.ca_analysis_failed
        or res.final_failure_reason == "infrastructure"
        or any(
            round_result.reflection_reason == "infrastructure"
            for round_result in res.rounds
        )
        for res in results
    )
    n_diagnostic_completed = n - n_ca_failed
    n_valid_outcomes = 0 if args.dry_run else n - n_invalid_outcomes
    success_rate = (
        n_success / n_valid_outcomes if n_valid_outcomes > 0 else None
    )
    success_display = (
        f"{100 * success_rate:.1f}%" if success_rate is not None else "N/A"
    )
    print(f"""
{'='*60}
E35 CA Rewind Loop Summary
{'='*60}
  Total processed  : {n}
  CA failed        : {n_ca_failed}/{n}
  Infrastructure   : {n_infrastructure_failed}/{n}
  Diagnostics      : {n_diagnostic_completed}/{n}
  Valid outcomes   : {n_valid_outcomes}/{n}
  Final success    : {n_success}/{n_valid_outcomes} ({success_display})
  Output           : {out_dir}
{'='*60}
""")

    formal_skill_retriever = getattr(ca, "_frozen_skill_retriever", None)
    summary = {
        "timestamp": ts,
        "n_total": n,
        "n_success": n_success,
        "n_ca_failed": n_ca_failed,
        "n_infrastructure_failed": n_infrastructure_failed,
        "n_diagnostic_completed": n_diagnostic_completed,
        "n_valid_outcomes": n_valid_outcomes,
        "success_rate": success_rate,
        "publishable": n > 0 and n_valid_outcomes == n,
        "dry_run": args.dry_run,
        "max_rounds": args.max_rounds,
        "act_max_iterations": int(
            replay_engine.config["max_iteration_per_run"]
        ),
        "traj_dir": args.traj_dir,
        "feedback_method": getattr(feedback_provider, "name", "mirca_ca"),
        "feedback_model": getattr(feedback_provider, "model", ""),
        "diagnoses_reused": bool(args.reuse_diagnoses_from),
        "diagnosis_sources": [
            str(Path(value).resolve()) for value in args.reuse_diagnoses_from
        ],
        "localizations_reused": bool(args.reuse_localizations_from),
        "localization_sources": [
            {
                "path": str(Path(value).resolve()),
                "sha256": _sha256_file(Path(value).resolve()),
            }
            for value in args.reuse_localizations_from
        ],
        "mi_calibration": {
            "path": str(Path(args.mi_calibration).resolve()) if args.mi_calibration else "",
            "sha256": (
                _sha256_file(Path(args.mi_calibration).resolve())
                if args.mi_calibration else ""
            ),
            "calibration_split": mi_calibration.get("calibration_split"),
            "heldout_test_observation_count": mi_calibration.get(
                "heldout_test_observation_count"
            ),
        },
        "skill_min_similarity": args.skill_min_similarity,
        "act_feedback_policy": {
            "name": "calibrated_task_summary_v1",
            "target_chars": "1000-1900",
            "full_mi_and_skills_are_audit_only": True,
            "low_similarity_outcome": "no_skill_match",
        },
        "no_rediagnose": args.no_rediagnose,
        "training_mode": args.training_mode,
        "ground_truth_assisted_training_retry": (
            args.ground_truth_assisted_training_retry
        ),
        "ground_truth_field": args.ground_truth_field,
        "ground_truth_source": args.ground_truth_source,
        "validation_protocol": args.validation_protocol,
        "resume_compatible_validation_protocols": sorted(
            set(args.resume_compatible_validation_protocol)
        ),
        "method_contract": args.method_contract,
        "skill_retrieval_top_k": args.skill_retrieval_top_k,
        "faiss_skills_required": args.require_faiss_skills,
        "faiss_backend": (
            formal_skill_retriever.faiss_backend
            if formal_skill_retriever is not None else None
        ),
        "faiss_embedding_backend": (
            formal_skill_retriever.embedding_backend
            if formal_skill_retriever is not None else None
        ),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[output] {out_dir}/summary.json")


if __name__ == "__main__":
    main()
