"""
run_meta_harness_generator.py — 从成功 recovery 提炼冻结经验库

流程：
  1. 扫描指定的 E57a 结果目录，收集所有 rewind_success=True 的 case
  2. 按 predicted_error_type 分组聚合（每组 ≥ MIN_CLUSTER_SIZE 才处理）
  3. LLM 对每组生成 1-2 个泛化 Skill（§META-HARNESS-SYSTEM-01 prompt）
  4. SkillFilter 过滤太泛的 skill
  5. SkillMerger DBSCAN 去重
  6. 写入 data/skills/library_meta_e57a.json，并可选合并到主 library

用法：
  python scripts/run_meta_harness_generator.py
  python scripts/run_meta_harness_generator.py --result-dirs data/evaluation/ca_rewind_e57a_*
  python scripts/run_meta_harness_generator.py --merge-into data/skills/library.json
  python scripts/run_meta_harness_generator.py --dry-run   # 只打印，不写文件
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
              "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mica.meta_harness")

MIN_CLUSTER_SIZE = 2  # 少于此数量的 error_type 不处理（样本太少，泛化不可靠）
MAX_CASES_PER_CLUSTER = 12  # LLM 一次最多看多少 case（避免超 context）
NEW_L1_METHODS = {"L1-AgentTracer", "L1-LLMJudge", "L1-new-combined"}

# ─── Prompts（与 docs/sys_prompts.md §META-HARNESS-SYSTEM-01 / §META-HARNESS-USER-01 对齐）───

META_HARNESS_SYSTEM = """\
You are a meta-skill engineer for a software agent system. You analyse cases where a
Critical Agent (CA) used mechanistic interpretability (MI) probes to diagnose failures
and generate feedback that successfully helped an Act Agent fix a previously failed task.

Your task: synthesize patterns from multiple CA-feedback success examples (grouped by
error type) into 1-2 generalized, reusable Skills that can PREVENT this class of error
BEFORE it happens (pre-case injection) and provide step-level guidance.

Each input case contains:
  - task_id: the SWE-bench task identifier
  - predicted_error_type: the MI-diagnosed failure category
  - locate_reason: a description of WHY the agent failed at the error step
  - ca_feedback: the specific MI-informed feedback that fixed the task (winning round)

Synthesize skills as a JSON array. Each skill object must have exactly these keys:

  "name": snake_case preventive skill name
          (e.g., "prevent_attention_sink_by_explicit_goal_anchoring")
  "document": 2-3 sentences — WHEN to apply (pre-case or step trigger), WHAT class of
              error it prevents, WHY MI analysis identified this as root cause
  "content": a string with exactly 4 sections in this order:

    ## When to apply
    [Observable behavioral triggers — what signs indicate this error type is occurring,
     phrased so the Act Agent can self-diagnose from its own behavior]

    ## Steps
    [Numbered preventive/corrective steps. Base these on what CA feedback consistently
     recommended across multiple cases. Make steps concrete and actionable.]

    ## MI signal indicators
    [Behavioral proxy descriptions the Act Agent can use for self-diagnosis:
     - Repeating the same action without progress → [error type label]
     - Feels uncertain about which approach to take → [error type label]
     etc.]

    ## MI insight
    [The mechanistic finding: which MI pattern (attention_sink / high logits_entropy /
     hidden_anomaly / early_commitment / context_ignorance / goal_drift) was responsible,
     and HOW it manifests in the agent's behavior trajectory]

  "actions": list of action types relevant to recovery (bash, file_read, file_edit, think, …)
  "gotchas": list of non-obvious traps specific to this error class
             (what would a naive approach miss; what makes this harder than it looks)
  "cross_domain_test": an object with exactly three non-empty examples named
             "django_orm", "pandas_dataframe", and "http_client"

Rules:
- Extract 1-2 skills per error type cluster. Do NOT over-extract.
- Skills must be PREVENTIVE: they should help the agent avoid the error, not just recover.
- Base every step on PATTERNS seen across multiple cases, not a single example.
- If fewer than 3 cases share a clear pattern, output a single conservative skill.
- Output ONLY the JSON array, no extra text.
"""

META_HARNESS_USER_TEMPLATE = """\
Error type cluster: {error_type}
Number of cases: {n_cases}

Cases:
{cases_block}

Synthesize 1-2 generalized preventive skills for this error type.
Focus on the COMMON PATTERN across cases — what did the CA feedback consistently identify
as the root cause, and what recovery strategy consistently worked?

══════════════════════════════════════════════════
CROSS-DOMAIN SELF-CHECK (required for each skill):
══════════════════════════════════════════════════
After writing each skill, add a "cross_domain_test" field with three concrete examples
showing how this skill applies to DIFFERENT codebases:

  "cross_domain_test": {{
    "django_orm": "One sentence: how this skill prevents/fixes a bug in Django ORM migration or queryset code",
    "pandas_dataframe": "One sentence: how this skill applies when debugging a pandas groupby or merge bug",
    "http_client": "One sentence: how this skill applies when debugging a requests/httpx HTTP client bug"
  }}

REJECTION CRITERIA — if you cannot write all three examples without:
  - mentioning moto, boto, AWS, DynamoDB, MONAI, or any specific library from the training cases
  - the example sounding forced or generic ("just apply common sense")
then the skill is TOO DOMAIN-SPECIFIC. Either rewrite it more abstractly, or omit it entirely.

A skill that passes cross-domain-check describes a REASONING PATTERN (e.g. "verify external
contracts before implementing"), not a domain recipe (e.g. "check the AWS error code").
══════════════════════════════════════════════════

Output as a JSON array. Each skill object must include the "cross_domain_test" field.
/no_think
"""

_CROSS_DOMAIN_FORBIDDEN = {"moto", "boto", "dynamodb", "aws ", " s3 ", " iam ", "getmoto",
                            "monai", "conan", "dask ", "modin", " bokeh"}


def _is_cross_domain_valid(skill_raw: dict) -> tuple[bool, str]:
    """Validate cross_domain_test field. Returns (valid, reason)."""
    test = skill_raw.get("cross_domain_test")
    if not test or not isinstance(test, dict):
        return False, "missing cross_domain_test field"
    required = {"django_orm", "pandas_dataframe", "http_client"}
    missing = required - set(test.keys())
    if missing:
        return False, f"missing keys: {missing}"
    for k, v in test.items():
        if not v or len(str(v).strip()) < 20:
            return False, f"cross_domain_test[{k}] too short or empty"
        v_lower = str(v).lower()
        found = [t for t in _CROSS_DOMAIN_FORBIDDEN if t in v_lower]
        if found:
            return False, f"cross_domain_test[{k}] contains forbidden term(s): {found}"
        if "common sense" in v_lower or "general" in v_lower[:30]:
            return False, f"cross_domain_test[{k}] sounds too generic"
    return True, "ok"


# ─── Data loading ────────────────────────────────────────────────────────────

def load_results_file(path: Path) -> list[dict]:
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed line in %s", path)
    return results


def collect_all_results(result_dirs: list[Path]) -> dict[str, dict]:
    """Load all results across dirs, deduplicate by task_id (later dirs win)."""
    all_results: dict[str, dict] = {}
    for d in result_dirs:
        jsonl = d / "results.jsonl"
        if not jsonl.exists():
            logger.warning("results.jsonl not found in %s, skipping", d)
            continue
        records = load_results_file(jsonl)
        for r in records:
            tid = r.get("task_id")
            if tid:
                all_results[tid] = r
    logger.info("Loaded %d unique results from %d dirs", len(all_results), len(result_dirs))
    return all_results


def extract_ca_success_cases(all_results: dict[str, dict]) -> list[dict]:
    """Find cases where CA rewind succeeded; extract the winning feedback."""
    cases = []
    for r in all_results.values():
        if r.get("final_success") is not True:
            continue
        for round_ in r.get("rounds", []):
            if round_.get("rewind_success") is True:
                cases.append({
                    "task_id": r["task_id"],
                    "source_method": r.get("method_id") or r.get("method_contract"),
                    "error_type": r.get("error_type", "other"),
                    "predicted_error_type": r.get("predicted_error_type") or "unknown",
                    "locate_reason": (r.get("locate_reason") or "")[:400],
                    "ca_feedback": (round_.get("ca_feedback") or "")[:600],
                    "round_num": round_.get("round_num", 1),
                })
                break  # only take the winning round
    logger.info("Found %d CA-rewind success cases", len(cases))
    return cases


def extract_ca_all_feedback(all_results: dict[str, dict]) -> list[dict]:
    """Extract CA feedback from ALL analyzed results regardless of rewind_success.

    Used for dry-run Phase A2 results where rewind_success is always False
    but ca_feedback is generated for every task.
    """
    cases = []
    for r in all_results.values():
        for round_ in r.get("rounds", []):
            feedback = round_.get("ca_feedback") or ""
            if not feedback or feedback == "(dry-run)":
                continue
            cases.append({
                "task_id": r["task_id"],
                "source_method": r.get("method_id") or r.get("method_contract"),
                "error_type": r.get("error_type", "other"),
                "predicted_error_type": r.get("predicted_error_type") or "unknown",
                "locate_reason": (r.get("locate_reason") or "")[:400],
                "ca_feedback": feedback[:600],
                "round_num": round_.get("round_num", 1),
            })
            break  # one feedback per task
    logger.info("Found %d CA-feedback cases (all-feedback mode)", len(cases))
    return cases


def filter_by_repo_diversity(
    clusters: dict[str, list[dict]], min_repos: int
) -> dict[str, list[dict]]:
    """Keep only clusters where feedbacks come from ≥ min_repos distinct repos.

    task_id format: repo-name__issue-number (SWE-bench convention).
    Filters out single-repo patterns that are unlikely to transfer cross-domain.
    """
    if min_repos <= 1:
        return clusters
    filtered = {}
    for et, cases in clusters.items():
        repos = {c["task_id"].split("__")[0] for c in cases}
        if len(repos) >= min_repos:
            filtered[et] = cases
            logger.info("  [keep] %s: %d cases from %d repos %s", et, len(cases), len(repos), sorted(repos))
        else:
            logger.info("  [drop] %s: only %d repo(s) %s (min_repos=%d)", et, len(repos), sorted(repos), min_repos)
    return filtered


def cluster_by_error_type(cases: list[dict]) -> dict[str, list[dict]]:
    clusters: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        clusters[c["predicted_error_type"]].append(c)
    return dict(clusters)


def load_llm_settings(config_path: Path, role: str) -> dict[str, Any]:
    """Load an explicit LLM role without silently changing endpoints.

    Older experiment configs used a flat ``llm`` mapping, while current configs
    use ``llm.<role>``. Both layouts are supported, but a missing model or
    endpoint is always an error. A silent localhost:8000 fallback previously
    delayed failures until the final experience-distillation stage.
    """
    import yaml

    if not config_path.is_file():
        raise ValueError(f"LLM config does not exist: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    llm_root = payload.get("llm")
    if not isinstance(llm_root, dict):
        raise ValueError(f"missing mapping 'llm' in {config_path}")

    if isinstance(llm_root.get(role), dict):
        settings = dict(llm_root[role])
    elif "model" in llm_root or "base_url" in llm_root:
        settings = dict(llm_root)
    else:
        available = sorted(key for key, value in llm_root.items() if isinstance(value, dict))
        raise ValueError(
            f"missing LLM role {role!r} in {config_path}; available roles={available}"
        )

    missing = [key for key in ("model", "base_url") if not str(settings.get(key) or "").strip()]
    if missing:
        raise ValueError(
            f"LLM role {role!r} in {config_path} is missing required fields: {missing}"
        )
    settings["base_url"] = str(settings["base_url"]).rstrip("/")
    return settings


# ─── LLM call ────────────────────────────────────────────────────────────────

def call_llm_for_cluster(
    llm_client,
    error_type: str,
    cases: list[dict],
    max_cases: int = MAX_CASES_PER_CLUSTER,
    validation_feedback: str = "",
) -> list[dict]:
    """Call LLM to generate skills for one error type cluster."""
    sampled = cases[:max_cases]
    cases_block = ""
    for i, c in enumerate(sampled, 1):
        cases_block += (
            f"Case {i} ({c['task_id']}):\n"
            f"  locate_reason: {c['locate_reason']}\n"
            f"  ca_feedback: {c['ca_feedback']}\n\n"
        )

    user_msg = META_HARNESS_USER_TEMPLATE.format(
        error_type=error_type,
        n_cases=len(sampled),
        cases_block=cases_block.strip(),
    )  # /no_think already in template
    if validation_feedback:
        user_msg += (
            "\n\nSTRICT SCHEMA CORRECTION: the previous response was rejected by "
            "the cross-domain validator for these reasons:\n"
            f"{validation_feedback}\n"
            "Regenerate the complete JSON array. Every skill object must include a "
            "cross_domain_test object with django_orm, pandas_dataframe, and "
            "http_client examples. Do not omit any required field.\n/no_think"
        )

    messages = [
        {"role": "system", "content": META_HARNESS_SYSTEM},
        {"role": "user", "content": user_msg},
    ]

    raw = llm_client.extract_json_from_messages(messages)
    if raw is None:
        logger.warning("LLM returned no JSON for error_type=%s", error_type)
        return []
    if isinstance(raw, dict):
        raw = [raw]
    return raw if isinstance(raw, list) else []


# ─── Skill construction ───────────────────────────────────────────────────────

def build_skills_from_raw(
    raw_list: list[dict],
    error_type: str,
    source_tasks: list[str],
    cross_domain_check: bool = False,
    source_benchmark: str = "swebench_lite",
) -> list[Any]:
    from mica.skills.skill_model import CodingSkill, SkillMetadata

    skills = []
    for item in raw_list:
        if not isinstance(item, dict) or "name" not in item:
            logger.warning("Skipping malformed skill item: %s", str(item)[:100])
            continue

        # ── Cross-domain self-check filter (方向2) ──────────────────────────
        if cross_domain_check:
            valid, reason = _is_cross_domain_valid(item)
            if not valid:
                logger.info("  [cross-domain REJECT] %s — %s", item.get("name", "?")[:60], reason)
                continue
            logger.info("  [cross-domain PASS]   %s", item.get("name", "?")[:60])

        try:
            skill = CodingSkill(
                name=str(item["name"]).strip()[:80],
                document=str(item.get("document", ""))[:600],
                content=str(item.get("content", ""))[:2000],
                actions=list(item.get("actions", [])),
                metadata=SkillMetadata(
                    skill_type="functional",
                    source_tasks=source_tasks[:10],
                    source_repo="",
                    source_benchmark=source_benchmark,
                    error_type_origin=error_type,
                    extraction_epoch=1,
                ),
                gotchas=list(item.get("gotchas", [])),
            )
            skills.append(skill)
        except Exception as e:
            logger.warning("Skipping malformed skill: %s", e)
    return skills


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Meta Harness Generator")
    parser.add_argument(
        "--result-dirs",
        nargs="+",
        default=None,
        help="E57a 结果目录列表（默认：自动扫描 data/evaluation/ca_rewind_e57a_*）",
    )
    parser.add_argument(
        "--source-method",
        default="analysis_legacy_unspecified",
        choices=[
            "formal_l1",
            "L1-AgentTracer",
            "L1-LLMJudge",
            "L1-new-combined",
            "analysis_direct_feedback_rewind",
            "analysis_mi_feedback_rewind",
            "analysis_memory_feedback_rewind",
            "analysis_legacy_unspecified",
        ],
        help="Canonical method identity recorded in the frozen experience manifest.",
    )
    parser.add_argument(
        "--official-status",
        default=None,
        help="Official status.jsonl used to admit only resolved L1 recoveries.",
    )
    parser.add_argument(
        "--train-ids",
        default=None,
        help="Frozen train-ID file; required for an old or new L1 experience package.",
    )
    parser.add_argument(
        "--source-benchmark",
        default="swebench_lite",
    )
    parser.add_argument(
        "--manifest-output",
        default=None,
        help="Frozen provenance manifest path (defaults to <output>.manifest.json).",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config.yaml"),
        help="LLM configuration used for experience distillation.",
    )
    parser.add_argument(
        "--llm-role",
        default="critical_agent",
        help="Nested llm.<role> entry to use (flat legacy llm mappings remain supported).",
    )
    parser.add_argument(
        "--output",
        default="data/skills/library_meta_e57a.json",
        help="输出 skills library 路径",
    )
    parser.add_argument(
        "--merge-into",
        default=None,
        help="若指定，生成的 skills 会合并到这个已有 library 文件",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=MIN_CLUSTER_SIZE,
        help="每个 error_type 至少需要多少 case 才处理（默认 2）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印聚类统计和 LLM prompt，不写文件",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="跳过 SkillFilter LLM 质量过滤（调试用）",
    )
    parser.add_argument(
        "--all-feedback",
        action="store_true",
        help="提取所有 ca_feedback（含 dry-run 结果），不要求 rewind_success=True",
    )
    parser.add_argument(
        "--min-repos",
        type=int,
        default=1,
        help="每个 error_type cluster 至少来自多少个不同 repo（跨 repo 泛化过滤，默认 1=不过滤）",
    )
    parser.add_argument(
        "--cross-domain-check",
        action="store_true",
        help="方向2：要求每条 skill 通过跨域自测（cross_domain_test 字段验证），否则拒绝",
    )
    args = parser.parse_args()

    # ── Resolve result dirs ──────────────────────────────────────────────────
    eval_dir = PROJECT_ROOT / "data" / "evaluation"
    if args.result_dirs:
        result_dirs = [Path(d) for d in args.result_dirs]
    else:
        # Default: all ca_rewind_e57a_* dirs
        result_dirs = sorted(eval_dir.glob("ca_rewind_e57a_*"))
        if not result_dirs:
            logger.error("No ca_rewind_e57a_* dirs found in %s", eval_dir)
            sys.exit(1)

    logger.info("Scanning %d result dirs: %s", len(result_dirs), [d.name for d in result_dirs])

    # ── Load & collect ───────────────────────────────────────────────────────
    all_results = collect_all_results(result_dirs)
    if args.all_feedback:
        ca_cases = extract_ca_all_feedback(all_results)
    else:
        ca_cases = extract_ca_success_cases(all_results)
    official_resolved: set[str] = set()
    train_ids: set[str] = set()
    if args.source_method == "formal_l1" or args.source_method in NEW_L1_METHODS:
        if args.all_feedback or not args.official_status or not args.train_ids:
            parser.error(
                f"{args.source_method} experience extraction requires --official-status, "
                "--train-ids, and successful-recovery-only mode"
            )
        status_path = Path(args.official_status)
        for line in status_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            task_id = str(row.get("instance_id") or row.get("task_id") or "")
            if task_id and row.get("status") == "resolved":
                official_resolved.add(task_id)
        train_path = Path(args.train_ids)
        if train_path.suffix == ".json":
            train_ids = {str(value) for value in json.loads(train_path.read_text())}
        else:
            train_ids = {
                line.strip() for line in train_path.read_text().splitlines() if line.strip()
            }
        ca_cases = [
            case for case in ca_cases
            if case["task_id"] in official_resolved and case["task_id"] in train_ids
        ]
        if not ca_cases:
            raise SystemExit(
                f"no officially resolved {args.source_method} train recoveries to distill"
            )
        if args.source_method in NEW_L1_METHODS:
            allowed_sources = (
                {"L1-AgentTracer", "L1-LLMJudge"}
                if args.source_method == "L1-new-combined"
                else {args.source_method}
            )
            invalid_sources = sorted({
                str(case.get("source_method") or "missing")
                for case in ca_cases
                if case.get("source_method") not in allowed_sources
            })
            if invalid_sources:
                raise SystemExit(
                    "K_L1_new provenance check failed; unexpected source methods: "
                    + ", ".join(invalid_sources)
                )
    clusters = cluster_by_error_type(ca_cases)

    # ── Cross-repo diversity filter (方向1) ──────────────────────────────────
    if args.min_repos > 1:
        logger.info("Cross-repo filter: min_repos=%d", args.min_repos)
        clusters = filter_by_repo_diversity(clusters, args.min_repos)

    logger.info("Cluster summary:")
    for et, cases in sorted(clusters.items(), key=lambda x: -len(x[1])):
        flag = "✅" if len(cases) >= args.min_cluster_size else "⏭ (too small)"
        logger.info("  %s: %d cases  %s", et, len(cases), flag)

    if args.dry_run:
        logger.info("[dry-run] Stopping here.")
        return

    # ── Setup LLM ────────────────────────────────────────────────────────────
    from mica.skills.llm_client import LLMClient
    from mica.skills.skill_model import SkillLibrary
    from mica.skills.skill_filter import SkillFilter
    from mica.skills.skill_merger import SkillMerger
    from mica.skills.embedding_service import make_embedding_service

    cfg_path = Path(args.config).expanduser().resolve()
    try:
        llm_cfg = load_llm_settings(cfg_path, args.llm_role)
    except ValueError as exc:
        parser.error(str(exc))
    logger.info(
        "Experience-distillation LLM: role=%s model=%s endpoint=%s",
        args.llm_role,
        llm_cfg["model"],
        llm_cfg["base_url"],
    )
    llm = LLMClient(
        model=llm_cfg["model"],
        base_url=llm_cfg["base_url"],
        api_key=llm_cfg.get("api_key", "token-mica"),
        temperature=0.0,   # deterministic; also disables Qwen3 thinking mode
        # Experience objects contain long ``content`` and ``gotchas`` fields.
        # A fixed 2K cap truncates GPT-OSS JSON before the closing bracket.
        max_tokens=int(llm_cfg.get("max_tokens", 8192)),
    )

    # Patch LLMClient with extract_json_from_messages helper
    import re as _re

    def _extract_json_from_messages(self, messages: list[dict]):
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        text = resp.choices[0].message.content or ""
        # Strip closed <think>...</think> blocks
        if "</think>" in text:
            text = text.split("</think>", 1)[-1].strip()
        # Strip unclosed <think> block
        if text.startswith("<think>"):
            text = _re.sub(r"<think>[\s\S]*", "", text).strip()
        # Strip out-loud thinking leakage (Qwen3 narrates thinking in plain text)
        _LEAK_MARKERS = (
            "Here's a thinking process", "Here is a thinking process",
            "Let me analyze", "Let me think", "Okay, let me", "Sure, let me",
            "The user wants me to", "The user is asking me to",
            "I need to provide", "I need to write", "I should provide",
            "Here is my analysis", "Here's my analysis",
        )
        for marker in _LEAK_MARKERS:
            if text.startswith(marker):
                logger.warning("Thinking leakage detected (%r) — discarding preamble", marker[:30])
                # Try to recover JSON that appears after the preamble
                for bracket in ("[", "{"):
                    idx = text.find(bracket)
                    if idx > 0:
                        text = text[idx:]
                        break
                else:
                    text = ""
                break
        # Strip markdown code fences (```json ... ```)
        text = _re.sub(r"```(?:json)?\s*([\s\S]*?)\s*```", r"\1", text).strip()
        # Find JSON array (greedy from first [ to last ])
        m = _re.search(r"(\[[\s\S]*\])", text)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        # Try single object (greedy from first { to last })
        m2 = _re.search(r"(\{[\s\S]*\})", text)
        if m2:
            try:
                return json.loads(m2.group(1))
            except json.JSONDecodeError:
                pass
        logger.warning("Could not parse JSON from LLM response (first 500 chars):\n%s", text[:500])
        return None

    import types
    llm.extract_json_from_messages = types.MethodType(_extract_json_from_messages, llm)

    embed = make_embedding_service(mock=False)
    skill_filter = SkillFilter(llm, use_llm_stage=not args.no_filter)
    skill_merger = SkillMerger(embed, llm, eps=0.15)

    # ── Generate skills per cluster ──────────────────────────────────────────
    all_new_skills = []
    for error_type, cases in sorted(clusters.items(), key=lambda x: -len(x[1])):
        if len(cases) < args.min_cluster_size:
            logger.info("Skipping %s (only %d cases < %d)", error_type, len(cases), args.min_cluster_size)
            continue

        logger.info("Processing cluster [%s] (%d cases)...", error_type, len(cases))
        t0 = time.time()

        source_tasks = [c["task_id"] for c in cases]
        validation_feedback = ""
        max_generation_attempts = 3 if args.cross_domain_check else 1
        skills = []
        for generation_attempt in range(1, max_generation_attempts + 1):
            raw_skills = call_llm_for_cluster(
                llm,
                error_type,
                cases,
                validation_feedback=validation_feedback,
            )
            logger.info(
                "  LLM returned %d raw skills on schema attempt %d/%d (%.1fs)",
                len(raw_skills),
                generation_attempt,
                max_generation_attempts,
                time.time() - t0,
            )
            skills = build_skills_from_raw(
                raw_skills,
                error_type,
                source_tasks,
                cross_domain_check=args.cross_domain_check,
                source_benchmark=args.source_benchmark,
            )
            if skills or not args.cross_domain_check:
                break
            reasons = []
            for item in raw_skills:
                if isinstance(item, dict):
                    valid, reason = _is_cross_domain_valid(item)
                    if not valid:
                        reasons.append(f"{item.get('name', '?')}: {reason}")
            validation_feedback = "\n".join(reasons) or "No valid skill object was returned."
            if generation_attempt < max_generation_attempts:
                logger.warning(
                    "  Strict cross-domain schema rejected every candidate; retrying "
                    "with validator feedback (%d/%d)",
                    generation_attempt,
                    max_generation_attempts,
                )
        logger.info("  Built %d CodingSkill objects (cross_domain_check=%s)",
                    len(skills), args.cross_domain_check)

        all_new_skills.extend(skills)

    logger.info("Total new skills before filter/merge: %d", len(all_new_skills))

    # ── Filter ───────────────────────────────────────────────────────────────
    if not args.no_filter and all_new_skills:
        logger.info("Running SkillFilter...")
        try:
            filtered = skill_filter.filter_batch(all_new_skills)
            logger.info("  After filter: %d skills (%d removed)", len(filtered), len(all_new_skills) - len(filtered))
            all_new_skills = filtered
        except Exception as e:
            if args.source_method == "formal_l1" or args.source_method in NEW_L1_METHODS:
                raise RuntimeError(f"{args.source_method} experience SkillFilter failed") from e
            logger.warning("SkillFilter failed (%s), skipping filter step", e)

    # ── Merge (dedup) ────────────────────────────────────────────────────────
    if len(all_new_skills) > 1:
        logger.info("Running SkillMerger (dedup)...")
        try:
            all_new_skills = skill_merger.run(all_new_skills)
            logger.info("  After merge: %d skills", len(all_new_skills))
        except Exception as e:
            if args.source_method == "formal_l1" or args.source_method in NEW_L1_METHODS:
                raise RuntimeError(f"{args.source_method} experience SkillMerger failed") from e
            logger.warning("SkillMerger failed (%s), skipping merge step", e)

    # ── Save to new library ──────────────────────────────────────────────────
    from mica.skills.skill_model import SkillLibrary

    output_path = PROJECT_ROOT / args.output
    new_lib = SkillLibrary()
    for sk in all_new_skills:
        new_lib.add(sk)
    new_lib.save(output_path)
    if args.source_method == "formal_l1" or args.source_method in NEW_L1_METHODS:
        manifest_path = Path(args.manifest_output) if args.manifest_output else Path(
            str(output_path) + ".manifest.json"
        )
        train_payload = "\n".join(sorted(train_ids)) + "\n"
        is_new_l1 = args.source_method in NEW_L1_METHODS
        manifest = {
            "schema_version": 1,
            "knowledge_id": "K_L1_new" if is_new_l1 else "K_L1_old",
            "source_method": args.source_method,
            "source_methods": (
                ["L1-AgentTracer", "L1-LLMJudge"]
                if args.source_method == "L1-new-combined"
                else [args.source_method]
            ),
            "source_benchmark": args.source_benchmark,
            "split_role": "train",
            "frozen": True,
            "official_resolved_source_count": len({
                case["task_id"] for case in ca_cases
            }),
            "source_task_ids": sorted({case["task_id"] for case in ca_cases}),
            "train_id_count": len(train_ids),
            "train_ids_sha256": hashlib.sha256(train_payload.encode()).hexdigest(),
            "test_trajectory_count": 0,
            "experience_count": len(new_lib),
            "library_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("Frozen %s experience manifest → %s", args.source_method, manifest_path)
    logger.info("Saved %d meta-harness skills → %s", len(new_lib), output_path)

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Meta Harness Generator — 完成")
    print(f"{'='*60}")
    print(f"输入：{len(ca_cases)} 个 CA-rewind 成功 case，{len(clusters)} 个 error type 聚类")
    print(f"输出：{len(new_lib)} 个泛化 Skills → {output_path}")
    print()
    for sk in new_lib.get_all():
        print(f"  [{sk.name}]")
        doc_line = sk.document.split('\n')[0][:80]
        print(f"    {doc_line}")
    print()

    # ── Optional merge into main library ────────────────────────────────────
    if args.merge_into:
        merge_path = PROJECT_ROOT / args.merge_into
        if not merge_path.exists():
            logger.warning("--merge-into path %s not found, skipping merge", merge_path)
        else:
            main_lib = SkillLibrary.load(merge_path)
            before = len(main_lib)
            main_lib.merge(all_new_skills, epoch=2)
            main_lib.save(merge_path)
            logger.info(
                "Merged %d new skills into %s (was %d, now %d)",
                len(all_new_skills), merge_path.name, before, len(main_lib),
            )
            print(f"已合并到 {merge_path}（{before} → {len(main_lib)} skills）")


if __name__ == "__main__":
    main()
