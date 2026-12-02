#!/usr/bin/env python3
"""
translate_ca_to_act.py — Translate Critical Agent diagnostic skills into Act Agent Gene skills.

The Critical Agent accumulates diagnostic knowledge about HOW agents fail (root cause step +
error type + mechanism). This script converts that diagnostic knowledge into actionable
defensive Gene-format skills that the Act Agent can use to avoid similar failures.

Output: data/skills/library_e17.json  (copy of library_diverse.json + CA-derived genes)

Usage:
  python scripts/translate_ca_to_act.py
  python scripts/translate_ca_to_act.py --ca-skills-dir data/critical_agent_skills
  python scripts/translate_ca_to_act.py --base-library data/skills/library_diverse.json
  python scripts/translate_ca_to_act.py --mock    # dry-run without LLM
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("translate_ca_to_act")

_TRANSLATE_SYSTEM = """\
You are converting diagnostic failure analysis skills (from a Critical Agent) into
actionable Gene-format skills for a Software Engineering Act Agent.

The Critical Agent observed repeated failure patterns across many trajectories and
diagnosed root causes. You must translate these observations into concrete, defensive
strategies that the Act Agent can apply PROACTIVELY to avoid the same failures.

CRITICAL CONSTRAINT: The Act Agent is a software engineering agent. It can ONLY:
  - Run bash commands (ls, grep, python, pytest, git, etc.)
  - Read and edit files
  - Reason about code structure, error messages, and test output

The Act Agent has NO access to: attention weights, logits entropy, hidden state norms,
probe results, or any LLM-internal metrics. DO NOT write strategy steps that say
"monitor attention", "check entropy", "observe hidden state norms", or anything
requiring internal model introspection. Such steps are useless to the Act Agent.

Instead, translate diagnostic insights into code-level verification steps:
- "Run <test> to verify X before proceeding" instead of "check attention to goal"
- "Grep for <pattern> to confirm Y exists" instead of "check hidden state anomaly"
- "Assert that <condition> before making changes" instead of "monitor logits entropy"

Gene principles (arXiv:2604.15097):
- strategy: 3-6 imperative BASH/CODE steps the agent should take, each ≤130 chars
- avoid: 2-4 concrete failure patterns to avoid, derived from the observed failures, each ≤110 chars
- keywords: 4-8 short terms that match the task context where this error occurs
- summary: ≤120 chars, when/why this gene activates

Output ONLY valid JSON with exactly these fields: name, keywords, summary, strategy, avoid, document.
"""

_TRANSLATE_PROMPT = """\
Critical Agent Diagnostic Skill:
  Name: {ca_name}
  Error types observed: {error_types}
  Analysis procedure (what the CA does to detect this):
    {procedure}
  Concrete example:
    {example}
  Number of real observations accumulated: {n_obs}
  Recent observation snippets (what the failure looked like in practice):
    {obs_snippets}

Translate this diagnostic knowledge into an ACT AGENT Gene skill.
The Act Agent is a software engineering agent that writes code, runs bash commands, and fixes bugs.
It should use this gene to AVOID the failure patterns the Critical Agent diagnosed.

REMINDER: Strategy steps must be concrete bash/code actions. NEVER mention attention weights,
entropy, hidden states, or probe metrics — the Act Agent cannot observe these.
Convert diagnostic signals into their observable code-level equivalents:
  "wrong tool call" → "verify the correct command/API exists before calling it"
  "hallucination"   → "run the code and read actual output before claiming success"
  "missing context" → "grep/read relevant files to confirm assumptions before editing"

Produce a JSON object:
{{
  "name": "<snake_case skill name for the Act Agent, ≤40 chars>",
  "document": "<1-2 sentences: when the Act Agent should apply this skill>",
  "keywords": ["<4-8 trigger terms matching task context where this error occurs>"],
  "summary": "<≤120 chars: when/why this gene activates for the Act Agent>",
  "strategy": [
    "<imperative step 1 the Act Agent should take, ≤130 chars>",
    "<imperative step 2>",
    "<imperative step 3>",
    "<imperative step 4, optional>",
    "<imperative step 5, optional>"
  ],
  "avoid": [
    "<concrete failure pattern 1 to avoid, ≤110 chars>",
    "<concrete failure pattern 2>",
    "<concrete failure pattern 3>",
    "<optional 4th avoid>"
  ]
}}
"""


def load_ca_skills(ca_dir: Path) -> list[dict]:
    skills = []
    for skill_dir in sorted(ca_dir.iterdir()):
        if not skill_dir.is_dir():
            continue
        skill_file = skill_dir / "skill.json"
        if not skill_file.exists():
            continue
        try:
            skill = json.loads(skill_file.read_text())
            skills.append(skill)
        except Exception as e:
            logger.warning("Failed to load %s: %s", skill_file, e)
    return skills


def extract_obs_snippets(history: list[dict], max_snippets: int = 3) -> str:
    snippets = []
    for entry in history:
        if entry.get("type") == "NOPE" and entry.get("observation"):
            obs = entry["observation"]
            # Trim to first meaningful line
            first_meaningful = next(
                (l.strip() for l in obs.splitlines() if len(l.strip()) > 20),
                obs[:150]
            )
            snippets.append(f"  - {first_meaningful[:200]}")
            if len(snippets) >= max_snippets:
                break
    return "\n".join(snippets) if snippets else "  (no observation snippets)"


def translate_with_llm(ca_skill: dict, llm) -> dict | None:
    procedure = ca_skill.get("analysis_procedure", "")[:500]
    example = ca_skill.get("example", "")[:300]
    obs_snippets = extract_obs_snippets(ca_skill.get("history", []))
    n_obs = len([h for h in ca_skill.get("history", []) if h.get("type") == "NOPE"])

    prompt = _TRANSLATE_PROMPT.format(
        ca_name=ca_skill["name"],
        error_types=", ".join(ca_skill.get("applicable_error_types", [])),
        procedure=procedure,
        example=example,
        n_obs=n_obs,
        obs_snippets=obs_snippets,
    )

    result = llm.extract_json(prompt, system=_TRANSLATE_SYSTEM)
    if not isinstance(result, dict):
        logger.warning("LLM returned invalid JSON for skill %s", ca_skill["name"])
        return None
    return result


def build_act_skill(translated: dict, ca_skill: dict) -> dict:
    """Package translated gene data into full Act Agent skill format."""
    name = translated.get("name", ca_skill["name"])
    raw_id = f"e17_{name}_{ca_skill['skill_id']}"
    asset_id = hashlib.md5(raw_id.encode()).hexdigest()[:16]
    now = datetime.now(timezone.utc).isoformat()

    return {
        "name": name,
        "document": translated.get("document", f"CA-derived skill for {ca_skill['name']}"),
        "content": "\n".join(
            f"{i+1}. {s}" for i, s in enumerate(translated.get("strategy", []))
        ),
        "actions": ["bash", "file_read", "file_edit"],
        "metadata": {
            "skill_type": "ca_derived",
            "source_ca_skill": ca_skill["skill_id"],
            "source_error_types": ca_skill.get("applicable_error_types", []),
            "ca_observations": len([h for h in ca_skill.get("history", []) if h.get("type") == "NOPE"]),
            "created_at": now,
            "modified_at": now,
        },
        "gene": {
            "keywords": translated.get("keywords", []),
            "summary": translated.get("summary", ""),
            "strategy": translated.get("strategy", []),
            "avoid": translated.get("avoid", []),
            "asset_id": asset_id,
        },
    }


def mock_translate(ca_skill: dict) -> dict:
    """Deterministic mock translation for --mock mode."""
    name = ca_skill["name"].replace("_analysis", "_prevention")
    return {
        "name": name,
        "document": f"[mock] Act Agent preventive skill derived from CA {ca_skill['name']}",
        "keywords": ca_skill.get("applicable_error_types", ["error"])[:5],
        "summary": f"[mock] Prevent {ca_skill['name']} failures.",
        "strategy": [
            "Step 1: Verify environment before editing code.",
            "Step 2: Run targeted tests after each change.",
            "Step 3: Re-read task description if stuck.",
        ],
        "avoid": [
            "Do not edit code without understanding the root cause.",
            "Do not ignore environment errors.",
        ],
    }


def main():
    ap = argparse.ArgumentParser(description="Translate CA skills → Act Agent Gene skills")
    ap.add_argument("--ca-skills-dir", default="data/critical_agent_skills")
    ap.add_argument("--base-library", default="data/skills/library_diverse.json")
    ap.add_argument("--output", default="data/skills/library_e17.json")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    ca_dir = Path(args.ca_skills_dir)
    if not ca_dir.exists():
        logger.error("CA skills dir not found: %s", ca_dir)
        sys.exit(1)

    base_lib_path = Path(args.base_library)
    if not base_lib_path.exists():
        logger.error("Base library not found: %s", base_lib_path)
        sys.exit(1)

    # Load CA skills
    ca_skills = load_ca_skills(ca_dir)
    logger.info("Loaded %d CA skills from %s", len(ca_skills), ca_dir)
    if not ca_skills:
        logger.error("No CA skills found — run critical agent pipeline first")
        sys.exit(1)

    # Load base library
    library = json.loads(base_lib_path.read_text())
    if isinstance(library, dict):
        skill_list = library.get("skills", library)
    else:
        skill_list = library
    logger.info("Base library: %d skills from %s", len(skill_list), base_lib_path)

    # Setup LLM
    if args.mock:
        logger.info("Mock mode — no LLM calls")
        translate_fn = lambda sk: mock_translate(sk)
    else:
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        llm_cfg = cfg["llm"]["critical_agent"]
        from mica.skills.llm_client import LLMClient
        raw_model = llm_cfg.get("model", "Qwen3.6-35B-A3B")
        model = raw_model.split("/", 1)[-1] if "/" in raw_model else raw_model
        llm = LLMClient(
            model=model,
            base_url=llm_cfg.get("base_url", "http://localhost:8000/v1"),
            api_key=llm_cfg.get("api_key", "token-mica"),
            max_tokens=1024,
            temperature=0.0,
        )
        translate_fn = lambda sk: translate_with_llm(sk, llm)

    # Translate each CA skill
    new_skills = []
    for ca_skill in ca_skills:
        logger.info("Translating CA skill: %s (%d observations)",
                    ca_skill["skill_id"],
                    len([h for h in ca_skill.get("history", []) if h.get("type") == "NOPE"]))
        translated = translate_fn(ca_skill)
        if translated is None:
            logger.warning("  → translation failed, skipping")
            continue
        act_skill = build_act_skill(translated, ca_skill)
        new_skills.append(act_skill)
        logger.info("  → produced Act Agent skill: '%s'", act_skill["name"])
        logger.info("     keywords: %s", act_skill["gene"]["keywords"])
        logger.info("     avoid[0]: %s", act_skill["gene"]["avoid"][0] if act_skill["gene"]["avoid"] else "")

    if not new_skills:
        logger.error("No skills translated — check LLM connection")
        sys.exit(1)

    # Merge into library (avoid duplicates by name)
    existing_names = {s.get("name") for s in skill_list}
    added = 0
    for sk in new_skills:
        if sk["name"] in existing_names:
            logger.info("Skill '%s' already exists — skipping duplicate", sk["name"])
        else:
            skill_list.append(sk)
            existing_names.add(sk["name"])
            added += 1

    logger.info("Added %d new CA-derived skills. Total library: %d", added, len(skill_list))

    # Write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(skill_list, indent=2, ensure_ascii=False))
    logger.info("Saved E17 library → %s", out_path)

    # Print summary
    print("\n" + "="*60)
    print("E17 Library Build Summary")
    print("="*60)
    print(f"  Base library  : {len(skill_list) - added} skills ({base_lib_path.name})")
    print(f"  CA skills in  : {len(ca_skills)}")
    print(f"  New skills    : {added}")
    print(f"  Total         : {len(skill_list)} skills")
    print(f"  Output        : {out_path}")
    print()
    for sk in new_skills:
        print(f"  + {sk['name']}")
        for av in sk["gene"]["avoid"]:
            print(f"    AVOID: {av}")
    print("="*60)


if __name__ == "__main__":
    main()
