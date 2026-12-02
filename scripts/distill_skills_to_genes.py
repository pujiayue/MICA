"""Distill existing CodingSkills → Gene format using LLM (Gene Evolution Protocol).

Reads library JSON, calls the local vLLM server to distill each skill into a
compact Gene object (keywords + summary + strategy + AVOID), and writes the
Gene back into the library file alongside the original skill fields.

Usage:
    uv run python scripts/distill_skills_to_genes.py \
        [--library data/skills/library_diverse.json] \
        [--all-libraries]   # process all library*.json files
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Clear SOCKS proxy env vars so OpenAI client can reach localhost vLLM
for _v in ("all_proxy", "ALL_PROXY", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_v, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger("distill_genes")


def _load_config() -> dict:
    cfg_path = Path("config.yaml")
    if cfg_path.exists():
        import yaml
        return yaml.safe_load(cfg_path.read_text())
    return {}


def _get_llm_client(cfg: dict):
    from openai import OpenAI
    llm_cfg = cfg.get("llm", {})
    act_cfg = llm_cfg.get("act_agent", llm_cfg)
    base_url = act_cfg.get("base_url", "http://localhost:8000/v1")
    if not base_url.endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"
    api_key = act_cfg.get("api_key", "dummy")
    return OpenAI(base_url=base_url, api_key=api_key)


def distill_one(client, model: str, name: str, document: str, content: str) -> dict | None:
    """Call LLM to distill a skill into Gene fields. Returns dict or None on failure."""
    from mica.skills.gene_model import DISTILL_SYSTEM, DISTILL_PROMPT

    prompt = DISTILL_PROMPT.format(name=name, document=document[:400], content=content[:800])
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": DISTILL_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = resp.choices[0].message.content.strip()
        # strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        return data
    except Exception as e:
        log.warning("LLM distill failed for '%s': %s", name, e)
        return None


def process_library(lib_path: Path, client, model: str, force: bool) -> int:
    """Distill all skills in lib_path. Returns count of genes written."""
    from mica.skills.skill_model import SkillLibrary
    from mica.skills.gene_model import Gene

    lib = SkillLibrary.load(lib_path)
    updated = 0

    for skill in lib.skills:
        if skill.gene is not None and not force:
            log.debug("Skip '%s' (gene already present)", skill.name)
            continue

        log.info("Distilling: %s", skill.name)
        gene_data = distill_one(client, model, skill.name, skill.document, skill.content)

        if gene_data is None:
            # Fallback to heuristic extraction
            log.info("  → using heuristic fallback for '%s'", skill.name)
            gene = Gene.parse_from_skill(skill.name, skill.document, skill.content)
        else:
            try:
                gene = Gene(
                    keywords=list(gene_data.get("keywords", []))[:8],
                    summary=str(gene_data.get("summary", ""))[:150],
                    strategy=[str(s)[:140] for s in gene_data.get("strategy", [])[:6]],
                    avoid=[str(a)[:120] for a in gene_data.get("avoid", [])[:4]],
                )
                log.info("  → LLM gene: %d steps, %d avoids", len(gene.strategy), len(gene.avoid))
            except Exception as e:
                log.warning("  Gene parse error: %s — using heuristic", e)
                gene = Gene.parse_from_skill(skill.name, skill.document, skill.content)

        skill.gene = gene
        updated += 1
        time.sleep(0.3)  # rate limit

    lib.save(lib_path)
    log.info("Saved %d genes → %s", updated, lib_path)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Skills to Gene format")
    parser.add_argument("--library", default="data/skills/library_diverse.json")
    parser.add_argument("--all-libraries", action="store_true",
                        help="Process all data/skills/library*.json files")
    parser.add_argument("--force", action="store_true",
                        help="Re-distill even if gene already present")
    args = parser.parse_args()

    cfg = _load_config()

    try:
        client = _get_llm_client(cfg)
    except Exception as e:
        log.error("Failed to create LLM client: %s", e)
        sys.exit(1)

    # Derive model from config
    act_cfg = cfg.get("llm", {}).get("act_agent", cfg.get("llm", {}))
    model = act_cfg.get("model", "Qwen3").replace("openai/", "")

    lib_paths: list[Path] = []
    if args.all_libraries:
        lib_paths = sorted(Path("data/skills").glob("library*.json"))
    else:
        lib_paths = [Path(args.library)]

    total = 0
    for lib_path in lib_paths:
        if not lib_path.exists():
            log.warning("Not found: %s", lib_path)
            continue
        log.info("\n── Distilling %s ──", lib_path)
        total += process_library(lib_path, client, model, args.force)

    print(f"\nDone. {total} genes written across {len(lib_paths)} librar(y/ies).")


if __name__ == "__main__":
    main()
