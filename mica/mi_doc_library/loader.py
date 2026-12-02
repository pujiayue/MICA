"""MI Doc Library loader — reads Skill Doc markdown files from docs/mi_doc_library/."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False


_DOCS_ROOT = Path(__file__).resolve().parent.parent.parent / "docs" / "mi_doc_library"


@dataclass
class MIDocCard:
    """A single Skill Doc card loaded from a markdown file."""
    doc_id: str
    method_name: str
    error_types: list[str]          # primary error types
    legacy_error_types: list[str]   # backward-compat aliases
    paper: str
    compute_cost: int               # number of forward passes needed
    probes_required: list[str]      # probe tool names
    # Body sections (markdown text)
    goal: str = ""
    trigger_conditions: str = ""
    analysis_steps: str = ""
    interpretation_rules: str = ""
    feedback_template: str = ""
    # Raw full body (for LLM consumption)
    full_body: str = ""
    source_path: str = ""

    @property
    def all_error_types(self) -> list[str]:
        return list(dict.fromkeys(self.error_types + self.legacy_error_types))


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter and markdown body from a doc string."""
    fm: dict[str, Any] = {}
    body = text
    m = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    if m:
        fm_text, body = m.group(1), m.group(2).strip()
        if _YAML_AVAILABLE:
            try:
                fm = yaml.safe_load(fm_text) or {}
            except Exception:
                fm = _simple_yaml_parse(fm_text)
        else:
            fm = _simple_yaml_parse(fm_text)
    return fm, body


def _simple_yaml_parse(text: str) -> dict[str, Any]:
    """Minimal YAML parser for frontmatter when PyYAML is unavailable."""
    result: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val.startswith("[") and val.endswith("]"):
                # inline list
                items = [v.strip().strip('"').strip("'") for v in val[1:-1].split(",")]
                result[key] = [i for i in items if i]
            elif val:
                result[key] = val.strip('"').strip("'")
    return result


def _extract_section(body: str, heading: str) -> str:
    """Extract a markdown section by heading (## Heading)."""
    pattern = rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)"
    m = re.search(pattern, body, re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else ""


def load_doc_card(path: Path) -> MIDocCard | None:
    """Load a single Skill Doc markdown file into a MIDocCard."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None

    fm, body = _parse_frontmatter(text)
    if not fm.get("doc_id"):
        return None

    def _listify(v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(x) for x in v]
        if isinstance(v, str):
            return [v]
        return []

    return MIDocCard(
        doc_id=str(fm.get("doc_id", "")),
        method_name=str(fm.get("method_name", "")),
        error_types=_listify(fm.get("error_type", [])),
        legacy_error_types=_listify(fm.get("legacy_error_types", [])),
        paper=str(fm.get("paper", "")),
        compute_cost=int(fm.get("compute_cost", 1)),
        probes_required=_listify(fm.get("probes_required", [])),
        goal=_extract_section(body, "目标"),
        trigger_conditions=_extract_section(body, "触发条件"),
        analysis_steps=_extract_section(body, "分析步骤"),
        interpretation_rules=_extract_section(body, "解读规则"),
        feedback_template=_extract_section(body, "反馈模板（发给 Act Agent）"),
        full_body=body,
        source_path=str(path),
    )


def load_all_cards(docs_root: Path | None = None) -> list[MIDocCard]:
    """Load all Skill Doc cards from the docs/mi_doc_library/ directory."""
    root = docs_root or _DOCS_ROOT
    cards: list[MIDocCard] = []
    for md_file in sorted(root.rglob("*.md")):
        if md_file.name == "README.md":
            continue
        card = load_doc_card(md_file)
        if card:
            cards.append(card)
    return cards
