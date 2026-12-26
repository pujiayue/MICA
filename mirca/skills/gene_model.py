"""Gene data model: compact, control-dense experience object for Act Agent injection.

Inspired by EvoMap / GEP protocol (Wang, Ren, Zhang. arXiv:2604.15097).
Key insight: model decisions are driven by control density, not document completeness.
Gene (~230 tokens) outperforms Skill (~2500 tokens) because:
  - strategy gives ordered control steps, not background prose
  - avoid gives explicit AVOID warnings, which are the highest-signal elements
  - keywords enable fast signal matching at retrieval time
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional


MAX_KEYWORD_LEN = 40
MAX_SUMMARY_LEN = 150
MAX_STRATEGY_STEP_LEN = 140
MAX_AVOID_LEN = 120
MAX_STRATEGY_STEPS = 6
MAX_AVOID_ITEMS = 4
MAX_KEYWORDS = 8


@dataclass
class Gene:
    """
    Compact control-dense strategy object injected into Act Agent at test time.

    Fields (GEP protocol v1):
      keywords   — 3–8 trigger terms for signal matching (substring / alias)
      summary    — 1-sentence description of when/why this gene activates
      strategy   — 3–6 ordered executable steps (imperative, concise)
      avoid      — 1–4 explicit AVOID warnings (failure-derived, concrete)
      asset_id   — SHA-256 content hash for reproducibility
    """

    keywords: list[str]
    summary: str
    strategy: list[str]
    avoid: list[str] = field(default_factory=list)
    asset_id: str = ""

    def __post_init__(self) -> None:
        self.keywords = [k[:MAX_KEYWORD_LEN] for k in self.keywords[:MAX_KEYWORDS]]
        self.summary = self.summary[:MAX_SUMMARY_LEN]
        self.strategy = [s[:MAX_STRATEGY_STEP_LEN] for s in self.strategy[:MAX_STRATEGY_STEPS]]
        self.avoid = [a[:MAX_AVOID_LEN] for a in self.avoid[:MAX_AVOID_ITEMS]]
        if not self.asset_id:
            self.asset_id = self._compute_hash()

    def _compute_hash(self) -> str:
        content = json.dumps({
            "keywords": self.keywords,
            "summary": self.summary,
            "strategy": self.strategy,
            "avoid": self.avoid,
        }, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def format_for_injection(self, name: str = "", avoid_only: bool = False) -> str:
        """Render Gene as compact injection block (~150-300 chars).

        Target: ≤350 chars total so 3 injected genes stay under 1050 chars,
        leaving ample room within the 32K token context budget.

        Args:
            avoid_only: If True, only render the AVOID bullets (ablation mode).
                        ~80-100 chars vs ~300 for full gene. Used by E9b ablation.
        """
        if avoid_only:
            if not self.avoid:
                return ""
            lines = []
            if name:
                lines.append(f"### {name} (pitfalls)")
            lines.append("AVOID:")
            for item in self.avoid:
                lines.append(f"- {item}")
            return "\n".join(lines)

        lines = []
        if name:
            lines.append(f"### {name}")
        lines.append(f"Keywords: {', '.join(self.keywords)}")
        lines.append(f"Summary: {self.summary}")
        lines.append("Strategy:")
        for i, step in enumerate(self.strategy, 1):
            lines.append(f"{i}. {step}")
        if self.avoid:
            lines.append("AVOID:")
            for item in self.avoid:
                lines.append(f"- {item}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "keywords": self.keywords,
            "summary": self.summary,
            "strategy": self.strategy,
            "avoid": self.avoid,
            "asset_id": self.asset_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Gene":
        g = cls(
            keywords=data.get("keywords", []),
            summary=data.get("summary", ""),
            strategy=data.get("strategy", []),
            avoid=data.get("avoid", []),
            asset_id=data.get("asset_id", ""),
        )
        return g

    @classmethod
    def parse_from_skill(cls, name: str, document: str, content: str) -> "Gene":
        """Heuristic extraction from CodingSkill fields (no LLM required).

        Used as fallback when no LLM-distilled Gene is available.
        Quality is lower than LLM distillation but still better than
        injecting the full document+content.
        """
        keywords = _extract_keywords(name, document)
        summary = _extract_summary(document)
        strategy = _extract_strategy_steps(content)
        avoid = _extract_avoid(content)
        return cls(keywords=keywords, summary=summary, strategy=strategy, avoid=avoid)


# ---------------------------------------------------------------------------
# Heuristic parsers
# ---------------------------------------------------------------------------

def _extract_keywords(name: str, document: str) -> list[str]:
    """Extract trigger keywords from skill name (snake_case → words)."""
    words = [w for w in re.split(r"[_\s]+", name.lower()) if len(w) >= 3]
    # add a few domain words from document
    doc_words = re.findall(r"\b[a-z_]{4,20}\b", document.lower())
    freq: dict[str, int] = {}
    for w in doc_words:
        if w not in {"this", "skill", "when", "with", "that", "from", "your",
                     "have", "will", "been", "also", "each", "they", "apply"}:
            freq[w] = freq.get(w, 0) + 1
    top_doc = sorted(freq, key=lambda k: -freq[k])[:4]
    seen: set[str] = set()
    result = []
    for w in words + top_doc:
        if w not in seen:
            seen.add(w)
            result.append(w)
    return result[:MAX_KEYWORDS]


def _extract_summary(document: str) -> str:
    """Take first sentence of document as summary."""
    doc = document.strip()
    # Cut at first sentence boundary
    m = re.search(r"[.!?]", doc)
    if m and m.start() < MAX_SUMMARY_LEN:
        return doc[: m.start() + 1]
    return doc[:MAX_SUMMARY_LEN]


def _extract_strategy_steps(content: str) -> list[str]:
    """Extract numbered steps from content, stripping MI/header boilerplate."""
    # Skip ## headers and MI sections
    _SKIP_HEADERS = (
        "## mi insight", "## mi signal", "## when to apply",
        "## steps", "## avoid", "## pitfall",
    )
    steps: list[str] = []
    in_skip = False
    for line in content.split("\n"):
        stripped = line.strip().lower()
        if any(stripped.startswith(h) for h in _SKIP_HEADERS):
            in_skip = "avoid" in stripped or "pitfall" in stripped
            continue
        elif stripped.startswith("## ") and in_skip:
            in_skip = False
        if in_skip:
            continue
        m = re.match(r"^\s*(\d+)[.)]\s+(.+)", line)
        if m:
            step_text = m.group(2).strip()
            if 10 <= len(step_text) <= MAX_STRATEGY_STEP_LEN:
                steps.append(step_text)
            elif len(step_text) > MAX_STRATEGY_STEP_LEN:
                steps.append(step_text[:MAX_STRATEGY_STEP_LEN])
    if not steps:
        # fallback: split on bullet points
        for line in content.split("\n"):
            m = re.match(r"^\s*[-*]\s+(.+)", line)
            if m:
                t = m.group(1).strip()
                if 10 <= len(t) <= MAX_STRATEGY_STEP_LEN:
                    steps.append(t)
    return steps[:MAX_STRATEGY_STEPS]


def _extract_avoid(content: str) -> list[str]:
    """Extract AVOID / pitfall bullets from content."""
    avoids: list[str] = []
    in_avoid = False
    for line in content.split("\n"):
        stripped = line.strip().lower()
        if any(kw in stripped for kw in ("## avoid", "## pitfall", "anti-pattern")):
            in_avoid = True
            continue
        elif stripped.startswith("## ") and in_avoid:
            in_avoid = False
        if in_avoid:
            m = re.match(r"^\s*[-*\d.]+\s+(.+)", line)
            if m:
                t = m.group(1).strip()
                if 10 <= len(t) <= MAX_AVOID_LEN:
                    avoids.append(t)
        # also catch inline AVOID: prefix
        elif re.match(r"^\s*[-*]?\s*AVOID[:\s]", line, re.IGNORECASE):
            t = re.sub(r"^\s*[-*]?\s*AVOID[:\s]+", "", line, flags=re.IGNORECASE).strip()
            if 10 <= len(t) <= MAX_AVOID_LEN:
                avoids.append(t)
    return avoids[:MAX_AVOID_ITEMS]


# ---------------------------------------------------------------------------
# LLM distillation prompt helpers (used by distill_skills_to_genes.py)
# ---------------------------------------------------------------------------

DISTILL_SYSTEM = """\
You are a Gene distiller. Convert a verbose procedural Skill into a compact Gene object
that provides maximum control density to an AI agent at test time.

Gene principles (from arXiv:2604.15097):
- keywords: 3-8 short trigger terms the agent will encounter in the task
- summary: 1 sentence (≤120 chars), when/why this gene activates
- strategy: 3-6 imperative steps, each ≤130 chars, NO background prose, NO MI jargon
- avoid: 2-4 AVOID warnings derived from known failure patterns, each ≤110 chars

Critical: strategy steps must be action verbs. No "overview", no "understand", no "consider".
AVOID items must be concrete, specific (not generic platitudes).

Output ONLY valid JSON, no markdown fences.
"""

DISTILL_PROMPT = """\
Skill name: {name}
Document (when to use): {document}
Content (steps/procedure): {content}

Distill into Gene JSON with fields: keywords, summary, strategy, avoid.
"""
