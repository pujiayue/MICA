"""Collect MI papers and populate the knowledge base.

Primary source: arXiv API (no key required, stable).
  - Curated seed list of well-known MI papers (by arXiv ID)
  - Keyword discovery search per topic

Fallback source: Semantic Scholar (set S2_API_KEY env var for 10 req/s).

Usage:
    # Seed well-known papers (fast, ~30 papers, always run first)
    uv run python scripts/collect_papers.py --seed --output knowledge_base

    # Discovery search for each topic (slower, ~20-30 additional papers)
    uv run python scripts/collect_papers.py --discover --output knowledge_base

    # Both (recommended first run)
    uv run python scripts/collect_papers.py --batch --output knowledge_base

    # Single arXiv query
    uv run python scripts/collect_papers.py --arxiv-query "induction heads" --limit 10

    # Build FAISS index after collection
    uv run python scripts/collect_papers.py --build-index
"""

import argparse
import json
import logging
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("collect_papers")

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# ── Curated seed list ──────────────────────────────────────────────────────────
# Well-known MI papers by arXiv ID → topic_tags
# Each entry: (arxiv_id, [topic_tags])
SEED_PAPERS: list[tuple[str, list[str]]] = [
    # Attention / Induction Heads
    ("2209.11895", ["attention", "induction_heads", "circuits"]),    # In-context Learning and Induction Heads
    ("2005.00928", ["attention"]),                                   # Attention is Not Only a Weight
    ("2112.09118", ["attention"]),                                   # Do Vision Transformers See Like CNNs
    # Circuits
    ("2211.00593", ["circuits", "attention"]),        # Interpretability in the Wild (IOI)
    ("2304.14997", ["circuits"]),                     # Towards Automated Circuit Discovery (ACDC)
    ("2301.05217", ["circuits", "attention"]),        # Progress measures for grokking
    ("2305.00586", ["circuits"]),                     # Successor Heads
    # Hidden States / Probing
    ("2202.12719", ["hidden_states"]),                # Probing as Quantification of the Inductive Bias
    ("2010.02695", ["hidden_states"]),                # Emergent World Representations (probing)
    ("2304.01210", ["hidden_states"]),                # Finding Neurons in a Haystack
    ("2406.11323", ["hidden_states"]),                # Not All Language Model Features Are Linear
    # Logits / Lens
    ("2303.08112", ["logits"]),                       # Tuned Lens
    ("2310.13220", ["logits", "hidden_states"]),      # Interpreting GPT-4's Generation Uncertainty
    # Sparse Autoencoders
    ("2209.10652", ["sparse_autoencoders", "hidden_states"]),  # Toy Models of Superposition
    ("2406.04093", ["sparse_autoencoders"]),          # Scaling and evaluating sparse autoencoders (OpenAI)
    ("2408.05147", ["sparse_autoencoders"]),          # Gemma Scope: Open Sparse Autoencoders
    ("2404.16014", ["sparse_autoencoders"]),          # Improving Dictionary Learning with Gated SAE
    # Activation Steering / Representation Engineering
    ("2310.01405", ["activation_steering", "hidden_states"]),  # Representation Engineering
    ("2308.10248", ["activation_steering"]),          # Steering Language Models With Activation Engineering
    ("2202.05262", ["activation_steering", "hidden_states"]),  # Locating and Editing Factual Associations (ROME)
    ("2310.15916", ["activation_steering"]),          # In-context Vectors
    # Agent Failure Analysis
    ("2401.05459", ["agent_failure"]),                # Can LLM-Based Agents Effectively Catch Bugs?
    ("2403.09893", ["agent_failure"]),                # AgentBench: Evaluating LLMs as Agents
    ("2406.12814", ["agent_failure"]),                # On the Resilience of Multi-Agent Systems with Large Language Models
    ("2407.01502", ["agent_failure"]),                # Failure Analysis of LLM Agent
    # Broader MI foundations
    ("2209.11895", ["attention", "induction_heads"]), # duplicate guard handled in save
    ("2312.09390", ["circuits", "hidden_states"]),    # Mechanistic Interpretability of LLMs in Agent Tasks
    ("2310.11510", ["hidden_states", "activation_steering"]),  # Linear Representations of Sentiment in LLMs
    ("2406.07839", ["circuits"]),                     # Sparse Feature Circuits
    ("2209.14687", ["hidden_states"]),                # Knowledge Neurons in Pretrained Transformers
    ("2401.12181", ["sparse_autoencoders", "circuits"]),  # Codebook Features
]

# ── Discovery queries ──────────────────────────────────────────────────────────
DISCOVERY_QUERIES: list[dict] = [
    # each: query_string, max_results, topic_tags_hint, date_from
    {"q": "attention head mechanistic interpretability transformer", "n": 8, "tags": ["attention"]},
    {"q": "induction heads in-context learning", "n": 5, "tags": ["attention", "induction_heads"]},
    {"q": "probing classifier language model representations hidden state", "n": 8, "tags": ["hidden_states"]},
    {"q": "logit lens tuned lens transformer prediction", "n": 5, "tags": ["logits"]},
    {"q": "sparse autoencoder monosemanticity superposition features", "n": 8, "tags": ["sparse_autoencoders"]},
    {"q": "circuit analysis transformer mechanistic", "n": 8, "tags": ["circuits"]},
    {"q": "representation engineering activation steering concept vector", "n": 8, "tags": ["activation_steering"]},
    {"q": "LLM agent failure error analysis localization", "n": 8, "tags": ["agent_failure"]},
    {"q": "causal tracing factual knowledge localization transformer", "n": 5, "tags": ["activation_steering", "circuits"]},
    {"q": "attention sink attention pattern large language model", "n": 5, "tags": ["attention"]},
]


# ── arXiv helpers ─────────────────────────────────────────────────────────────

def _parse_entry(entry: ET.Element) -> dict | None:
    ns = ARXIV_NS
    title_el = entry.find("atom:title", ns)
    abstract_el = entry.find("atom:summary", ns)
    id_el = entry.find("atom:id", ns)
    published_el = entry.find("atom:published", ns)
    if title_el is None or abstract_el is None or id_el is None:
        return None

    arxiv_url = id_el.text.strip()
    arxiv_id = arxiv_url.split("/abs/")[-1].split("v")[0]
    title = " ".join(title_el.text.split())
    abstract = " ".join(abstract_el.text.split())
    year = int(published_el.text[:4]) if published_el is not None else 0
    categories = [c.get("term", "") for c in entry.findall("atom:category", ns)]

    # Derive approximate venue
    venue = _infer_venue(arxiv_id, categories)

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "year": year,
        "venue": venue,
        "url": arxiv_url,
        "categories": categories,
    }


def _infer_venue(arxiv_id: str, categories: list[str]) -> str:
    """Rough venue inference from arXiv ID prefix (not always accurate)."""
    # We just record "arXiv" for all papers
    return "arXiv"


def arxiv_fetch_by_ids(arxiv_ids: list[str]) -> list[dict]:
    """Fetch paper metadata for a list of arXiv IDs."""
    if not arxiv_ids:
        return []
    id_list = ",".join(arxiv_ids)
    try:
        resp = requests.get(ARXIV_API, params={"id_list": id_list, "max_results": len(arxiv_ids)},
                            timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("arXiv fetch by IDs failed: %s", exc)
        return []

    root = ET.fromstring(resp.text)
    results = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        parsed = _parse_entry(entry)
        if parsed:
            results.append(parsed)
    return results


def arxiv_search(query: str, max_results: int = 8) -> list[dict]:
    """Search arXiv by abstract/title keywords."""
    params = {
        "search_query": f"abs:{query}",
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(ARXIV_API, params=params, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("arXiv search failed for %r: %s", query, exc)
        return []

    root = ET.fromstring(resp.text)
    results = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        parsed = _parse_entry(entry)
        if parsed:
            results.append(parsed)
    return results


# ── Topic classification ───────────────────────────────────────────────────────

KEYWORD_MAP: dict[str, list[str]] = {
    "attention": ["attention pattern", "attention head", "induction head", "attention sink",
                  "attention weight", "head attribution", "multi-head"],
    "induction_heads": ["induction head", "induction circuit", "in-context learning"],
    "hidden_states": ["probing", "representation", "linear probe", "hidden state",
                      "activation", "layer norm", "knowledge neuron", "world model"],
    "logits": ["logit lens", "tuned lens", "logit", "next token prediction", "token probability",
               "residual stream", "unembedding"],
    "circuits": ["mechanistic circuit", "circuit analysis", "circuit discovery",
                 "ioi", "indirect object", "functional circuit", "grokking",
                 "sparse feature circuit", "successor head"],
    "activation_steering": ["activation steering", "representation engineering",
                            "concept vector", "activation patch", "causal tracing",
                            "rome", "locate and edit", "activation addition"],
    "sparse_autoencoders": ["sparse autoencoder", "sae", "monosemanticity", "polysemanticity",
                            "superposition", "dictionary learning", "codebook feature"],
    "agent_failure": ["agent failure", "error locali", "behavioral analysis", "llm agent",
                      "failure mode", "agent benchmark", "tool use error"],
}


def classify_topics(paper: dict, hint_tags: list[str] | None = None) -> list[str]:
    text = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    tags: set[str] = set(hint_tags or [])
    for tag, keywords in KEYWORD_MAP.items():
        if any(kw in text for kw in keywords):
            tags.add(tag)
    return sorted(tags) if tags else ["general"]


# ── Storage ────────────────────────────────────────────────────────────────────

def save_paper(output_dir: Path, paper: dict, topic_tags: list[str],
               force: bool = False) -> bool:
    arxiv_id = paper["arxiv_id"].replace("/", "_")
    venue = paper.get("venue", "arXiv")
    year = paper.get("year", 0)
    venue_year = f"{venue.lower()}_{year}"
    paper_id = f"{venue.lower()}_{year}_{arxiv_id}"

    paper_dir = output_dir / "papers" / venue_year / paper_id
    meta_file = paper_dir / "meta.json"
    if meta_file.exists() and not force:
        logger.debug("Skip existing: %s", paper_id)
        return False

    paper_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "paper_id": paper_id,
        "title": paper["title"],
        "venue": venue,
        "year": year,
        "url": paper.get("url", ""),
        "arxiv_id": paper["arxiv_id"],
        "topic_tags": topic_tags,
        "has_script": False,
    }
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    abstract_text = (
        f"# {paper['title']}\n\n"
        f"**arXiv**: [{paper['arxiv_id']}]({paper.get('url', '')})"
        f"  **Year**: {year}\n\n"
        f"## Abstract\n\n{paper['abstract']}\n"
    )
    (paper_dir / "abstract.md").write_text(abstract_text, encoding="utf-8")

    logger.info("Saved %-50s  %s", paper["title"][:50], ", ".join(topic_tags))
    return True


def update_papers_meta(output_dir: Path) -> None:
    all_meta: list[dict] = []
    papers_dir = output_dir / "papers"
    if not papers_dir.exists():
        return
    for vdir in sorted(papers_dir.iterdir()):
        if not vdir.is_dir():
            continue
        for pdir in sorted(vdir.iterdir()):
            meta_file = pdir / "meta.json"
            if meta_file.exists():
                try:
                    all_meta.append(json.loads(meta_file.read_text(encoding="utf-8")))
                except Exception:
                    pass
    (output_dir / "papers_meta.json").write_text(
        json.dumps(all_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("papers_meta.json updated: %d papers total", len(all_meta))


# ── Collection strategies ──────────────────────────────────────────────────────

def collect_seed(output_dir: Path, force: bool = False) -> int:
    """Fetch all curated seed papers by arXiv ID."""
    logger.info("=== Seed collection: %d papers ===", len(SEED_PAPERS))
    # Deduplicate IDs
    seen_ids: set[str] = set()
    id_to_tags: dict[str, list[str]] = {}
    for arxiv_id, tags in SEED_PAPERS:
        if arxiv_id not in seen_ids:
            seen_ids.add(arxiv_id)
            id_to_tags[arxiv_id] = tags

    # Batch fetch in groups of 20 (arXiv limit)
    ids = list(id_to_tags.keys())
    saved = 0
    BATCH = 20
    for i in range(0, len(ids), BATCH):
        batch = ids[i:i + BATCH]
        logger.info("Fetching batch %d-%d of %d seed IDs…", i + 1, i + len(batch), len(ids))
        papers = arxiv_fetch_by_ids(batch)
        for paper in papers:
            hint_tags = id_to_tags.get(paper["arxiv_id"], [])
            tags = classify_topics(paper, hint_tags)
            if save_paper(output_dir, paper, tags, force=force):
                saved += 1
        time.sleep(3)   # polite pause between batches

    return saved


def collect_discovery(output_dir: Path, force: bool = False) -> int:
    """Run keyword-based discovery searches on arXiv."""
    logger.info("=== Discovery search: %d queries ===", len(DISCOVERY_QUERIES))
    saved = 0
    for cfg in DISCOVERY_QUERIES:
        query = cfg["q"]
        n = cfg["n"]
        hint_tags = cfg["tags"]
        logger.info("Query: %r (max %d)", query, n)
        papers = arxiv_search(query, max_results=n)
        for paper in papers:
            tags = classify_topics(paper, hint_tags)
            if save_paper(output_dir, paper, tags, force=force):
                saved += 1
        time.sleep(3)   # polite pause

    return saved


def collect_s2(output_dir: Path, query: str, venue: str, year: int,
               limit: int, force: bool = False) -> int:
    """Semantic Scholar fallback (requires S2_API_KEY for stable access)."""
    api_key = os.getenv("S2_API_KEY", "")
    if not api_key:
        logger.warning("S2_API_KEY not set — S2 collection skipped (rate limit risk)")
        return 0

    S2_API = "https://api.semanticscholar.org/graph/v1"
    fields = "paperId,title,abstract,year,venue,citationCount,url"
    headers = {"x-api-key": api_key}
    params = {"query": query, "fields": fields, "limit": min(limit, 100),
              "year": str(year), "venue": venue}
    try:
        resp = requests.get(f"{S2_API}/paper/search", params=params,
                            headers=headers, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("data", [])
    except Exception as exc:
        logger.error("S2 API error: %s", exc)
        return 0

    saved = 0
    for p in results:
        if not p.get("title") or not p.get("abstract"):
            continue
        paper = {
            "arxiv_id": p.get("externalIds", {}).get("ArXiv", p["paperId"]),
            "title": p["title"],
            "abstract": p["abstract"],
            "year": p.get("year", year),
            "venue": venue,
            "url": p.get("url", ""),
        }
        tags = classify_topics(paper)
        if save_paper(output_dir, paper, tags, force=force):
            saved += 1
        time.sleep(0.2)

    return saved


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MI papers into knowledge base")
    parser.add_argument("--output", default="knowledge_base", help="Output directory")
    parser.add_argument("--force", action="store_true", help="Overwrite existing papers")

    # Strategies
    parser.add_argument("--seed", action="store_true",
                        help="Collect curated seed papers by arXiv ID")
    parser.add_argument("--discover", action="store_true",
                        help="Run topic discovery searches on arXiv")
    parser.add_argument("--batch", action="store_true",
                        help="Run both --seed and --discover (recommended)")

    # Single query
    parser.add_argument("--arxiv-query", metavar="QUERY",
                        help="Single arXiv keyword query")
    parser.add_argument("--limit", type=int, default=10,
                        help="Max results for --arxiv-query")

    # Index
    parser.add_argument("--build-index", action="store_true",
                        help="Build FAISS index after collection")

    args = parser.parse_args()
    output_dir = Path(args.output)
    total_saved = 0

    if args.batch:
        total_saved += collect_seed(output_dir, force=args.force)
        total_saved += collect_discovery(output_dir, force=args.force)
    else:
        if args.seed:
            total_saved += collect_seed(output_dir, force=args.force)
        if args.discover:
            total_saved += collect_discovery(output_dir, force=args.force)
        if args.arxiv_query:
            papers = arxiv_search(args.arxiv_query, max_results=args.limit)
            for paper in papers:
                tags = classify_topics(paper)
                if save_paper(output_dir, paper, tags, force=args.force):
                    total_saved += 1

    if total_saved > 0 or args.batch or args.seed or args.discover:
        update_papers_meta(output_dir)

    logger.info("Done. New papers saved: %d", total_saved)

    if args.build_index:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from mica.critical_agent.knowledge_base import MIKnowledgeBase
        kb = MIKnowledgeBase(str(output_dir))
        logger.info("Building FAISS index for %d papers…", len(kb.all_papers()))
        kb.build_faiss_index()
        logger.info("FAISS index built.")


if __name__ == "__main__":
    main()
