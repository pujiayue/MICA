"""MI Knowledge Base — progressive disclosure with FAISS vector retrieval.

File layout (under knowledge_base_root/):
    papers/
        {venue}_{year}/           e.g. iclr_2024/
            {paper_id}/
                meta.json         paper_id, title, venue, year, url, topic_tags, has_script
                abstract.md       [level 1] title + abstract + key findings (≤300 words)
                method.md         [level 2] introduction + method full text
                script.md         [level 3, optional] vLLM-Hook implementation notes
    papers_meta.json              flat list of all meta.json entries (cache)
    index.faiss                   FAISS flat-IP index over abstract embeddings (cache)
    index_ids.json                paper_id order matching the FAISS index rows (cache)

Usage:
    kb = MIKnowledgeBase("knowledge_base")
    results = kb.search("attention head attribution", top_k=5)
    abstract = kb.get_abstract(results[0].paper_id)
    method   = kb.get_method(results[0].paper_id)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("mirca.knowledge_base")


@dataclass
class PaperSummary:
    paper_id: str
    title: str
    venue: str
    year: int
    topic_tags: list[str]
    abstract_snippet: str   # ≤200 chars, no method content
    has_method: bool
    has_script: bool
    url: str = ""


class MIKnowledgeBase:
    """Progressive-disclosure knowledge base for MI research papers.

    Search returns only title + abstract snippet (level 1).
    Full method text is gated behind an explicit get_method() call (level 2).
    """

    def __init__(
        self,
        root_dir: str | Path = "knowledge_base",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.root = Path(root_dir)
        self.papers_dir = self.root / "papers"
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self._embedding_model_name = embedding_model
        self._embedder = None
        self._index = None
        self._index_ids: list[str] = []
        self._papers: dict[str, PaperSummary] = {}  # paper_id → summary
        self._load_all()

    # ── Public API ────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[PaperSummary]:
        """FAISS semantic/text-feature search, with keyword fallback on hard failure."""
        if not self._papers:
            return []
        try:
            return self._semantic_search(query, top_k)
        except Exception as exc:
            logger.warning("Semantic search failed (%s), using keyword fallback", exc)
            return self._keyword_search(query, top_k)

    def get_abstract(self, paper_id: str) -> str:
        """Return abstract.md full text (level 1)."""
        path = self._find_file(paper_id, "abstract.md")
        if path is None:
            return f"[abstract not found for paper_id={paper_id}]"
        return path.read_text(encoding="utf-8")

    def get_method(self, paper_id: str) -> str:
        """Return method.md full text (level 2 disclosure)."""
        path = self._find_file(paper_id, "method.md")
        if path is None:
            return f"[method not found for paper_id={paper_id}]"
        return path.read_text(encoding="utf-8")

    def get_script(self, paper_id: str) -> str | None:
        """Return script.md text (level 3 disclosure), or None if absent."""
        path = self._find_file(paper_id, "script.md")
        if path is None:
            return None
        return path.read_text(encoding="utf-8")

    def list_topics(self) -> list[str]:
        """Return sorted list of all unique topic_tags across all papers."""
        tags: set[str] = set()
        for paper in self._papers.values():
            tags.update(paper.topic_tags)
        return sorted(tags)

    def get_paper(self, paper_id: str) -> PaperSummary | None:
        return self._papers.get(paper_id)

    def all_papers(self) -> list[PaperSummary]:
        return list(self._papers.values())

    def add_paper(
        self,
        paper_id: str,
        title: str,
        venue: str,
        year: int,
        abstract: str,
        topic_tags: list[str],
        method: str = "",
        script: str | None = None,
        url: str = "",
    ) -> None:
        """Add or overwrite a paper in the knowledge base and rebuild the index."""
        venue_year = f"{venue.lower()}_{year}"
        paper_dir = self.papers_dir / venue_year / paper_id
        paper_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "paper_id": paper_id,
            "title": title,
            "venue": venue,
            "year": year,
            "url": url,
            "topic_tags": topic_tags,
            "has_script": script is not None,
        }
        (paper_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        (paper_dir / "abstract.md").write_text(f"# {title}\n\n{abstract}\n", encoding="utf-8")
        if method:
            (paper_dir / "method.md").write_text(
                f"# {title} — Method\n\n{method}\n", encoding="utf-8"
            )
        if script is not None:
            (paper_dir / "script.md").write_text(
                f"# {title} — vLLM-Hook Script\n\n{script}\n", encoding="utf-8"
            )

        self._load_all()
        logger.info("Added paper %s (%s %d) to knowledge base", paper_id, venue, year)

    def build_faiss_index(self) -> None:
        """(Re)build FAISS flat-IP index from all paper abstracts and cache to disk."""
        if not self._papers:
            logger.warning("No papers loaded — FAISS index not built")
            return
        embedder = self._get_embedder()
        papers = list(self._papers.values())
        corpus = [f"{p.title} {p.abstract_snippet}" for p in papers]
        import numpy as np
        embeddings = embedder.encode(corpus, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype("float32")

        import faiss
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)

        faiss.write_index(index, str(self.root / "index.faiss"))
        ids = [p.paper_id for p in papers]
        (self.root / "index_ids.json").write_text(json.dumps(ids))
        self._index = index
        self._index_ids = ids
        logger.info("Built FAISS index with %d papers (dim=%d)", len(papers), dim)

    # ── Tool definitions for ProbeToolRegistry ────────────────────────────────

    def get_tool_definitions(self) -> list[dict]:
        """Return OpenAI function-calling tool definitions for this knowledge base."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_papers",
                    "description": (
                        "Search MI papers by topic query. Returns title + abstract only "
                        "(level 1 disclosure). Call get_paper_method for full method text."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Topic or concept to search"},
                            "top_k": {"type": "integer", "default": 5,
                                      "description": "Number of results to return"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_paper_method",
                    "description": "Get introduction + method section of a specific paper (level 2).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "paper_id": {"type": "string", "description": "paper_id from search results"},
                        },
                        "required": ["paper_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_paper_script",
                    "description": "Get vLLM-Hook implementation script for a paper (level 3, if available).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "paper_id": {"type": "string", "description": "paper_id from search results"},
                        },
                        "required": ["paper_id"],
                    },
                },
            },
        ]

    def dispatch_tool_call(self, tool_name: str, args: dict[str, Any]) -> Any:
        """Execute a tool call by name (for use from ProbeToolRegistry or agent loops)."""
        if tool_name == "search_papers":
            results = self.search(args["query"], top_k=args.get("top_k", 5))
            return [
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "venue": p.venue,
                    "year": p.year,
                    "topic_tags": p.topic_tags,
                    "abstract_snippet": p.abstract_snippet[:200],
                    "has_method": p.has_method,
                    "has_script": p.has_script,
                }
                for p in results
            ]
        elif tool_name == "get_paper_method":
            return self.get_method(args["paper_id"])
        elif tool_name == "get_paper_script":
            result = self.get_script(args["paper_id"])
            return result or "[no script available for this paper]"
        else:
            raise ValueError(f"Unknown KB tool: {tool_name!r}")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_all(self) -> None:
        """Scan papers/ directory and populate self._papers, then try to load FAISS."""
        self._papers = {}
        for venue_year_dir in self.papers_dir.iterdir():
            if not venue_year_dir.is_dir():
                continue
            for paper_dir in venue_year_dir.iterdir():
                if not paper_dir.is_dir():
                    continue
                meta_file = paper_dir / "meta.json"
                abstract_file = paper_dir / "abstract.md"
                if not meta_file.exists() or not abstract_file.exists():
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    abstract_text = abstract_file.read_text(encoding="utf-8")
                    snippet = " ".join(abstract_text.split())[:200]
                    self._papers[meta["paper_id"]] = PaperSummary(
                        paper_id=meta["paper_id"],
                        title=meta.get("title", ""),
                        venue=meta.get("venue", ""),
                        year=meta.get("year", 0),
                        topic_tags=meta.get("topic_tags", []),
                        abstract_snippet=snippet,
                        has_method=(paper_dir / "method.md").exists(),
                        has_script=(paper_dir / "script.md").exists(),
                        url=meta.get("url", ""),
                    )
                except Exception as exc:
                    logger.warning("Failed to load paper from %s: %s", paper_dir, exc)

        self._try_load_faiss_index()
        logger.debug("Knowledge base loaded: %d papers", len(self._papers))

    def _try_load_faiss_index(self) -> None:
        index_path = self.root / "index.faiss"
        ids_path = self.root / "index_ids.json"
        if not index_path.exists() or not ids_path.exists():
            return
        # The historical cache was built with a sentence-transformer.  The
        # offline production protocol uses deterministic hashing features, so
        # mixing that query encoder with the old cache would be invalid. Rebuild
        # an exact ephemeral FAISS index in _semantic_search instead.
        if os.environ.get("MIRCA_KB_EMBED_BACKEND", "hashing") == "hashing":
            self._index = None
            self._index_ids = []
            logger.info("Using offline hashing + FAISS for MI paper search")
            return
        try:
            import faiss
            self._index = faiss.read_index(str(index_path))
            self._index_ids = json.loads(ids_path.read_text())
        except Exception as exc:
            logger.warning("Could not load FAISS index: %s", exc)
            self._index = None
            self._index_ids = []

    def _find_file(self, paper_id: str, filename: str) -> Path | None:
        for venue_year_dir in self.papers_dir.iterdir():
            if not venue_year_dir.is_dir():
                continue
            candidate = venue_year_dir / paper_id / filename
            if candidate.exists():
                return candidate
        return None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder

    def _semantic_search(self, query: str, top_k: int) -> list[PaperSummary]:
        import numpy as np

        if self._index is None or len(self._index_ids) == 0:
            # No compatible cache: build an exact ephemeral FAISS index using
            # the same offline encoder for corpus and query.
            from mirca.skills.embedding_service import FAISSIndex, make_embedding_service

            papers = list(self._papers.values())
            corpus = [f"{p.title} {p.abstract_snippet}" for p in papers]
            index = FAISSIndex(
                make_embedding_service(
                    mock=False,
                    backend=os.environ.get("MIRCA_KB_EMBED_BACKEND", "hashing"),
                )
            )
            index.build(corpus)
            return [papers[i] for i, _ in index.search(query, top_k=top_k)]
        else:
            embedder = self._get_embedder()
            q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
            import faiss
            faiss.normalize_L2(q_emb)
            scores, indices = self._index.search(q_emb, min(top_k, len(self._index_ids)))
            results = []
            for i in indices[0]:
                if i >= 0 and i < len(self._index_ids):
                    pid = self._index_ids[i]
                    if pid in self._papers:
                        results.append(self._papers[pid])
            return results

    def _keyword_search(self, query: str, top_k: int) -> list[PaperSummary]:
        query_words = query.lower().split()
        scored: list[tuple[int, PaperSummary]] = []
        for paper in self._papers.values():
            text = f"{paper.title} {paper.abstract_snippet} {' '.join(paper.topic_tags)}".lower()
            score = sum(1 for w in query_words if w in text)
            scored.append((score, paper))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:top_k]]
