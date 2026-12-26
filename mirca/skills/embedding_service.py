"""Offline text encoders and an exact FAISS cosine-retrieval index."""

from __future__ import annotations

import logging
import os
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = os.environ.get(
    "MIRCA_EMBED_MODEL", "BAAI/bge-small-en-v1.5"
)
DEFAULT_EMBED_BACKEND = os.environ.get("MIRCA_EMBED_BACKEND", "hashing")
DEFAULT_EXTERNAL_FAISS_PYTHON = os.environ.get(
    "MIRCA_FAISS_PYTHON", sys.executable
)
FAISS_SIDECAR = Path(__file__).resolve().parents[2] / "scripts/faiss_flat_ip_sidecar.py"


class EmbeddingService:
    """
    Wraps a SentenceTransformer model.
    Falls back to TF-IDF vectors in MockEmbeddingService for unit tests.
    """

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None
        logger.info("EmbeddingService initialised (model=%s, lazy load)", model_name)

    @property
    def backend(self) -> str:
        return f"sentence_transformer:{self.model_name}"

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info("SentenceTransformer loaded: %s", self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return self._load().get_sentence_embedding_dimension()

    def encode(self, texts: list[str] | str, batch_size: int = 32) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.astype(np.float32)


class MockEmbeddingService:
    """Deterministic mock using random-but-reproducible vectors. No model downloads."""

    def __init__(self, dim: int = 64, **_):
        self._dim = dim

    @property
    def backend(self) -> str:
        return "mock_random"

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str] | str, **_) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**31))
            v = rng.standard_normal(self._dim).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


class DeterministicHashingEmbeddingService:
    """Stateless offline text features for reproducible cosine retrieval.

    Word unigrams/bigrams and character trigrams are hashed with BLAKE2b into
    one fixed feature space and L2-normalized.  Unlike Python's process-random
    ``hash()``, the same text has identical coordinates across machines and
    restarts.  This is the production offline default; it is not a mock and it
    never downloads a model.
    """

    _TOKEN = re.compile(r"[a-z0-9_]+")

    def __init__(self, dim: int = 4096, **_):
        if dim < 128:
            raise ValueError("hashing embedding dimension must be at least 128")
        self._dim = dim

    @property
    def backend(self) -> str:
        return f"deterministic_hashing_word_char_ngram:{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _coordinate(feature: str, dim: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
        index = int.from_bytes(digest[:8], "little") % dim
        sign = 1.0 if digest[8] & 1 else -1.0
        return index, sign

    def _encode_one(self, text: str) -> np.ndarray:
        normalized = " ".join(self._TOKEN.findall(text.lower()))
        words = normalized.split()
        features: list[tuple[str, float]] = [
            (f"w:{word}", 1.0) for word in words
        ]
        features.extend(
            (f"b:{left}_{right}", 0.75)
            for left, right in zip(words, words[1:])
        )
        compact = normalized.replace(" ", "_")
        features.extend(
            (f"c:{compact[index:index + 3]}", 0.25)
            for index in range(max(0, len(compact) - 2))
        )
        vector = np.zeros(self._dim, dtype=np.float32)
        for feature, weight in features:
            index, sign = self._coordinate(feature, self._dim)
            vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector

    def encode(self, texts: list[str] | str, **_) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._encode_one(text) for text in texts]).astype(np.float32)


class FAISSIndex:
    """
    Flat inner-product FAISS index over CodingSkills.
    Rebuilt from scratch each time skills are updated.
    """

    def __init__(
        self,
        embed_service: (
            EmbeddingService
            | MockEmbeddingService
            | DeterministicHashingEmbeddingService
        ),
    ):
        self._embed = embed_service
        self._index = None
        self._external_vectors: np.ndarray | None = None
        self._external_python = DEFAULT_EXTERNAL_FAISS_PYTHON
        self._backend = "unbuilt"
        self._texts: list[str] = []
        self._ids: list[int] = []  # position in skills list

    @property
    def backend(self) -> str:
        """Return the audited retrieval backend used by this index."""
        return self._backend

    @property
    def embedding_backend(self) -> str:
        return str(getattr(self._embed, "backend", type(self._embed).__name__))

    def _validate_external_faiss(self) -> None:
        python = Path(self._external_python)
        if not python.is_file():
            raise RuntimeError(
                "FAISS is unavailable in the current Python and the configured "
                f"MIRCA_FAISS_PYTHON does not exist: {python}"
            )
        if not FAISS_SIDECAR.is_file():
            raise RuntimeError(f"FAISS sidecar is missing: {FAISS_SIDECAR}")
        try:
            probe = subprocess.run(
                [str(python), "-c", "import faiss, numpy; print(faiss.__version__)"],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                "FAISS is unavailable both in-process and in the configured "
                f"sidecar Python {python}: {exc}"
            ) from exc
        logger.info(
            "Validated external FAISS runtime: python=%s faiss=%s",
            python,
            probe.stdout.strip(),
        )

    def _external_search(
        self, query_vectors: np.ndarray, top_k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._external_vectors is None:
            raise RuntimeError("external FAISS vectors were not initialized")
        with tempfile.TemporaryDirectory(prefix="mirca_faiss_flat_ip_") as tmp:
            tmp_dir = Path(tmp)
            vectors_path = tmp_dir / "vectors.npy"
            queries_path = tmp_dir / "queries.npy"
            result_path = tmp_dir / "result.npz"
            np.save(vectors_path, self._external_vectors, allow_pickle=False)
            np.save(
                queries_path,
                np.ascontiguousarray(query_vectors, dtype=np.float32),
                allow_pickle=False,
            )
            try:
                subprocess.run(
                    [
                        self._external_python,
                        str(FAISS_SIDECAR),
                        "--vectors",
                        str(vectors_path),
                        "--queries",
                        str(queries_path),
                        "--top-k",
                        str(top_k),
                        "--output",
                        str(result_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"external FAISS IndexFlatIP search failed: {exc}") from exc
            if not result_path.is_file():
                raise RuntimeError("external FAISS sidecar produced no result artifact")
            with np.load(result_path, allow_pickle=False) as result:
                return result["scores"].copy(), result["indices"].copy()

    def build(self, texts: list[str]) -> None:
        if not texts:
            self._index = None
            self._external_vectors = None
            self._backend = "empty"
            self._texts = []
            return
        vecs = np.ascontiguousarray(self._embed.encode(texts), dtype=np.float32)
        dim = vecs.shape[1]
        force_external = os.environ.get("MIRCA_FORCE_EXTERNAL_FAISS") == "1"
        try:
            if force_external:
                raise ModuleNotFoundError("external FAISS forced for validation")
            import faiss

            index = faiss.IndexFlatIP(dim)
            index.add(vecs)
            self._index = index
            self._external_vectors = None
            self._backend = "in_process_faiss_indexflatip"
        except ModuleNotFoundError:
            self._validate_external_faiss()
            self._index = None
            self._external_vectors = vecs.copy()
            self._backend = "external_faiss_indexflatip"
        self._texts = list(texts)
        logger.info(
            "FAISS index built: %d vectors (dim=%d backend=%s)",
            len(texts),
            dim,
            self._backend,
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Returns list of (index, score) sorted by descending similarity."""
        if not self._texts:
            return []
        if top_k <= 0:
            return []
        q_vec = np.ascontiguousarray(self._embed.encode([query]), dtype=np.float32)
        count = min(top_k, len(self._texts))
        if self._index is not None:
            scores, indices = self._index.search(q_vec, count)
        elif self._external_vectors is not None:
            scores, indices = self._external_search(q_vec, count)
        else:
            raise RuntimeError("FAISS index has texts but no active FAISS backend")
        return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self._texts)


def make_embedding_service(
    mock: bool = False,
    model_name: str = DEFAULT_EMBED_MODEL,
    backend: str | None = None,
    **kwargs,
) -> EmbeddingService | MockEmbeddingService | DeterministicHashingEmbeddingService:
    if mock:
        return MockEmbeddingService(**kwargs)
    selected = (backend or DEFAULT_EMBED_BACKEND).strip().lower().replace("-", "_")
    if selected in {"hashing", "deterministic_hashing"}:
        return DeterministicHashingEmbeddingService(**kwargs)
    if selected in {"sentence_transformer", "sentence_transformers", "bge"}:
        return EmbeddingService(model_name=model_name, **kwargs)
    raise ValueError(f"unknown MIRCA embedding backend: {selected}")
