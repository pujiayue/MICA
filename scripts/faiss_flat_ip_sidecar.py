#!/usr/bin/env python3
"""Run exact FAISS IndexFlatIP search for a Python lacking in-process FAISS.

The caller supplies already-normalized float32 embeddings, so inner product is
cosine similarity.  This is deliberately a FAISS-only helper: it fails closed
instead of silently replacing the formal retriever with NumPy similarity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--top-k", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    vectors = np.ascontiguousarray(
        np.load(args.vectors, allow_pickle=False), dtype=np.float32
    )
    queries = np.ascontiguousarray(
        np.load(args.queries, allow_pickle=False), dtype=np.float32
    )
    if vectors.ndim != 2 or queries.ndim != 2:
        raise ValueError("vectors and queries must both be rank-2 arrays")
    if vectors.shape[1] != queries.shape[1]:
        raise ValueError(
            f"embedding dimensions differ: {vectors.shape[1]} != {queries.shape[1]}"
        )
    if not 1 <= args.top_k <= vectors.shape[0]:
        raise ValueError(f"top-k must be in [1, {vectors.shape[0]}]")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    scores, indices = index.search(queries, args.top_k)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, scores=scores, indices=indices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
