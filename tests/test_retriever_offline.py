"""Offline tests for HaqSetuRetriever (bm25 mode) and evaluation query integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.backend.retriever import HaqSetuRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT_DIR / "src" / "data" / "corpus.json"
EVAL_QUERIES_PATH = ROOT_DIR / "evaluation" / "eval_queries.json"


class _OfflineStubClient:
    """Stub client ensuring offline tests never invoke network embeddings."""

    def embed_texts(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise AssertionError("Network embedding should not be called in bm25 mode")


def _make_synthetic_npz(path: Path, n_docs: int, dim: int = 2048) -> Path:
    rng = np.random.default_rng(42)

    def _unit_matrix() -> np.ndarray:
        mat = rng.normal(size=(n_docs, dim)).astype(np.float32)
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        return (mat / np.where(norms == 0.0, 1.0, norms)).astype(np.float32)

    np.savez(
        path,
        summary=_unit_matrix(),
        eligibility=_unit_matrix(),
        documents=_unit_matrix(),
    )
    return path


def test_eval_queries_schema_and_canonical_ids() -> None:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    corpus_ids = {rec["id"] for rec in corpus}
    assert len(corpus_ids) >= 64
    assert len(corpus) == len(corpus_ids), "Duplicate IDs found in corpus.json"

    queries = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    assert len(queries) >= 55

    languages = {q["lang"] for q in queries}
    assert len(languages) >= 12

    seen_ids: set[str] = set()
    for q in queries:
        assert q["id"] not in seen_ids, f"Duplicate query id: {q['id']}"
        seen_ids.add(q["id"])
        assert isinstance(q["query"], str) and q["query"].strip()
        assert isinstance(q["expected_ids"], list) and len(q["expected_ids"]) >= 1
        for eid in q["expected_ids"]:
            assert eid in corpus_ids, f"Unknown expected_id {eid!r} in {q['id']}"


def test_retriever_bm25_offline_with_synthetic_npz(tmp_path: Path) -> None:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    corpus_ids = {rec["id"] for rec in corpus}
    queries = json.loads(EVAL_QUERIES_PATH.read_text(encoding="utf-8"))

    npz_path = _make_synthetic_npz(tmp_path / "synthetic_embeddings.npz", n_docs=len(corpus))
    retriever = HaqSetuRetriever(
        corpus_path=CORPUS_PATH,
        embeddings_path=npz_path,
        client=_OfflineStubClient(),  # type: ignore[arg-type]
    )

    for q in queries:
        resp = retriever.search(q["query"], top_k=5, mode="bm25")
        assert resp["mode"] == "bm25"
        assert resp["query"] == q["query"]
        assert resp["latency_ms"] >= 0.0
        assert resp["query_vector_2048"] is None
        assert isinstance(resp["extracted_slots"], dict)

        results = resp["results"]
        assert 1 <= len(results) <= 5
        for r in results:
            assert r["id"] in corpus_ids
            assert r["scores"]["param2_semantic"] == 0.0
            assert r["scores"]["final"] == r["scores"]["bm25_lexical"]
