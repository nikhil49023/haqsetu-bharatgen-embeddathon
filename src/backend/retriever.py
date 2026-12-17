"""HaqSetu Hybrid Multi-Instruction Retriever (Zero LLM, Zero Neural Reranker).

Implements:
1. Stage 1 Coarse Scan: Matryoshka 256-d dot product + Okapi BM25 -> RRF (k=60).
2. Stage 2 Exact Re-Score: 2048-d Multi-Instruction Param 2 dot products across
   3 facets (summary/intent, eligibility, documents/action).
3. Deterministic Slot & Eligibility Breakdown.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .param2_client import Param2Client, slice_matryoshka
from .slot_extractor import evaluate_eligibility, extract_slots

INSTRUCTION_INTENT = (
    "Represent this Indian citizen's problem in any language to retrieve relevant "
    "central or state government welfare schemes, legal rights, and public services:"
)
INSTRUCTION_ELIGIBILITY = (
    "Represent the citizen's demographic, occupation, income, and landholding details "
    "to match official scheme eligibility criteria:"
)
INSTRUCTION_ACTION = (
    "Represent the citizen's request to find required identity documents, "
    "application portals, and grievance helplines:"
)


def _tokenize_lexical(text: str) -> list[str]:
    """Simple multilingual-safe lexical tokenizer for BM25."""
    return re.findall(r"[\w\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF\u0C00-\u0C7F]+", text.lower())


_OCCUPATION_CATEGORY_HINTS = {
    "farmer": ("agriculture", "farmer", "kisan", "crop"),
    "student": ("education", "student", "scholarship"),
    "worker": ("pension", "worker", "labour"),
    "entrepreneur": ("business", "msme", "mudra", "vendor"),
    "woman": ("women", "girl", "maternity", "mahila"),
    "senior": ("pension", "senior"),
}


def _eligibility_adjustment(slots: Any, rec: dict[str, Any]) -> float:
    """Deterministic score adjustment from slot-vs-rule & category checks (zero AI)."""
    rules = rec.get("eligibility_rules", {})
    checks = evaluate_eligibility(slots, rules)
    adj = 0.0
    for chk in checks:
        if chk["status"] == "ineligible":
            adj -= 0.08
        elif chk["status"] == "matched" and chk["detail"] != "No restrictive numeric thresholds":
            # Income thresholds match broadly; give stronger weight to age/land/state matches
            adj += 0.02 if "income" in chk["criterion"].lower() else 0.05

    if slots.occupations:
        hay = f"{rec.get('category', '')} {' '.join(rec.get('tags', []))}".lower()
        for occ in slots.occupations:
            hints = _OCCUPATION_CATEGORY_HINTS.get(occ, ())
            if any(h in hay for h in hints):
                adj += 0.06
                break
        if "women & child" in rec.get("category", "").lower() and "woman" not in slots.occupations:
            adj -= 0.05

    return adj


def reciprocal_rank_fusion(
    rankings: list[tuple[list[int], float]],
    k: int = 60,
) -> dict[int, float]:
    """Compute weighted Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)."""
    scores: dict[int, float] = {}
    for doc_indices, weight in rankings:
        for rank, idx in enumerate(doc_indices, start=1):
            scores[idx] = scores.get(idx, 0.0) + weight / (k + rank)
    return scores


class HaqSetuRetriever:
    """Two-stage Matryoshka + Multi-Instruction + BM25 RRF retriever."""

    def __init__(
        self,
        corpus_path: Path,
        embeddings_path: Path,
        client: Param2Client,
    ) -> None:
        self.client = client
        with corpus_path.open("r", encoding="utf-8") as f:
            self.records: list[dict[str, Any]] = json.load(f)

        if embeddings_path.exists():
            npz = np.load(embeddings_path)
            self.emb_summary_2048 = npz["summary"].astype(np.float32)
            self.emb_elig_2048 = npz["eligibility"].astype(np.float32)
            self.emb_docs_2048 = npz["documents"].astype(np.float32)
        else:
            split_files = {
                "summary": embeddings_path.parent / "emb_summary.npz",
                "eligibility": embeddings_path.parent / "emb_eligibility.npz",
                "documents": embeddings_path.parent / "emb_documents.npz",
            }
            if not all(p.exists() for p in split_files.values()):
                raise FileNotFoundError(
                    f"Pre-computed embeddings not found at {embeddings_path} or split emb_*.npz. "
                    "Run `python -m src.backend.indexer` first."
                )
            self.emb_summary_2048 = np.load(split_files["summary"])["arr"].astype(np.float32)
            self.emb_elig_2048 = np.load(split_files["eligibility"])["arr"].astype(np.float32)
            self.emb_docs_2048 = np.load(split_files["documents"])["arr"].astype(np.float32)

        # Pre-sliced Matryoshka 256-d index for fast Stage 1 coarse scan
        self.emb_summary_256: np.ndarray = slice_matryoshka(self.emb_summary_2048, 256)

        # Okapi BM25 lexical index over searchable text
        tokenized_corpus = [
            _tokenize_lexical(
                f"{r['id']} {r['title']} {r['category']} {r['summary']} "
                f"{r['eligibility_text']} {' '.join(r.get('tags', []))}"
            )
            for r in self.records
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 5,
        shortlist_k: int = 30,
        mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Run search in one of: 'hybrid', 'param2_2048', 'param2_256', 'bm25'."""
        t0 = time.perf_counter()
        n_docs = len(self.records)
        shortlist_k = min(shortlist_k, n_docs)

        slots = extract_slots(query)
        bm25_scores = np.asarray(self.bm25.get_scores(_tokenize_lexical(query)), dtype=np.float32)
        bm25_ranked = np.argsort(-bm25_scores)[:shortlist_k].tolist()

        if mode == "bm25":
            final_indices = bm25_ranked[:top_k]
            results = [
                self._format_result(idx, float(bm25_scores[idx]), 0.0, float(bm25_scores[idx]), slots)
                for idx in final_indices
            ]
            return {
                "query": query,
                "mode": mode,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "extracted_slots": slots.__dict__,
                "results": results,
                "query_vector_2048": None,
            }

        # Embed query with Param 2 Embedding
        if mode == "hybrid":
            # 3 concurrent instruction-steered API calls (3 instructions, 1 model)
            with ThreadPoolExecutor(max_workers=3) as executor:
                f_intent = executor.submit(
                    self.client.embed_texts,
                    [query],
                    instruction=INSTRUCTION_INTENT,
                    dimensions=2048,
                    role="query",
                )
                f_elig = executor.submit(
                    self.client.embed_texts,
                    [query],
                    instruction=INSTRUCTION_ELIGIBILITY,
                    dimensions=2048,
                    role="query",
                )
                f_action = executor.submit(
                    self.client.embed_texts,
                    [query],
                    instruction=INSTRUCTION_ACTION,
                    dimensions=2048,
                    role="query",
                )
                q_intent_2048 = f_intent.result()[0]
                q_elig_2048 = f_elig.result()[0]
                q_action_2048 = f_action.result()[0]
        else:
            q_intent_2048 = self.client.embed_texts(
                [query], instruction=INSTRUCTION_INTENT, dimensions=2048, role="query"
            )[0]
            q_elig_2048 = q_intent_2048
            q_action_2048 = q_intent_2048

        # Stage 1: Matryoshka 256-d coarse scan
        q_intent_256 = slice_matryoshka(q_intent_2048, 256)
        coarse_scores = self.emb_summary_256 @ q_intent_256
        coarse_ranked = np.argsort(-coarse_scores)[:shortlist_k].tolist()

        if mode == "param2_256":
            final_indices = coarse_ranked[:top_k]
            results = [
                self._format_result(idx, float(coarse_scores[idx]), float(coarse_scores[idx]), float(bm25_scores[idx]), slots)
                for idx in final_indices
            ]
            return {
                "query": query,
                "mode": mode,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "extracted_slots": slots.__dict__,
                "results": results,
                "query_vector_2048": q_intent_2048,
            }

        if mode == "param2_2048":
            full_scores = self.emb_summary_2048 @ q_intent_2048
            final_indices = np.argsort(-full_scores)[:top_k].tolist()
            results = [
                self._format_result(idx, float(full_scores[idx]), float(full_scores[idx]), float(bm25_scores[idx]), slots)
                for idx in final_indices
            ]
            return {
                "query": query,
                "mode": mode,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "extracted_slots": slots.__dict__,
                "results": results,
                "query_vector_2048": q_intent_2048,
            }

        # Stage 2 (Hybrid): Exact 2048-d multi-facet scoring on union shortlist + RRF fusion
        candidate_pool = sorted(set(coarse_ranked) | set(bm25_ranked))
        pool_arr = np.asarray(candidate_pool, dtype=np.int64)

        s_intent = self.emb_summary_2048[pool_arr] @ q_intent_2048
        s_elig = self.emb_elig_2048[pool_arr] @ q_elig_2048
        s_docs = self.emb_docs_2048[pool_arr] @ q_action_2048
        multi_facet_scores = 0.55 * s_intent + 0.30 * s_elig + 0.15 * s_docs

        dense_order = [candidate_pool[i] for i in np.argsort(-multi_facet_scores)]
        rrf_scores = reciprocal_rank_fusion([(dense_order, 1.0), (bm25_ranked, 0.35)], k=60)

        # Combine RRF rank signal, semantic confidence, and deterministic eligibility alignment
        score_map: dict[int, tuple[float, float]] = {}
        for local_i, doc_idx in enumerate(candidate_pool):
            sem_score = float(multi_facet_scores[local_i])
            elig_adj = _eligibility_adjustment(slots, self.records[doc_idx])
            combined = rrf_scores.get(doc_idx, 0.0) * 20.0 + sem_score + elig_adj
            score_map[doc_idx] = (combined, sem_score)

        ranked_final = sorted(candidate_pool, key=lambda idx: -score_map[idx][0])[:top_k]
        results = [
            self._format_result(
                idx,
                score_map[idx][0],
                score_map[idx][1],
                float(bm25_scores[idx]),
                slots,
            )
            for idx in ranked_final
        ]

        return {
            "query": query,
            "mode": mode,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "extracted_slots": slots.__dict__,
            "results": results,
            "query_vector_2048": q_intent_2048,
        }

    def _format_result(
        self,
        idx: int,
        final_score: float,
        semantic_score: float,
        bm25_score: float,
        slots: Any,
    ) -> dict[str, Any]:
        rec = self.records[idx]
        elig_checks = evaluate_eligibility(slots, rec.get("eligibility_rules", {}))
        return {
            "id": rec["id"],
            "title": rec["title"],
            "category": rec["category"],
            "summary": rec["summary"],
            "benefits": rec.get("benefits", ""),
            "eligibility_text": rec["eligibility_text"],
            "eligibility_checks": elig_checks,
            "documents_required": rec.get("documents_required", []),
            "official_url": rec.get("official_url", ""),
            "helpline": rec.get("helpline", ""),
            "multilingual_titles": rec.get("multilingual_titles", {}),
            "scores": {
                "final": round(final_score, 4),
                "param2_semantic": round(semantic_score, 4),
                "bm25_lexical": round(bm25_score, 4),
            },
        }
