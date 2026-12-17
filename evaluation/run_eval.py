"""Quantitative Evaluation Suite for HaqSetu.

Compares:
1. BM25 (Keyword Baseline)
2. Param 2 Embedding (256-d Matryoshka)
3. Param 2 Embedding (2048-d Full)
4. HaqSetu Hybrid (Multi-Instruction + 256->2048 Funnel + BM25 RRF)

Outputs metrics (Recall@1, Recall@5, MRR@5, Mean Latency) to evaluation/results.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.backend.param2_client import Param2Client
from src.backend.retriever import HaqSetuRetriever

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "src" / "data" / "corpus.json"
EMBEDDINGS_PATH = ROOT / "src" / "data" / "corpus_embeddings.npz"
QUERIES_PATH = ROOT / "evaluation" / "eval_queries.json"
RESULTS_PATH = ROOT / "evaluation" / "results.md"


def evaluate_mode(retriever: HaqSetuRetriever, queries: list[dict], mode: str) -> dict:
    r1_hits = 0
    r5_hits = 0
    mrr5_sum = 0.0
    latencies = []
    per_lang: dict[str, list[float]] = {}

    for item in queries:
        out = retriever.search(item["query"], top_k=5, mode=mode)
        latencies.append(out["latency_ms"])
        returned_ids = [r["id"] for r in out["results"]]
        expected = set(item["expected_ids"])

        hit_rank = next((i + 1 for i, rid in enumerate(returned_ids) if rid in expected), None)
        if hit_rank == 1:
            r1_hits += 1
        if hit_rank is not None:
            r5_hits += 1
            rr = 1.0 / hit_rank
        else:
            rr = 0.0

        mrr5_sum += rr
        per_lang.setdefault(item["lang"], []).append(rr)

    n = len(queries)
    return {
        "mode": mode,
        "recall_at_1": round(r1_hits / n * 100, 1),
        "recall_at_5": round(r5_hits / n * 100, 1),
        "mrr_at_5": round(mrr5_sum / n, 3),
        "mean_latency_ms": round(sum(latencies) / n, 1),
        "per_lang_mrr": {lang: round(sum(vals) / len(vals), 3) for lang, vals in per_lang.items()},
    }


def main() -> None:
    with QUERIES_PATH.open("r", encoding="utf-8") as f:
        queries = json.load(f)

    client = Param2Client()
    retriever = HaqSetuRetriever(CORPUS_PATH, EMBEDDINGS_PATH, client)

    modes = ["bm25", "param2_256", "param2_2048", "hybrid"]
    summaries = [evaluate_mode(retriever, queries, m) for m in modes]

    lines = [
        "# HaqSetu Quantitative Evaluation Results",
        "",
        f"Evaluated on **{len(queries)} cross-lingual & Hinglish queries** across "
        f"**{len({q['lang'] for q in queries})} languages/scripts** (Hindi, Hinglish, Tamil, Telugu, Bengali, Marathi, Santali, Bodo, English).",
        "",
        "## Overall Retrieval Comparison",
        "",
        "| Method | Recall@1 (%) | Recall@5 (%) | MRR@5 | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['mode']}` | **{s['recall_at_1']}%** | **{s['recall_at_5']}%** | **{s['mrr_at_5']}** | {s['mean_latency_ms']} |"
        )

    lines.extend(["", "## Per-Language MRR@5 (BM25 vs. HaqSetu Hybrid)", "", "| Language | BM25 MRR@5 | HaqSetu Hybrid MRR@5 |", "| :--- | :---: | :---: |"])
    bm25_lang = summaries[0]["per_lang_mrr"]
    hyb_lang = summaries[-1]["per_lang_mrr"]
    for lang in bm25_lang:
        lines.append(f"| {lang} | {bm25_lang[lang]} | **{hyb_lang[lang]}** |")

    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
