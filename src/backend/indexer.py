"""Offline corpus embedding builder for HaqSetu.

Embeds all corpus facets (summary, eligibility, documents) ONCE using
Param2-Embedding-1.4B with NO instruction (per official model spec for documents),
and stores L2-normalized 2048-d vectors in src/data/corpus_embeddings.npz.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .param2_client import Param2Client

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.json"
EMBEDDINGS_PATH = DATA_DIR / "corpus_embeddings.npz"


def build_index(batch_size: int = 32) -> None:
    """Embed corpus facets with instruction=None and save compressed .npz."""
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        records = json.load(f)

    client = Param2Client()
    if not client.is_configured:
        raise RuntimeError("Set BHARATGEN_API_KEY and BHARATGEN_API_URL in .env first.")

    summaries = [
        f"{r['title']} ({r['category']}): {r['summary']} Benefits: {r.get('benefits', '')}"
        for r in records
    ]
    eligibilities = [
        f"{r['title']} eligibility: {r['eligibility_text']}"
        for r in records
    ]
    documents = [
        f"{r['title']} required documents and helpline: {', '.join(r.get('documents_required', []))} {r.get('helpline', '')}"
        for r in records
    ]

    def _embed_batched(texts: list[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Documents MUST NOT take an instruction
            chunks.append(client.embed_texts(batch, instruction=None, dimensions=2048, role="document"))
        return np.vstack(chunks)

    print(f"Embedding {len(records)} corpus records (3 facets each, instruction=None)...")
    emb_summary = _embed_batched(summaries)
    emb_elig = _embed_batched(eligibilities)
    emb_docs = _embed_batched(documents)

    np.savez_compressed(DATA_DIR / "emb_summary.npz", arr=emb_summary.astype(np.float16))
    np.savez_compressed(DATA_DIR / "emb_eligibility.npz", arr=emb_elig.astype(np.float16))
    np.savez_compressed(DATA_DIR / "emb_documents.npz", arr=emb_docs.astype(np.float16))
    print(f"Saved split float16 embeddings to {DATA_DIR}/emb_*.npz (shape={emb_summary.shape})")


if __name__ == "__main__":
    build_index()
