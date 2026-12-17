# HaqSetu (हक़सेतु) — System Architecture

> **Single-AI-Model Guarantee:** `bharatgenai/Param2-Embedding-1.4B` (via `/v1/embeddings`) is the **only** AI model used anywhere in HaqSetu. Zero LLMs, zero neural re-rankers, zero external translation/ASR/OCR models.

---

## 1. High-Level Data & Retrieval Flow

```text
User Query (Any of 22 Scheduled Languages / English / Hinglish)
   │
   ├─► [1] Deterministic Slot Extractor (Regex + Keyword Rules, No AI)
   │       Extracts: age, annual_income, land_acres, state, occupation_tags
   │
   ├─► [2] Multi-Instruction Param 2 Query Encoder (/v1/embeddings)
   │       • q_intent  : instruction = "Represent this Indian citizen's problem..."
   │       • q_elig    : instruction = "Represent the citizen's demographic, occupation..."
   │       • q_action  : instruction = "Represent the citizen's request to find required..."
   │       (L2-normalized 2048-d vectors; sliceable to 256-d)
   │
   ├─► [3] Stage 1: Fast Coarse Retrieval + Lexical Baseline
   │       • Matryoshka 256-d dot product across pre-embedded corpus (Top-50)
   │       • Okapi BM25 lexical ranking over scheme titles/tags/sections (Top-50)
   │       • Reciprocal Rank Fusion (RRF, k=60)
   │
   ├─► [4] Stage 2: Exact 2048-d Multi-Facet Re-Scoring
   │       • Dot product (q_intent · D_summary, q_elig · D_elig, q_action · D_docs)
   │       • Weighted semantic + RRF score → Top-K Ranked Schemes / Rights
   │
   ├─► [5] Deterministic Explainability & Live 2D Vector Map
   │       • Rule-based Eligibility Breakdown (Matched / Check Needed / Ineligible)
   │       • 2D PCA projection of query + corpus neighbors (scikit-learn PCA)
   │       • Model Call Audit Log (shows exact Param 2 API calls per request)
```

---

## 2. Repository Layout (BharatGen Submission Standard)

```text
embeddathon/
├── README.md                    # Product overview, setup, EVERY model call logged, eval summary, credits
├── ARCHITECTURE.md              # This file
├── IMPLEMENTATION_PLAN.md       # Sprint execution & task split (Nikhil & Harika)
├── RESEARCH_KNOWLEDGE_BANK.md   # Competition rules, Param 2 specs, citations
├── KNOWLEDGE_BASE.md            # Distilled paper methodologies (NV-Embed, MRL, INSTRUCTOR, RRF)
├── .env.example                 # BHARATGEN_API_KEY=, BHARATGEN_API_URL=
├── .gitignore                   # Excludes .env, caches, build artifacts
├── requirements.txt             # Python dependencies
├── src/
│   ├── backend/
│   │   ├── main.py              # FastAPI app (/search, /cluster-map, /audit-log, /health)
│   │   ├── param2_client.py     # Strict /v1/embeddings client + call counter/logger + Matryoshka slicing
│   │   ├── retriever.py         # 256-d -> 2048-d Funnel + BM25 + RRF + Multi-instruction fusion
│   │   ├── slot_extractor.py    # Deterministic regex/rule parser for income, age, acres, state
│   │   ├── indexer.py           # One-time offline corpus embedding builder (NO instruction on docs)
│   │   └── visualizer.py        # Pre-fitted 2D PCA projector for live cross-lingual meaning map
│   ├── data/
│   │   ├── corpus.json          # Curated Central/State schemes + Citizen Legal Rights + multilingual snippets
│   │   └── corpus_embeddings.npz# Pre-computed L2-normalized facet embeddings (2048-d)
│   └── frontend/                # Next.js / React + Tailwind mobile-first UI
├── evaluation/
│   ├── eval_queries.json        # 50+ ground-truth queries across 8+ languages & Hinglish
│   ├── run_eval.py              # Benchmarks BM25 vs Param2-256d vs Param2-2048d vs HaqSetu Hybrid
│   └── results.md               # Recall@1, Recall@5, MRR@5, Latency tables
└── extra/                       # Screenshots, architecture diagrams, demo script
```

---

## 3. Compliance & Transparency Guarantees
1. **Model Call Auditability:** `param2_client.py` logs every `/v1/embeddings` request (endpoint, model, input length, instruction used, dimensions, latency) without logging secrets. The UI displays a live **Model Call Inspector** so judges can verify zero hidden LLM/reranker calls.
2. **Asymmetric Encoding:**
   - **Documents:** Embedded once in `indexer.py` with `instruction=None`.
   - **Queries:** Embedded at runtime with explicit task `instruction` strings.
3. **Zero-LLM Explainability:** Every UI card renders verified metadata from `corpus.json` plus deterministic slot comparisons—zero generated text.
