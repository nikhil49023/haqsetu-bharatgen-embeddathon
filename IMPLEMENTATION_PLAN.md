# HaqSetu — 10-Hour Winning Implementation Plan (Dec 17, 2026)

> **Hard Cutoff:** **9:00 PM IST, 17 Dec 2026** (Target freeze & final QA by **8:15 PM IST**).  
> **Team:** Nikhil & Harika (Techfest BharatGen Embeddathon 2026).

---

## Phase 1: Repo, API Verification & Corpus Curation (10:30 AM – 12:00 PM)
- [ ] **Git & GitHub Setup:** Initialize repo, `.gitignore`, `.env.example`, `code-review-graph` index.
- [ ] **Live API Smoke Test (`Nikhil`):** Add `BHARATGEN_API_KEY` + `BHARATGEN_API_URL` to `.env`; verify `/v1/embeddings` with `instruction` and `dimensions` (2048 & 256).
- [ ] **Corpus Curation (`Harika`):** Build `src/data/corpus.json` with **150–300 high-impact, verified Indian records** across:
  - Central & State Welfare Schemes (PM-KISAN, Ayushman Bharat AB-PMJAY, PM-SYM, PM Mudra, Sukanya Samriddhi, NSP Scholarships, PM Awas, e-Shram, State farmer/women schemes).
  - Citizen Legal Rights & Helplines (Consumer Protection Act, RTI, Cyber Crime 1930, Labour/Minimum Wages, BNS key citizen sections, Women/Senior Citizen helplines).
  - Each record includes: `id`, `title`, `category`, `summary`, `eligibility_text`, `eligibility_rules` (structured min/max age, max income, occupation, state), `benefits`, `documents_required`, `official_url`, `helpline`, and `multilingual_titles` (Hindi, Tamil, Telugu, Bengali, Marathi).

## Phase 2: Core Embedding & Retrieval Engine (12:00 PM – 2:30 PM)
- [ ] **`param2_client.py` (`Nikhil`):** Async/sync HTTP client for `/v1/embeddings` with retry, L2-normalization verification, Matryoshka dimension slicing (`256-d` / `2048-d`), and live call-audit logger.
- [ ] **`indexer.py` (`Nikhil`):** Batch-embed all corpus facets (`summary`, `eligibility_text`, `documents_required`) with **NO instruction** and save `corpus_embeddings.npz`.
- [ ] **`retriever.py` + `slot_extractor.py` (`Nikhil`):**
  - Stage 1: `256-d` dot product + `BM25Okapi` → RRF ($k=60$).
  - Stage 2: `2048-d` multi-instruction re-scoring (Intent + Eligibility + Action).
  - Deterministic regex extractor for `income`, `age`, `land_acres`, `state`.
- [ ] **`visualizer.py` (`Nikhil`):** Fit 2D PCA on corpus embeddings for live query-to-corpus meaning map.

## Phase 3: Frontend & UX Polish (2:30 PM – 5:30 PM)
- [ ] **FastAPI Backend (`Nikhil`):** `/api/search`, `/api/presets`, `/api/map`, `/api/audit` with CORS & clean Pydantic schemas.
- [ ] **Frontend UI (`Harika` + `Nikhil`):**
  - Clean, mobile-first bilingual/multilingual interface.
  - **One-Click Language Presets** (Hindi, Tamil, Telugu, Bengali, Marathi, Santali, Bodo, Hinglish) so judges can test 8+ languages instantly.
  - **Action Cards:** Match score breakdown, Green/Amber/Red deterministic eligibility checklist, required docs, official portal link.
  - **Live 2D Vector Space Plot** + **Model Call Audit Drawer** (proving single-model compliance).

## Phase 4: Quantitative Evaluation & Benchmarking (5:30 PM – 7:00 PM)
- [ ] **`evaluation/eval_queries.json` (`Harika`):** 50+ ground-truth queries spanning 8+ Indian languages + Hinglish + low-resource scripts (Santali, Bodo).
- [ ] **`evaluation/run_eval.py` (`Nikhil`):** Measure **Recall@1**, **Recall@5**, **MRR@5**, **Cross-Lingual Consistency**, and **Latency (ms)** across:
  1. `BM25` (Keyword baseline)
  2. `Param2 (256-d)`
  3. `Param2 (2048-d)`
  4. `HaqSetu Hybrid (Multi-Instruction + RRF)`
- [ ] Export tables & charts into `evaluation/results.md` and `README.md`.

## Phase 5: Deployment, README, QA & Submission (7:00 PM – 8:45 PM)
- [ ] **Deploy Live Demo:** Host backend + frontend publicly; verify in **incognito browser** (no login wall, no leaked `.env`).
- [ ] **Final `README.md`:** Document product, architecture, exact setup steps, **every model call made**, evaluation results, and dataset/library credits.
- [ ] **Submit Form (`Team Lead`):** Submit once before **9:00 PM IST** at `bharatgen.com/events/embeddathon/submissions/`.
