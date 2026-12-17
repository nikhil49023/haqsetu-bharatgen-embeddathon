# HaqSetu — Sequential Build Log & Engineering Breakthroughs

> **Event:** BharatGen Embeddathon 2026 (Techfest, IIT Bombay)  
> **Extended Deadline:** 17 December 2026, 9:00 PM IST  
> **Repository:** https://github.com/nikhil49023/haqsetu-bharatgen-embeddathon  
> **AI Model Constraint:** `bharatgenai/Param2-Embedding-1.4B` ONLY (zero LLMs, zero rerankers, zero secondary AI models)

---

## Sequential Process & Key Breakthroughs

### Step 1 — Competition Rule Extraction & Live Portal Discovery
- **Action:** Analyzed [BharatGen_Embeddathon_2026_-_Problem_Statement_1_compressed_2nWYAp4.pdf](BharatGen_Embeddathon_2026_-_Problem_Statement_1_compressed_2nWYAp4.pdf) and scraped live `bharatgen.com` pages via local Firecrawl (`/v2/scrape`).
- **Breakthroughs:**
  1. Discovered the **extended deadline (9:00 PM IST, 17 Dec)** and Top-10 online jury demo format (vs. 6:00 PM in the PDF).
  2. Discovered the **exact judge repo layout** (`README.md` listing every model call, `.env.example`, `.gitignore`, `requirements.txt`, `src/`, `evaluation/`, `extra/`) and explicit request to **compare against keyword search** (`BM25`).
  3. Identified `Param2-Embedding-1.4B` specs from the Hugging Face model card: **79.97 on MTEB(Indic, v1)**, **7.5 ms** p50 latency, **2048-d** L2-normalized vectors sliceable to **1024 / 512 / 256** (`79.12` at 256-d), **2048-token** max input, and **asymmetric instruction format** (queries require `instruction`, documents take `None`).

### Step 2 — Full-Paper Research & Knowledge Base Synthesis
- **Action:** Scraped full HTML papers from arXiv via `firecrawl-local` and distilled [RESEARCH_KNOWLEDGE_BANK.md](RESEARCH_KNOWLEDGE_BANK.md) and [KNOWLEDGE_BASE.md](KNOWLEDGE_BASE.md).
- **Breakthroughs:**
  1. **NV-Embed (`arXiv:2405.17428v3`):** Explained Param 2's bidirectional encoder + 512-latent attention pooling ($O = \text{softmax}(QK^T)V$) where instruction tokens steer $Q$ without being pooled.
  2. **INSTRUCTOR (`arXiv:2212.09741v3`):** Detailed task+domain instructions outperform generic tags and yield **+20.2% to +21.8%** relative gains on unseen domains—enabling **3-instruction query steering** (`Intent`, `Eligibility`, `Documents`) without fine-tuning.
  3. **Matryoshka Representation Learning (`arXiv:2205.13147v4`):** Validated two-stage **256-d coarse → 2048-d exact Funnel Retrieval**.
  4. **Cormack et al. (`SIGIR 2009`) + BEIR (`NeurIPS 2021`):** Selected parameter-free **Reciprocal Rank Fusion ($k=60$)** to fuse Param 2 dense rankings with `BM25Okapi` lexical rankings.

### Step 3 — Architecture, Repo Initialization & Code Graph
- **Action:** Authored [ARCHITECTURE.md](ARCHITECTURE.md), [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), `.gitignore`, `.env.example`, and initialized Git + `origin/main` + `code-review-graph` (`schema v15`).
- **Breakthroughs:** Built a zero-LLM **Deterministic Slot Extractor** (`src/backend/slot_extractor.py`) using regex/rules for `age`, `annual_income_inr`, `land_acres`, `state`, and `occupations`, producing explainable `matched` / `check_needed` / `ineligible` pills.

### Step 4 — Core Backend & Full-Stack Scaffold
- **Action:** Implemented `src/backend/param2_client.py` (strict `/v1/embeddings` client with live **Model Call Audit Log**), `src/backend/retriever.py`, `src/backend/indexer.py`, `src/backend/visualizer.py` (2D PCA projector), `src/backend/main.py`, `src/frontend/index.html`, and `tests/test_core.py`.

### Step 5 — Parallel Subagent Acceleration & Hugging Face Dataset Scaling
- **Action:** Deployed 3 specialized subagents in parallel + Hugging Face dataset research:
  1. **GovTech Corpus Researcher:** Expanded `src/data/corpus.json` from 20 to **64 verified flagship Central/State schemes & Citizen Legal Rights**.
  2. **Multilingual Eval Designer:** Expanded `evaluation/eval_queries.json` to **60 realistic queries across 14 languages/scripts** (Hindi, Hinglish, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Odia, Punjabi, Santali, Bodo, English) + `tests/test_retriever_offline.py`.
  3. **UI & Verification Engineer:** Added live `/api/health` compliance pill, 6-language card title switcher, Indic Noto Sans fonts, and verified zero overflow via headless Playwright screenshots at `1440×900` desktop and `390×844` mobile.
  4. **Hugging Face Dataset Discovery & Ingestion:** Discovered public dataset [`smartduketech/indian-government-schemes-2025`](https://huggingface.co/datasets/smartduketech/indian-government-schemes-2025) (4,693 structured MyScheme records) and built `src/backend/ingest_hf_schemes.py`, scaling `src/data/corpus.json` to **314 verified schemes & legal rights**.

---

## Current Verification Snapshot (Pre-API Key)
- **Unit & Offline Integration Tests (`pytest`):** `6 passed in 0.33s` (`tests/test_core.py` + `tests/test_retriever_offline.py`).
- **Code Review Graph:** `14 files, 82 nodes, 646 edges` indexed cleanly.
- **Measured BM25 Baseline (314-scheme corpus, 60 queries across 14 languages):**
  - **Recall@1:** `26.7%` | **Recall@5:** `41.7%` | **MRR@5:** `0.324` (`1.4 ms` latency)
  - English MRR@5 = `1.000`, while Bengali (`0.000`), Marathi (`0.000`), Telugu (`0.067`), Gujarati (`0.083`), Tamil (`0.125`), and Kannada (`0.125`) collapse under keyword search—quantifying the exact cross-lingual gap `Param2-Embedding-1.4B` solves.

---

## Remaining Steps (Once `.env` API Key Is Added)
1. Run `python -m src.backend.indexer` to embed all 314 × 3 facets (`instruction=None`) into `src/data/corpus_embeddings.npz`.
2. Run `python -m evaluation.run_eval` to populate `evaluation/results.md` with live `Param2 (256-d)`, `Param2 (2048-d)`, and `HaqSetu Hybrid` benchmarks vs. BM25.
3. Deploy live public demo, verify in incognito browser, and submit before **9:00 PM IST**.
