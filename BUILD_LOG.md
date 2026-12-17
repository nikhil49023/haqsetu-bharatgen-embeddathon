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

### Step 6 — Loop Engineering Iterations & Final Verified Results
- **Loop Iteration 1 (Speed, Security & Audit Hardening):**
  - Added thread-safe LRU query cache (`OrderedDict`, maxsize=256) in `src/backend/param2_client.py` (`~2.9 ms` warm cache hits, `0` redundant API calls).
  - Parallelized the 3 instruction-steered query calls in `src/backend/retriever.py` via `ThreadPoolExecutor(max_workers=3)`.
  - Added `GET /api/eval-results` + cached `corpus_count` in `src/backend/main.py`, `pyproject.toml`, `.claude*` gitignore, XSS escaping + `safeUrl` + Benchmark Comparison Card in `src/frontend/index.html`, deployment configs (`Dockerfile`, `render.yaml`, `Procfile`), `extra/COMPLIANCE_AUDIT.md`, and `extra/HaqSetu_Presentation.pptx`.
- **Loop Iteration 2–3 (Eligibility-Aware Ranking & Devanagari Slot Fix):**
  - Added zero-AI `_eligibility_adjustment()` in `src/backend/retriever.py` so deterministic age/income/land/state checks break ties accurately (fixing `q23` Hindi girl-child query to rank `SUKANYA-SAMRIDDHI` #1).
  - Fixed Devanagari payout-phrase boundary in `src/backend/slot_extractor.py` so `"६० वर्षांनंतर"` (*"after 60 years"*) does not falsely trigger `age=60` on pension queries (`q16` Marathi `PM-SYM`).

---

## Final Verified Benchmark Snapshot (`evaluation/results.md`)
- **Unit & Integration Tests (`pytest`):** `8 passed in 0.23s` (`tests/test_core.py` + `tests/test_retriever_offline.py`).
- **60 Queries / 14 Languages / 314-Scheme Corpus:**
  - `bm25` (Keyword Baseline): Recall@1 **`26.7%`** | Recall@5 **`41.7%`** | MRR@5 **`0.324`**
  - `param2_256` (Matryoshka 256-d): Recall@1 **`71.7%`** | Recall@5 **`91.7%`** | MRR@5 **`0.801`**
  - `param2_2048` (Single Instruction): Recall@1 **`91.7%`** | Recall@5 **`98.3%`** | MRR@5 **`0.950`**
  - **`hybrid` (HaqSetu Multi-Instruction + Funnel + RRF + Slot Adjustment):** **Recall@1 `93.3%` | Recall@5 `100.0%` | MRR@5 `0.964`** (10/14 languages at `1.000` MRR@5).
- **External Rival Benchmarks (Offline Outside Repo, Same 60 Queries / 314 Schemes):**
  - `intfloat/multilingual-e5-large`: Recall@1 **`71.7%`** | Recall@5 **`83.3%`** | MRR@5 **`0.763`** (Santali `0.000`, Bodo `0.111`)
  - `minishlab/potion-multilingual-128M`: Recall@1 **`46.7%`** | Recall@5 **`66.7%`** | MRR@5 **`0.541`** (Santali `0.000`, Bodo `0.000`)
  - `paraphrase-multilingual-MiniLM-L12-v2`: Recall@1 **`38.3%`** | Recall@5 **`53.3%`** | MRR@5 **`0.444`**
  - `all-MiniLM-L6-v2`: Recall@1 **`8.3%`** | Recall@5 **`20.0%`** | MRR@5 **`0.119`**
