# HaqSetu — BharatGen Embeddathon 2026 Compliance & Code Quality Audit

**Repository:** `/home/nikhil/Desktop/embeddathon`  
**Audit Type:** Final Re-Audit (post-remediation verification)  
**Audit Scope:** `src/`, `evaluation/`, `tests/`, `requirements.txt`, `pyproject.toml`, `README.md`, `.gitignore`, `.env.example`, and `code-review-graph` health  
**Git HEAD at Re-Audit:** `cd60c52` (`main`) with local working-tree updates across backend, frontend, evaluation, tests, docs, deployment configs, and untracked artifacts (`evaluation/results.md`, `evaluation/outputs.json`, `pyproject.toml`, `src/data/corpus_embeddings.npz`, `extra/`, `Dockerfile`, `.dockerignore`, `Procfile`, `render.yaml`)  
**Overall Compliance Verdict:** **PASS (100% Compliant)** — Strict Single-AI-Model Rule satisfied, all 5 prior minor findings resolved, zero secrets in tracked/unstaged files, `10 passed` in `.venv/bin/pytest -v`, and `code-review-graph` freshly updated on `cd60c5219fdb`.

---

## 1. Executive Summary Matrix

| Audit Criterion | Status | Verified Evidence |
| :--- | :---: | :--- |
| **Strict Single-AI-Model Rule (`Param2-Embedding-1.4B` / `/v1/embeddings` only)** | **PASS** | `Param2Client.embed_texts()` in `src/backend/param2_client.py` is the only AI endpoint caller in the entire codebase. Zero LLM, reranker (`/v1/rerank`), translation, ASR, or OCR calls exist anywhere. |
| **Zero Rival Embedding Libraries / Imports (`src/`, `evaluation/`, `tests/`, `requirements.txt`)** | **PASS** | `requirements.txt` lists only `fastapi`, `uvicorn[standard]`, `httpx`, `numpy`, `scikit-learn`, `rank-bm25`, `pydantic`, `python-dotenv`, `pytest`. External rival model names appear strictly as static data/documentation rows in `evaluation/run_eval.py:30-35`, `evaluation/results.md:50-62`, and `README.md:76`. |
| **`embed_texts` Calls Match `README.md` Model Call Table** | **PASS** | All 5 `embed_texts(...)` call sites (`src/backend/indexer.py:49`, `src/backend/retriever.py:164,171,178,188`) match `README.md` Section 3. |
| **Zero Hardcoded API Keys / Secrets (Tracked + Unstaged)** | **PASS** | `git grep` on tracked files and `grep` on unstaged `src/`, `evaluation/`, `tests/`, `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore` returned 0 secret matches. `git ls-files "*env*"` lists only `.env.example` (`BHARATGEN_API_KEY=` blank). |
| **`.gitignore` Exclusions (`.env`, `.venv`, `.code-review-graph`, `.claude*`)** | **PASS** | `.gitignore:29` now uses `.claude*`. `git check-ignore -v` confirms `.env`, `.venv`, `.code-review-graph`, `.claude`, `.claude-flow`, and `.claude-test` are all ignored. |
| **Prior 5 Minor Findings Resolved** | **PASS** | All 5 items from the initial audit are verified resolved in code (see Section 2). |
| **Automated Test Suite (`.venv/bin/pytest -v`)** | **PASS** | **10 passed in 0.32s** (0 failed, 0 skipped) using `pyproject.toml` config (`pythonpath = ["."]`, `testpaths = ["tests"]`). |
| **Graph Health (`code-review-graph update && status`)** | **PASS** | Updated cleanly to commit `cd60c5219fdb` (`2026-12-17T11:41:02`): `238` nodes, `1029` edges, `16` files (`html`, `json`, `python`, `yaml`), `5` communities, `status: "ok"`. |

---

## 2. Verification of Prior 5 Minor Findings (All Resolved)

1. **`pyproject.toml` added (`/home/nikhil/Desktop/embeddathon/pyproject.toml`):**
   - Contains `[tool.pytest.ini_options]` with `pythonpath = ["."]` and `testpaths = ["tests"]`.
   - Running bare `.venv/bin/pytest -v` now succeeds without `PYTHONPATH=.` (`10 passed in 0.32s`).
2. **`.gitignore` `.claude*` wildcard (`/.gitignore:29`):**
   - Updated from explicit `.claude/` and `.claude-flow/` entries to `.claude*`.
   - Verified via `git check-ignore -v .env .venv .code-review-graph .claude .claude-flow .claude-test` — all 6 paths match `.gitignore`.
3. **Cached `_corpus_count` (`src/backend/main.py:54-58,66,158`):**
   - `_corpus_count` is computed once at startup (`len(json.loads(CORPUS_PATH.read_text(...)))`), synchronized in `_get_engine()`, and returned directly by `GET /api/health` without re-parsing `corpus.json` per request.
4. **Concurrent multi-instruction comment & execution (`src/backend/retriever.py:161-186`):**
   - Line 161 accurately states `# 3 concurrent instruction-steered API calls (3 instructions, 1 model)` and uses `ThreadPoolExecutor(max_workers=3)` backed by `threading.Lock` + LRU query cache in `src/backend/param2_client.py:80-84`.
   - Additionally, `evaluation/results.md` and `evaluation/outputs.json` are generated and `evaluation/run_eval.py:133` dynamically lists all 14 languages.
5. **Frontend XSS escaping & `safeUrl` (`src/frontend/index.html:293-307,466-644`):**
   - Added `escapeHtml(str)` (lines 293–301) and `safeUrl(url)` (`/^https?:\/\//i`, lines 303–307).
   - Applied across `renderBenchmarks()`, `loadHealth()`, `runSearch()`, `renderResults()`, `renderMap()`, and `renderAudit()`, along with `validStatuses` allowlist validation (lines 568, 578) and `rel="noopener noreferrer"` on external portal links (line 600).

---

## 3. Single-AI-Model & Rival-Library Audit

### 3.1 `src/`, `evaluation/`, `tests/`, and `requirements.txt` Scan
- **Endpoint & Client (`src/backend/param2_client.py`):** Only calls `self.api_url` (`DEFAULT_API_URL = "https://api.bharatgen.com/v1/embeddings"`) with `DEFAULT_MODEL = "param2-embedding"` via `httpx.Client.post(...)` (line 165). Includes thread-safe in-memory LRU caching (`_query_cache`) and `ModelCallRecord` auditing exposed at `/api/audit`.
- **Corpus Indexer (`src/backend/indexer.py:49`):** Calls `client.embed_texts(batch, instruction=None, dimensions=2048, role="document")` across `summary`, `eligibility`, and `documents` facets.
- **Retriever (`src/backend/retriever.py:164,171,178,188`):**
  - `hybrid` mode: 3 concurrent `embed_texts` calls (`INSTRUCTION_INTENT`, `INSTRUCTION_ELIGIBILITY`, `INSTRUCTION_ACTION`), all `dimensions=2048, role="query"`, fused with `rank_bm25.BM25Okapi`, Matryoshka 256-d coarse scan, RRF (`k=60`), and deterministic `_eligibility_adjustment()`.
  - `param2_2048` / `param2_256` modes: 1 `embed_texts` call (`INSTRUCTION_INTENT`, `dimensions=2048, role="query"`).
  - `bm25` mode: 0 `embed_texts` calls.
- **Deterministic Modules:** `src/backend/slot_extractor.py` (pure regex/keyword rules, including Devanagari `महाराष्ट्र` and stringified state-list cleanup) and `src/backend/visualizer.py` (`sklearn.decomposition.PCA`) use zero AI models.
- **Data Ingestion (`src/backend/ingest_hf_schemes.py`):** Fetches static JSON rows from `https://datasets-server.huggingface.co/rows` (`smartduketech/indian-government-schemes-2025`, credited in `README.md`) via `urllib.request`; zero inference calls.
- **Frontend (`src/frontend/index.html`):** Calls only `/api/health`, `/api/presets`, `/api/eval-results`, and `/api/search`, plus Google Fonts (`fonts.googleapis.com`).
- **Rival Model Check:**
  - `grep` across `src/`, `evaluation/`, `tests/`, and `requirements.txt` for `openai`, `anthropic`, `claude`, `gemini`, `groq`, `cohere`, `mistral`, `llama`, `rerank`, `/v1/rerank`, `chat/completions`, `/v1/completions`, `googletrans`, `deep_translator`, `whisper`, `pytesseract`, `easyocr`, `paddleocr`, `transformers`, `sentence_transformers`, `AutoModel`, `huggingface_hub`, `InferenceClient`, `multilingual-e5`, `potion-multilingual`, `MiniLM`:
    - **Zero matches in `src/`** (aside from docstrings/UI note stating `"Zero LLM, Zero Neural Reranker"` / `"No LLMs, rerankers, or secondary embedding models are used anywhere"`).
    - **Zero matches in `requirements.txt`** and **`tests/`**.
    - Matches in `evaluation/run_eval.py:31-34` and `evaluation/results.md:56-59` are exclusively static benchmark reference tuples/Markdown table rows (`EXTERNAL_RIVAL_BENCHMARKS`) documenting external offline comparisons outside the product.

### 3.2 `embed_texts` Call Sites vs. `README.md` Model Call Table

| `src/` Call Site | `README.md` Section 3 Entry | Parameters | Match |
| :--- | :--- | :--- | :---: |
| `src/backend/indexer.py:49` (`build_index`) | Offline Indexing (`indexer.py -> build_index()`) | `instruction=None`, `dimensions=2048`, `role="document"` | **Exact** |
| `src/backend/retriever.py:164` (`search`, `hybrid`) | Live Search (`retriever.py -> HaqSetuRetriever.search()`) | `instruction=INSTRUCTION_INTENT`, `dimensions=2048`, `role="query"` | **Exact** |
| `src/backend/retriever.py:171` (`search`, `hybrid`) | Live Search (`retriever.py -> HaqSetuRetriever.search()`) | `instruction=INSTRUCTION_ELIGIBILITY`, `dimensions=2048`, `role="query"` | **Exact** |
| `src/backend/retriever.py:178` (`search`, `hybrid`) | Live Search (`retriever.py -> HaqSetuRetriever.search()`) | `instruction=INSTRUCTION_ACTION`, `dimensions=2048`, `role="query"` | **Exact** |
| `src/backend/retriever.py:188` (`search`, `param2_2048`/`param2_256`) | Footnote for `param2_2048` & `param2_256` modes | `instruction=INSTRUCTION_INTENT`, `dimensions=2048`, `role="query"` (1 call) | **Exact** |

---

## 4. Secrets, Git Status & `.gitignore` Verification

- **Tracked Files Secret Scan (`git grep`):** 0 matches for API key prefixes (`sk-`, `AIza`, `gsk_`, `hf_`, `xox[baprs]-`, `AKIA`), `Bearer <token>`, or non-empty `BHARATGEN_API_KEY`.
- **Unstaged / Untracked Files Secret Scan (`grep` across `src/`, `evaluation/`, `tests/`, `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`):** 0 matches.
- **Tracked `*env*` Files (`git ls-files "*env*"`):** Only `.env.example` (blank `BHARATGEN_API_KEY=`). Local `.env` is `0600` (`-rw-------`) and ignored.
- **`.gitignore` Verification (`git check-ignore -v`):**
  - `.gitignore:2:.env` -> `.env`
  - `.gitignore:11:.venv/` -> `.venv`
  - `.gitignore:28:.code-review-graph/` -> `.code-review-graph`
  - `.gitignore:29:.claude*` -> `.claude`, `.claude-flow`, `.claude-test`

---

## 5. `code-review-graph` Health & Test Execution

### 5.1 `code-review-graph update && code-review-graph status && code-review-graph architecture`
- **Update result:** `Incremental: 4 files updated, 161 nodes, 509 edges (postprocess=full)`
- **Status:**
  - `Nodes: 238` | `Edges: 1029` | `Files: 16` | `Languages: html, json, python, yaml`
  - `Last updated: 2026-12-17T11:41:02`
  - `Built on branch: main` | `Built at commit: cd60c5219fdb`
- **Architecture:**
  - `status`: `"ok"`
  - Summary: `Architecture: 5 communities, 2 community pairs, 1 warning(s)`
  - Communities: `evaluation-evaluate` (129, json), `backend-parse` (39, python), `frontend-render` (24, html), `embeddathon` (16, yaml), `tests-eligibility` (14, python)
  - Warning (advisory): `High coupling (20 edges) between 'backend-parse' and 'tests-eligibility'` (reflects comprehensive unit testing of backend helpers).

### 5.2 Pytest Verification (`.venv/bin/pytest -v`)
- **Command:** `.venv/bin/pytest -v`
- **Result:** **10 passed in 0.32s** (0 failed, 0 skipped):
  - `tests/test_core.py::test_l2_normalize_and_matryoshka_slice` — PASSED
  - `tests/test_core.py::test_slot_extraction_hinglish` — PASSED
  - `tests/test_core.py::test_eligibility_evaluation` — PASSED
  - `tests/test_core.py::test_rrf_fusion_ranking` — PASSED
  - `tests/test_core.py::test_eligibility_adjustment_prefers_matching_scheme` — PASSED
  - `tests/test_core.py::test_marathi_state_detection_and_no_unmentioned_state_penalty` — PASSED
  - `tests/test_core.py::test_farmer_income_prefers_agriculture_over_women_scheme` — PASSED
  - `tests/test_core.py::test_clean_stringified_state_list_in_eligibility` — PASSED
  - `tests/test_retriever_offline.py::test_eval_queries_schema_and_canonical_ids` — PASSED
  - `tests/test_retriever_offline.py::test_retriever_bm25_offline_with_synthetic_npz` — PASSED
