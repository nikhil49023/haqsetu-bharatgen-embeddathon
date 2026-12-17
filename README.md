# HaqSetu (हक़सेतु) — Cross-Lingual Citizen Rights, Welfare Schemes & Grievance Engine

> **BharatGen Embeddathon 2026 (Techfest, IIT Bombay)**  
> **Live Demo:** https://haqsetu-on9h.onrender.com  
> **Single AI Model Guarantee:** `bharatgenai/Param2-Embedding-1.4B` is the **only** AI model used in HaqSetu. No LLMs, no neural re-rankers, no external translation/ASR/OCR models run anywhere in the product.

---

## 1. What It Does & Who It's For
Millions of citizens in India search for government welfare schemes, financial aid, or legal protections in their mother tongue or code-mixed **Hinglish**, while official scheme guidelines and legal remedies are written in English or another regional language.

**HaqSetu** lets any citizen describe their situation in **any of India's 22 scheduled languages, English, or Hinglish** and immediately returns:
1. **Top Matched Central/State Schemes & Citizen Legal Rights** (Farmers, Health, Pensions, Education, Women, MSME, Cyber Fraud 1930, Consumer 1915, RTI, Free Legal Aid 15100, Labour).
2. **Zero-LLM Deterministic Eligibility Breakdown** (`Matched` / `Check Needed` / `Ineligible`) by extracting numeric attributes (`age`, `annual_income`, `land_acres`, `state`) via pure regex/rules.
3. **Required Documents, Official Portal Links & Helplines.**
4. **Live 2D Cross-Lingual Vector Map** (PCA projection showing the user's query landing next to matching schemes across scripts).

---

## 2. How HaqSetu Works (Research-Backed Architecture)
1. **Asymmetric Faceted Indexing (`NV-Embed`):** Each scheme/right is pre-embedded once across 3 semantic facets (`summary`, `eligibility`, `documents`) with **NO instruction** (`instruction=None`).
2. **Multi-Instruction Query Steering (`INSTRUCTOR`):** At query time, the same frozen `Param2-Embedding-1.4B` model is steered with 3 domain-specific task instructions (Situation, Eligibility, Action/Documents).
3. **Matryoshka Two-Stage Funnel (`MRL`):** Stage 1 performs a fast **256-d** coarse scan + **Okapi BM25** lexical search fused via **Reciprocal Rank Fusion (RRF, $k=60$)**; Stage 2 re-scores the union shortlist using full **2048-d** L2-normalized dot products.

---

## 3. Complete List of Model Calls Made by HaqSetu
Per competition rules, **every** call to an AI model in the entire codebase is listed below (`src/backend/param2_client.py`):

| Phase | File & Function | Endpoint & Model | Instruction | Dimensions | Purpose |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Offline Indexing** *(once)* | `src/backend/indexer.py` → `build_index()` | `POST /v1/embeddings` (`bharatgenai/Param2-Embedding-1.4B`) | `None` *(document mode)* | `2048` | Pre-embed corpus `summary`, `eligibility`, and `documents` facets into `src/data/corpus_embeddings.npz` |
| **Live Search** *(per query, `hybrid` mode)* | `src/backend/retriever.py` → `HaqSetuRetriever.search()` | `POST /v1/embeddings` (`bharatgenai/Param2-Embedding-1.4B`) | `INSTRUCTION_INTENT` | `2048` | Embed user query for situation/intent matching |
| **Live Search** *(per query, `hybrid` mode)* | `src/backend/retriever.py` → `HaqSetuRetriever.search()` | `POST /v1/embeddings` (`bharatgenai/Param2-Embedding-1.4B`) | `INSTRUCTION_ELIGIBILITY` | `2048` | Embed user query for eligibility rule matching |
| **Live Search** *(per query, `hybrid` mode)* | `src/backend/retriever.py` → `HaqSetuRetriever.search()` | `POST /v1/embeddings` (`bharatgenai/Param2-Embedding-1.4B`) | `INSTRUCTION_ACTION` | `2048` | Embed user query for document/helpline matching |

*(In `param2_2048` and `param2_256` modes, only 1 call with `INSTRUCTION_INTENT` is made. In `bm25` baseline mode, 0 model calls are made. Live API calls are also displayed in real time in the UI's **Model Call Audit Log**.)*

---

## 4. How to Run Locally

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure BharatGen Param 2 API credentials (NEVER commit .env)
cp .env.example .env
# Edit .env with your BHARATGEN_API_KEY and BHARATGEN_API_URL

# 3. Pre-compute corpus embeddings (runs once)
python -m src.backend.indexer

# 4. Run the full-stack app (FastAPI + Frontend UI at http://127.0.0.1:8000)
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000

# 5. Run quantitative evaluation (BM25 vs Param2-256d vs Param2-2048d vs Hybrid)
python -m evaluation.run_eval
```

---

## 5. Languages Tested & Quantitative Evaluation
- **14 Languages/Scripts Tested:** Bengali, Bodo, English, Gujarati, Hindi, Hinglish, Kannada, Malayalam, Marathi, Odia, Punjabi, Santali (Ol Chiki), Tamil, Telugu.
- **Corpus:** **314 verified Central/State schemes & citizen legal rights** (`src/data/corpus.json` + pre-computed `src/data/corpus_embeddings.npz`).
- **Evaluation Suite:** `evaluation/eval_queries.json` (60 natural citizen queries), `evaluation/run_eval.py`, `evaluation/results.md` (Overall, 14-Language, 8-Category, and External Rival benchmarks), and `evaluation/outputs.json` (full query-by-query outputs).

| Method | Recall@1 (%) | Recall@5 (%) | MRR@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` *(Keyword Baseline)* | 26.7% | 41.7% | 0.324 | 0.7 ms |
| `param2_256` *(Matryoshka 256-d)* | 71.7% | 91.7% | 0.801 | 1349.5 ms *(cold)* |
| `param2_2048` *(Single Instruction)* | 91.7% | 98.3% | 0.950 | 2.3 ms *(cached; ~919 ms cold)* |
| **`hybrid`** *(HaqSetu Multi-Instr + Funnel + RRF)* | **93.3%** | **100.0%** | **0.964** | 1216.3 ms *(2.9 ms cached)* |

- **Head-to-Head vs. External Multilingual Rivals** *(benchmarked offline outside `src/`; zero rival code bundled)*: `HaqSetu Hybrid` (`93.3% R@1 / 100.0% R@5 / 0.964 MRR@5`) outperforms `intfloat/multilingual-e5-large` (`71.7% / 83.3% / 0.763`, Santali `0.000`, Bodo `0.111`), `minishlab/potion-multilingual-128M` (`46.7% / 66.7% / 0.541`), `paraphrase-multilingual-MiniLM-L12-v2` (`38.3% / 53.3% / 0.444`), and `all-MiniLM-L6-v2` (`8.3% / 20.0% / 0.119`) on the exact same 60 queries & 314 schemes. Even BharatGen's `Param2-256d` Matryoshka slice (`0.801 MRR@5`) outperforms full `multilingual-e5-large` (`0.763`).
- **10/14 Languages at 1.000 MRR@5:** Hindi (`0.222 → 1.000`), Telugu (`0.067 → 1.000`), Bengali (`0.000 → 1.000`), Marathi (`0.000 → 1.000`), Gujarati (`0.083 → 1.000`), Kannada (`0.125 → 1.000`), Santali (`0.417 → 1.000`), Bodo (`0.333 → 1.000`), Odia (`0.250 → 1.000`), English (`1.000`).
- **Extras:** Jury pitch deck at [`extra/HaqSetu_Presentation.pptx`](extra/HaqSetu_Presentation.pptx), demo screenshots (`extra/demo_desktop.png`, `extra/demo_mobile.png`), submission guide at [`extra/DEMO_AND_SUBMISSION_GUIDE.md`](extra/DEMO_AND_SUBMISSION_GUIDE.md), and compliance report at [`extra/COMPLIANCE_AUDIT.md`](extra/COMPLIANCE_AUDIT.md).

---

## 6. Credits & References
- **AI Model:** BharatGen [`bharatgenai/Param2-Embedding-1.4B`](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B)
- **Open-Source Libraries:** `fastapi`, `uvicorn`, `httpx`, `numpy`, `scikit-learn`, `rank-bm25`, `pydantic`, `python-dotenv`, `pytest`
- **Public Information Sources:** Official Government of India portals (`pmkisan.gov.in`, `pmfby.gov.in`, `pmjay.gov.in`, `myscheme.gov.in`, `scholarships.gov.in`, `cybercrime.gov.in`, `consumerhelpline.gov.in`, `rtionline.gov.in`, `nalsa.gov.in`, `samadhan.labour.gov.in`, `nfsa.gov.in`) and Hugging Face public dataset [`smartduketech/indian-government-schemes-2025`](https://huggingface.co/datasets/smartduketech/indian-government-schemes-2025)
- **Research Foundations:** NV-Embed (`arXiv:2405.17428`), Matryoshka Representation Learning (`arXiv:2205.13147`), INSTRUCTOR (`arXiv:2212.09741`), Reciprocal Rank Fusion (Cormack et al., SIGIR 2009), MTEB/MMTEB (`arXiv:2210.07316`, `arXiv:2502.13595`).
