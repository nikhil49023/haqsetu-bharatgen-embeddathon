# BharatGen Embeddathon 2026 — Research Knowledge Bank

> **Compiled:** 17 December 2026, 10:16 AM IST  
> **Sources:** Official Problem Statement PDF, `bharatgen.com/events/embeddathon/`, `bharatgen.com/events/embeddathon/submissions/`, `bharatgen.com/blogs/introducing-param-2-embedding-model/`, `huggingface.co/bharatgenai/Param2-Embedding-1.4B`

---

## 1. Competition Rules, Timeline & Submission Checklist

### Timeline (IST — 17 Dec 2026)
- **Extended Submission Deadline:** **Thursday, 17 Dec 2026, 9:00 PM IST** (originally 6:00 PM in PDF; extended on `bharatgen.com/events/embeddathon/submissions/`).
- **Shortlisting:** Top 10 teams demo online to the jury (details emailed directly).
- **Winners Announced:** **Tuesday, 22 Dec 2026**.

### Strict Compliance Rules
1. **Single AI Model Rule:** `Param 2 Embedding` (`Param2-Embedding-1.4B`) is the **ONLY** AI model allowed inside the product.
   - **Prohibited inside the product:** LLMs, other embedding models, neural re-rankers, AI translation models, AI ASR/TTS, AI OCR.
   - **Violation Penalty:** Any hidden model call leads to **disqualification**.
   - **Allowed:** AI coding tools to write code; non-AI open-source libraries (`numpy`, `faiss`, `rank_bm25`, `scikit-learn`, `fastapi`, `nextjs`, `streamlit`, etc.); public datasets with credit.
2. **Multi-Lingual Requirement:** Must work in **at least 2 languages** (Param 2 covers English + 22 scheduled Indian languages + Hinglish/code-mixed text).
3. **End-to-End Working Product:** Judges score the working product directly; no initial live pitch.
4. **API Key Security:** **Never commit `.env` or the real API key** to the public GitHub repo.

### Required Repository Structure
Judges look in the exact same places in every repo:
```text
README.md          # What it does, who it's for, how to run, EVERY model call, results, languages tested, credits
.env.example       # Variable names only (e.g., BHARATGEN_API_KEY=)
.gitignore         # Must include .env
requirements.txt   # Or package.json
src/               # All backend + frontend code
evaluation/        # Test queries, outputs, quantitative results (compare with keyword search!)
extra/             # Optional: slides, screenshots, demo video
```

### Judging Criteria
1. **Usefulness & India Impact** (how well it serves real people in India)
2. **End-to-End Functionality** (works reliably without errors)
3. **Result Quality** (accuracy, cross-lingual retrieval quality)
4. **Clarity of Explanation** (README, UI, evaluation)

### Prizes
- **Winner:** ₹1,00,000
- **Runner-up:** ₹50,000
- **Top 5 Teams:** BharatGen mentorship (prototype → launch) + public launch platform

---

## 2. Technical Deep-Dive: `Param2-Embedding-1.4B`

### Architecture & Specs
| Property | Value |
| :--- | :--- |
| **Total Parameters** | 1.42B (1.24B bidirectional encoder + 0.19B latent-attention pooling head) |
| **Layers / Attention** | 16 layers, Grouped-Query Bidirectional Attention (32 query heads, 8 KV heads) |
| **Pooling Head** | Latent attention, 512 learned latents, 8 heads; mean over text tokens |
| **Embedding Dimensions** | **2048** (Matryoshka-sliceable to **1024 / 512 / 256** without retraining) |
| **Normalization** | L2-normalized (`similarity = dot_product(q, d)`) |
| **Max Context Length** | **2048 tokens** |
| **Vocabulary / Precision** | 128,000 tokens / `bfloat16` |
| **License** | Apache 2.0 |

### Benchmarks (from BharatGen Model Card & Launch Blog)
- **MTEB(Indic, v1):** **79.97** (Mean, Task) / **82.19** (Mean, TaskType) — ranks #1 vs. 7B–27B open models (`FlowVec-v2` 78.96, `F2LLM-v2-14B` 78.85, `Qwen3-Embedding-8B` 76.10).
- **MTEB(eng, v2):** 68.62 (#46 of 366).
- **Speed (H100):** **7.5 ms** p50 / **8.3 ms** p95 per query; **688 docs/s** indexing.
- **Dimension Slicing Retention:**
  - `2048-d`: 79.97 MTEB(Indic, v1)
  - `1024-d`: 79.93 (-0.04)
  - `512-d`: 79.69 (-0.28)
  - `256-d`: 79.12 (-0.85, **8x smaller storage & faster scan**)

### Critical Usage Rules (Why Most Teams Underperform)
1. **Asymmetric Instruction Format:**
   - Input structure: `BOS + "<instruction>: " + text`
   - **Queries MUST have an instruction** (e.g., `"Retrieve text based on user query."`). The instruction is attended to by text tokens to steer the vector, **but not pooled** into the final embedding.
   - **Documents / Passages MUST NOT have an instruction** (raw text only).
2. **OpenAI-Compatible API Format (`/v1/embeddings`):**
   ```json
   {
     "input": ["किसान पेंशन योजना क्या है?"],
     "instruction": "Retrieve text based on user query.",
     "dimensions": 1024
   }
   ```
   *(Note: Even if the server exposes `/v1/rerank`, do **NOT** call it—competition rules forbid re-rankers. Stick strictly to `/v1/embeddings` + local dot product.)*
3. **Known Strengths & Limitations (Cite Honestly in Evaluation):**
   - **Strengths:** Cross-script & code-mixed Hinglish (e.g., `"doodh"` → `"milk"`, `"research analyst apne recommend kiye shares trade kar sakta hai kya?"` → SEBI circular), and low-resource scripts like **Santali** (Ol Chiki) & **Bodo** where `Qwen3-Embedding-8B` and `bge-m3` fail.
   - **Limitations:** Pure retrieval subset on MTEB(Indic, v1) is 89.9 (vs Qwen3-8B 94.7); **Manipuri** is better than alternatives (32.6 vs 1.6) but still weak.

### Supported Languages (23 Total)
English + 22 Scheduled Indian Languages: Assamese, Bengali, Bodo, Dogri, Gujarati, Hindi, Kannada, Kashmiri, Konkani, Maithili, Malayalam, Manipuri (Meitei), Marathi, Nepali, Odia, Punjabi, Sanskrit, Santali, Sindhi, Tamil, Telugu, Urdu.

---

## 3. Winning Product Engineering Patterns (Zero-LLM)

Because **no LLM is allowed**, winning products turn vector similarity into **structured, deterministic, explainable UI**:
1. **Multi-Instruction Query Steering:** Call `Param2-Embedding-1.4B` with 2–3 targeted `instruction` strings for the same query to independently rank *Intent/Relevance*, *Eligibility*, and *Required Action*.
2. **Two-Stage Matryoshka + Hybrid BM25:**
   - Stage 1: Fast `256-d` dot-product scan + `BM25` lexical score (catches exact scheme acronyms, section numbers like `Section 420` / `PM-KISAN`).
   - Stage 2: Exact `2048-d` dot-product re-scoring on top candidates.
3. **Deterministic Slot Extraction:** Use regex/keyword rules (no AI!) to extract `age`, `income`, `land_acres`, `state`, `gender`, `occupation` from queries and cross-check against structured scheme/law metadata.
4. **Live Vector Space Visualization:** Project query + top/bottom documents via PCA/SVD (fitted on the pre-computed corpus matrix) into 2D so judges visually see Hindi, Tamil, Santali, and Hinglish queries landing next to the right English/regional documents.

---

## 4. Foundational Research Papers & Reference GitHub Repositories

### Core Research Papers (Directly Applicable to Our Architecture)
1. **Latent Attention & Bidirectional Embedding Architecture**
   - *NV-Embed: Improved Techniques for Training LLMs as Generalist Embedding Models* (Lee et al., 2024) — [arXiv:2405.17428](https://arxiv.org/abs/2405.17428)
   - **Why it matters:** Explains the exact latent-attention pooling + bidirectional attention + instruction-steering paradigm that `Param2-Embedding-1.4B` uses (where instructions are attended to by text tokens but not pooled).
2. **Matryoshka Two-Stage Retrieval (256-d → 2048-d)**
   - *Matryoshka Representation Learning* (Kusupati et al., NeurIPS 2022) — [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
   - **Why it matters:** Theoretical foundation for slicing `2048-d` Param 2 vectors to `256-d` for fast coarse retrieval and re-scoring top candidates at `2048-d` (up to 14× speedups at scale with minimal accuracy loss).
3. **Instruction-Steered Zero-Shot Embeddings**
   - *One Embedder, Any Task: Instruction-Finetuned Text Embeddings (INSTRUCTOR)* (Su et al., ACL 2023) — [arXiv:2212.09741](https://arxiv.org/abs/2212.09741)
   - **Why it matters:** Validates using task-specific query instructions (`BOS + "<instruction>: " + text`) to steer a single frozen embedding model across multiple retrieval facets without fine-tuning.
4. **Hybrid Dense + Sparse Fusion (Zero-Parameter)**
   - *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (Cormack, Clarke, & Büttcher, SIGIR 2009)
   - **Why it matters:** Gives the exact parameter-free formula $\text{RRF}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$ ($k=60$) to combine Param 2 semantic rankings with BM25 lexical rankings without score calibration issues.
5. **Indic & Zero-Shot Retrieval Evaluation Methodology**
   - *MTEB: Massive Text Embedding Benchmark* (Muennighoff et al., 2022 — [arXiv:2210.07316](https://arxiv.org/abs/2210.07316)) & *MMTEB: Massive Multilingual Text Embedding Benchmark* (2025 — [arXiv:2502.13595](https://arxiv.org/abs/2502.13595))
   - *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (Thakur et al., NeurIPS 2021)
   - **Why it matters:** Standardizes our `evaluation/` metrics (Recall@K, MRR@K, NDCG@K) and justifies benchmarking Param 2 against a strong BM25 baseline.

### Reference GitHub Repositories
- **`embeddings-benchmark/mteb`** ([github.com/embeddings-benchmark/mteb](https://github.com/embeddings-benchmark/mteb)) — Official `MTEB(Indic, v1)` task definitions and evaluation patterns.
- **`RAIVNLab/MRL`** ([github.com/RAIVNLab/MRL](https://github.com/RAIVNLab/MRL)) — Official Matryoshka Representation Learning reference for multi-granularity vector search.
- **`xlang-ai/instructor-embedding`** ([github.com/xlang-ai/instructor-embedding](https://github.com/xlang-ai/instructor-embedding)) — Reference patterns for instruction-prefixed asymmetric query/document encoding.
- **`facebookresearch/faiss`** ([github.com/facebookresearch/faiss](https://github.com/facebookresearch/faiss)) — High-speed dense vector indexing and cosine/dot-product search.
- **`dorianbrown/rank_bm25`** ([github.com/dorianbrown/rank_bm25](https://github.com/dorianbrown/rank_bm25)) — Lightweight Okapi BM25/BM25+ implementation for our hybrid keyword baseline & RRF fusion.
- **`AI4Bharat/indic_nlp_library`** ([github.com/anoopkunchukuttan/indic_nlp_library](https://github.com/anoopkunchukuttan/indic_nlp_library)) — Indic script normalization and tokenization utilities (non-AI, rule-based) for clean preprocessing.
- **`DNSdecoded/IndicRAG`** & **`MrAshwin2142/indic-rag`** — Community reference patterns for Indic hybrid BM25 + dense retrieval and code-mixed transliteration handling *(Note: strip all LLM generation components to stay 100% compliant with Embeddathon rules)*.

