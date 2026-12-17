# HaqSetu Quantitative Evaluation Results

Evaluated on **60 cross-lingual & Hinglish queries** across **14 languages/scripts** (Bengali, Bodo, English, Gujarati, Hindi, Hinglish, Kannada, Malayalam, Marathi, Odia, Punjabi, Santali, Tamil, Telugu) over **314 verified schemes & citizen rights**.

## 1. Overall Retrieval Comparison

| Method | Recall@1 (%) | Recall@5 (%) | MRR@5 | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` | **26.7%** | **41.7%** | **0.324** | 0.7 |
| `param2_256` | **71.7%** | **91.7%** | **0.801** | 1349.5 |
| `param2_2048` | **91.7%** | **98.3%** | **0.95** | 2.3 |
| `hybrid` | **93.3%** | **100.0%** | **0.964** | 1216.3 |

## 2. Per-Language Breakdown (14 Scripts: BM25 vs. Param2-256d vs. Param2-2048d vs. HaqSetu Hybrid)

| Language | Queries | BM25 MRR@5 | Param2-256d MRR@5 | Param2-2048d MRR@5 | HaqSetu Hybrid MRR@5 | Hybrid Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bengali | 3 | 0.0 | 0.833 | 1.0 | **1.0** | **100.0%** |
| Bodo | 3 | 0.333 | 0.778 | 1.0 | **1.0** | **100.0%** |
| English | 4 | 1.0 | 0.833 | 0.875 | **1.0** | **100.0%** |
| Gujarati | 4 | 0.083 | 1.0 | 1.0 | **1.0** | **100.0%** |
| Hindi | 9 | 0.222 | 0.852 | 0.944 | **1.0** | **100.0%** |
| Hinglish | 8 | 0.792 | 0.875 | 0.938 | **0.938** | **100.0%** |
| Kannada | 4 | 0.125 | 0.875 | 1.0 | **1.0** | **100.0%** |
| Malayalam | 4 | 0.25 | 0.675 | 1.0 | **0.833** | **100.0%** |
| Marathi | 3 | 0.0 | 1.0 | 1.0 | **1.0** | **100.0%** |
| Odia | 4 | 0.25 | 0.625 | 1.0 | **1.0** | **100.0%** |
| Punjabi | 4 | 0.333 | 0.625 | 0.75 | **0.875** | **100.0%** |
| Santali | 3 | 0.417 | 0.5 | 1.0 | **1.0** | **100.0%** |
| Tamil | 4 | 0.125 | 0.875 | 1.0 | **0.875** | **100.0%** |
| Telugu | 3 | 0.067 | 0.667 | 0.833 | **1.0** | **100.0%** |

## 3. Per-Domain Category Breakdown (BM25 vs. HaqSetu Hybrid)

| Domain Category | Queries | BM25 MRR@5 | HaqSetu Recall@1 | HaqSetu Recall@5 | HaqSetu MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Agriculture & Farmers | 9 | 0.741 | 100.0% | 100.0% | **1.0** |
| Business, Jobs & MSME | 6 | 0.2 | 83.3% | 100.0% | **0.917** |
| Citizen Legal Rights | 15 | 0.289 | 100.0% | 100.0% | **1.0** |
| Education & Students | 5 | 0.2 | 60.0% | 100.0% | **0.8** |
| Health & Insurance | 4 | 0.562 | 100.0% | 100.0% | **1.0** |
| Housing & Welfare | 7 | 0.143 | 100.0% | 100.0% | **1.0** |
| Pension & Workers | 6 | 0.333 | 83.3% | 100.0% | **0.889** |
| Women & Child Welfare | 8 | 0.125 | 100.0% | 100.0% | **1.0** |

*(Note: `param2_2048` shows warm-cache latency when evaluated immediately after `param2_256` because both share the `INSTRUCTION_INTENT` query cache; cold single-instruction Param 2 calls average ~0.9s and concurrent 3-instruction `hybrid` calls average ~1.7–2.0s.)*

---

## 4. External Offline Rival Model Benchmark *(Outside Product)*

> **Compliance Note:** Rival models below were benchmarked offline in an isolated external environment on the exact same 314-scheme corpus and 60-query / 14-script test set. **None** of these models or libraries exist in `src/` or `requirements.txt`; `Param2-Embedding-1.4B` remains the **only** AI model in HaqSetu.

| Model | Recall@1 (%) | Recall@5 (%) | MRR@5 | Santali / Bodo MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| `sentence-transformers/all-MiniLM-L6-v2` | 8.3% | 20.0% | 0.119 | 0.000 / 0.067 |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 38.3% | 53.3% | 0.444 | 0.000 / 0.000 |
| `minishlab/potion-multilingual-128M` | 46.7% | 66.7% | 0.541 | 0.000 / 0.000 |
| `intfloat/multilingual-e5-large` | 71.7% | 83.3% | 0.763 | 0.000 / 0.111 |
| `param2_256` *(Matryoshka 256-d)* | 71.7% | 91.7% | 0.801 | 0.5 / 0.778 |
| `param2_2048` *(Single Instruction)* | 91.7% | 98.3% | 0.95 | 1.0 / 1.0 |
| **`HaqSetu Hybrid` (`Param2` + Funnel + RRF + Slots)** | **93.3%** | **100.0%** | **0.964** | **1.0 / 1.0** |
