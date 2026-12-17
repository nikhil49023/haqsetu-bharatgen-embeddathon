# Engineering Knowledge Base — Scraped Research Papers & Implementation Blueprint

> **Sources Scraped via `firecrawl-local` (`v2/scrape`):**
> - `Param2-Embedding-1.4B` Model Card & BharatGen Launch Blog
> - **NV-Embed** ([arXiv:2405.17428v3](https://arxiv.org/html/2405.17428v3), ICLR 2025 Spotlight)
> - **Matryoshka Representation Learning (MRL)** ([arXiv:2205.13147v4](https://arxiv.org/html/2205.13147v4), NeurIPS 2022)
> - **INSTRUCTOR** ([arXiv:2212.09741v3](https://arxiv.org/html/2212.09741v3), ACL 2023 Findings)
> - **MMTEB** ([arXiv:2502.13595v1](https://arxiv.org/html/2502.13595v1))
> - `dorianbrown/rank_bm25`, `RAIVNLab/MRL`, `embeddings-benchmark/mteb`

---

## 1. Architectural Ground Truth (`NV-Embed` + `Param2-Embedding-1.4B`)

From **NV-Embed §3.1–3.2** and **Param2 Model Card**:
- **Why Mean/EOS Pooling Fails:** Mean pooling dilutes key phrases; `<EOS>` pooling suffers from recency bias.
- **Latent Attention Pooling:** Decoder/encoder hidden states $Q \in \mathbb{R}^{l \times d}$ cross-attend to a trainable latent dictionary $K = V \in \mathbb{R}^{r \times d}$ ($r = 512$, $8$ heads):
  $$O = \text{softmax}(QK^T)V$$
  followed by MLP + mean pooling over text tokens only (**instruction tokens are attended to, NOT pooled**) + **L2-normalization**.
- **Engineering Implication for HaqSetu:**
  1. Never strip or truncate the query instruction; it actively steers $Q$ via cross-attention.
  2. Always embed **documents with NO instruction** (`instruction=None`).
  3. Because vectors are L2-normalized, **dot product = cosine similarity** (`q @ D.T`).

---

## 2. Instruction Engineering Rules (`INSTRUCTOR` §4.1–4.5)

Empirical findings from **INSTRUCTOR**:
1. **Detailed Instructions Beat Generic Tags (§4.3):** Performance improves monotonically from `No Instruction` → `Dataset Tag` → `Simple Domain` → `Detailed Task+Domain Instruction`.
2. **Domain Shift Mitigation (§4.5):** Rich instructions yield **+20.2% to +21.8% relative gains** on unseen domains.
3. **Asymmetric Multi-Facet Querying:** We can steer the same frozen `Param2-Embedding-1.4B` endpoint with 3 detailed instructions:
   - **Situation / Intent:** `"Represent this Indian citizen's problem in any language to retrieve relevant central or state government welfare schemes, legal rights, and public services:"`
   - **Eligibility Matching:** `"Represent the citizen's demographic, occupation, income, and landholding details to match official scheme eligibility criteria:"`
   - **Action & Documents:** `"Represent the citizen's request to find required identity documents, application portals, and grievance helplines:"`

---

## 3. Adaptive & Funnel Retrieval (`MRL` §4.3.1)

From **Matryoshka Representation Learning (§4.3.1)**:
- **Adaptive Retrieval (AR):** Shortlist top $K$ candidates using prefix dimension $D_s$ (`256-d`, which retains `79.12` vs `79.97` on MTEB(Indic, v1)), then re-rank with full $D_r = 2048$-d.
- **Funnel Retrieval Cascade:** Halve shortlist size while doubling representation size across `256 → 512 → 1024 → 2048` dimensions.
- **Why Slicing Works Without Retraining:** Keep the first $N$ coordinates of the `2048-d` vector and **re-normalize** (`v[:N] / np.linalg.norm(v[:N])`), or pass `"dimensions": N` to the Param 2 `/v1/embeddings` API.

---

## 4. Hybrid Dense + Sparse Fusion (`RRF` + `BM25` + `BEIR`)

From **Cormack et al. (SIGIR 2009)** and **BEIR (NeurIPS 2021)**:
- **Why Hybrid:** Dense embeddings excel at cross-lingual semantics (Santali/Hindi/Tamil/Hinglish → English), while `BM25Okapi` catches exact scheme acronyms (`PM-KISAN`, `AB-PMJAY`), legal section numbers (`Section 303 BNS`, `RTI`), and numeric thresholds.
- **Reciprocal Rank Fusion (RRF):** Parameter-free, immune to score-scale mismatch:
  $$\text{RRF}(d) = \frac{w_{\text{dense}}}{60 + r_{\text{param2}}(d)} + \frac{w_{\text{bm25}}}{60 + r_{\text{bm25}}(d)}$$
- **Evaluation Standard (`MTEB` / `BEIR`):** Report **Recall@1**, **Recall@5**, **MRR@5**, **Cross-Lingual Consistency**, and **Latency (ms)** comparing:
  1. `BM25` (Keyword Baseline)
  2. `Param2 (256-d)`
  3. `Param2 (2048-d)`
  4. `HaqSetu Hybrid (Multi-Instruction + RRF)`
