# HaqSetu — Submission Form Cheat Sheet & Top-10 Jury Demo Script

> **Submit once (Team Lead only) before 9:00 PM IST, 17 Dec 2026:**  
> https://bharatgen.com/events/embeddathon/submissions/

---

## 1. Ready-to-Paste Submission Form Answers

- **Project name:** `HaqSetu (हक़सेतु)`
- **Use case:**
  > Millions of Indians search for government welfare schemes, scholarships, farmer support, or urgent legal help in their mother tongue or code-mixed Hinglish, while official rules are written in English or another state's language—causing keyword search (`BM25`) to fail (`0.000` MRR@5 on Bengali & Marathi). For example, a citizen asking in Marathi about old-age worker pension (*"असंघटित कामगारांसाठी वयाच्या ६० वर्षांनंतर दरमहा ३००० रुपये पेन्शन योजना"*) or in Hinglish about a UPI scam (*"online payment fraud ho gaya 25000 rupay kat gaye"*) immediately gets the exact verified scheme (`PM-SYM`) or emergency action (`Cyber Crime 1930`), required documents, official portal link, and a deterministic eligibility check.
- **What it does:**
  > HaqSetu is a zero-LLM cross-lingual citizen rights and welfare engine powered strictly by `Param2-Embedding-1.4B`. It combines asymmetric document indexing, concurrent 3-instruction query steering (intent, eligibility, documents), Matryoshka 256-d→2048-d + BM25 Reciprocal Rank Fusion, and deterministic regex slot checks to return verified schemes and legal remedies across 14+ Indian scripts.
- **Who it's for:**
  > Citizens across urban and rural India (farmers, unorganized workers, students, women, MSME owners, consumers), Common Service Centre (CSC / e-Seva) operators, and state/central public grievance desks.
- **Future plans / vision:**
  > Expand from 314 verified schemes and legal rights to all 4,693+ MyScheme entries and state-level circulars, integrate browser-native Web Speech input for low-literacy voice access without adding extra server AI models, and partner with BharatGen to deploy via WhatsApp and CSC kiosks nationwide.
- **GitHub repository link:** `https://github.com/nikhil49023/haqsetu-bharatgen-embeddathon`
- **Live demo link:** `https://haqsetu-on9h.onrender.com`
- **Languages tested on:** `Hindi, Hinglish, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Odia, Punjabi, Santali (Ol Chiki), Bodo, English`
- **Presentation link:** `extra/HaqSetu_Presentation.pptx` inside the repo (or upload to Google Drive set to *"Anyone with the link"*).

---

## 2. Top-10 Online Jury Demo Script (3 Minutes)

1. **0:00 – 0:35 | The Problem & Compliance Guarantee:**
   - Open HaqSetu and point to the top-right **Compliance Pill**: *"Single AI: param2-embedding (Zero LLM) | 314 Schemes | Embeddings Indexed"*.
   - Explain why no LLM is needed: citizens don't want hallucinated welfare advice—they want verified official entitlements, documents, and helplines in their own language.
2. **0:35 – 1:45 | Live Cross-Lingual + Zero-LLM Intelligence Demo:**
   - **Click Preset 1 (Hindi Farmer with Age/Income/Land Slots):** *"मेरे पिताजी किसान हैं, 2 एकड़ जमीन है और साल की कमाई 1 लाख है..."* → Show `PM-KISAN` at **#1**, point out the **deterministic regex slot extraction** (`Income: ₹1,00,000 • Land: 2 acres`) and green/amber eligibility pills.
   - **Click Preset 7 (Santali in Ol Chiki Script):** Show how even a low-resource script retrieves `PM-KISAN` / `PMFBY` #1 without any translation model!
   - **Click Preset 2 (Hinglish UPI Fraud):** Show `Cyber Crime Helpline 1930` at #1 with exact required documents (`UTR`, `Bank Statement`).
   - **Switch Language Title Toggle (`हिन्दी` / `தமிழ்` / `বাংলা`)** and point to the **Live 2D Cross-Lingual Vector Map** (orange query dot sitting beside cyan matched schemes) + **Model Call Audit Log** (proving every call goes only to `/v1/embeddings`).
3. **1:45 – 2:30 | Engineering Depth & Quantitative Proof:**
   - Scroll to the **Quantitative Benchmark Comparison** card at the bottom:
     - `BM25` Keyword Baseline: **26.7% R@1 | 41.7% R@5 | 0.324 MRR@5**
     - `Param2 (256-d Matryoshka)`: **71.7% R@1 | 91.7% R@5**
     - `HaqSetu Hybrid` (3-instruction steering + 256→2048 funnel + BM25 RRF + deterministic slot alignment): **93.3% Recall@1 | 100.0% Recall@5 | 0.964 MRR@5** across 14 scripts (beating `intfloat/multilingual-e5-large` at `71.7% / 83.3% / 0.763`).
4. **2:30 – 3:00 | Scale & Launch Readiness:**
   - Highlight the 314-scheme corpus (64 curated flagship + 250 MyScheme records), `10/10` passing tests, live Render deployment, `Dockerfile` / `render.yaml`, and roadmap to 4,693+ schemes + CSC kiosks.
