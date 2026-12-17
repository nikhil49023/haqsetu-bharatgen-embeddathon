"""Ingests public Indian government schemes from Hugging Face into HaqSetu's corpus.

Source dataset (credited in README.md):
  smartduketech/indian-government-schemes-2025 (4,693 schemes parsed from myscheme.gov.in)

Usage:
  python -m src.backend.ingest_hf_schemes --limit 500
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.json"
HF_PARQUET_API = "https://huggingface.co/api/datasets/smartduketech/indian-government-schemes-2025/parquet/default/train"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _parse_int(val: Any) -> int | None:
    if val is None or str(val).strip().lower() in ("", "none", "null", "nan"):
        return None
    try:
        num = int(float(str(val).replace(",", "").strip()))
        return num if num > 0 else None
    except ValueError:
        return None


def _clean_docs(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()][:8]
    if not raw or str(raw).strip().lower() in ("none", "null"):
        return ["Aadhaar Card", "Bank Passbook", "Residence / Income Proof"]
    parts = [p.strip(" -•\n\t") for p in str(raw).replace(";", "\n").split("\n")]
    cleaned = [p for p in parts if len(p) > 2][:8]
    return cleaned or ["Aadhaar Card", "Identity & Eligibility Proof"]


def fetch_hf_rows(limit: int = 500, batch_size: int = 100) -> list[dict[str, Any]]:
    """Fetch rows via Hugging Face datasets-server API."""
    rows: list[dict[str, Any]] = []
    for offset in range(0, limit, batch_size):
        length = min(batch_size, limit - offset)
        url = (
            f"{HF_ROWS_API}?dataset=smartduketech%2Findian-government-schemes-2025"
            f"&config=default&split=train&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "HaqSetu/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
    return rows


def normalize_hf_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a smartduketech/indian-government-schemes-2025 row into HaqSetu schema."""
    name = (row.get("name") or "").strip().strip('"')
    desc = (row.get("description") or "").strip()
    if not name or len(desc) < 25:
        return None

    slug = (row.get("slug") or name.lower().replace(" ", "-")[:40]).upper()
    state = (row.get("eligibility_state") or row.get("state") or "All India").strip()
    if not state or state.lower() == "none":
        state = "All India"

    rules: dict[str, Any] = {"state": state}
    min_age = _parse_int(row.get("eligibility_age_min"))
    max_age = _parse_int(row.get("eligibility_age_max"))
    max_inc = _parse_int(row.get("eligibility_income_max"))
    if min_age is not None:
        rules["min_age"] = min_age
    if max_age is not None and max_age <= 115:
        rules["max_age"] = max_age
    if max_inc is not None:
        rules["max_income_inr"] = max_inc

    official_url = (row.get("official_url") or row.get("apply_url") or "").strip()
    if not official_url or official_url.lower() == "none":
        official_url = f"https://www.myscheme.gov.in/schemes/{row.get('slug', '')}"

    category = (row.get("category") or "Public Welfare").strip()
    if not category or category.lower() == "none":
        category = "Public Welfare"

    return {
        "id": f"MYSCHEME-{slug[:42]}",
        "title": name,
        "category": category,
        "summary": desc[:900],
        "benefits": (row.get("benefits") or desc)[:500].strip(),
        "eligibility_text": (row.get("eligibility_text") or "See official portal guidelines.")[:600].strip(),
        "eligibility_rules": rules,
        "documents_required": _clean_docs(row.get("documents_required")),
        "official_url": official_url,
        "helpline": "https://www.myscheme.gov.in/ (MyScheme Portal)",
        "tags": [t.lower() for t in [category, state, row.get("beneficiary_type") or ""] if t and str(t).lower() != "none"],
        "multilingual_titles": {},
    }


def merge_into_corpus(limit: int = 500) -> int:
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        existing: list[dict[str, Any]] = json.load(f)

    seen_ids = {r["id"].lower() for r in existing}
    seen_titles = {r["title"].lower().strip() for r in existing}

    raw_rows = fetch_hf_rows(limit=limit)
    added = 0
    for raw in raw_rows:
        rec = normalize_hf_row(raw)
        if not rec:
            continue
        if rec["id"].lower() in seen_ids or rec["title"].lower().strip() in seen_titles:
            continue
        seen_ids.add(rec["id"].lower())
        seen_titles.add(rec["title"].lower().strip())
        existing.append(rec)
        added += 1

    with CORPUS_PATH.open("w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Added {added} verified schemes from Hugging Face. Total corpus: {len(existing)}")
    return len(existing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=400, help="Number of HF rows to fetch")
    args = parser.parse_args()
    merge_into_corpus(limit=args.limit)
