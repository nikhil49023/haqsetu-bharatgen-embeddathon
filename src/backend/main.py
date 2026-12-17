"""FastAPI server for HaqSetu (Cross-Lingual Citizen Rights & Schemes Engine)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .param2_client import Param2Client
from .retriever import HaqSetuRetriever
from .visualizer import VectorMapProjector

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
CORPUS_PATH = DATA_DIR / "corpus.json"
EMBEDDINGS_PATH = DATA_DIR / "corpus_embeddings.npz"

PRESET_QUERIES = [
    {"lang": "Hindi", "query": "मेरे पिताजी किसान हैं, 2 एकड़ जमीन है और साल की कमाई 1 लाख है, कौन सी सरकारी योजना मिलेगी?"},
    {"lang": "Hinglish", "query": "online payment fraud ho gaya 25000 rupay kat gaye, turant complaint kaha kare?"},
    {"lang": "Tamil", "query": "மருத்துவ காப்பீடு திட்டம் ஏழை குடும்பங்களுக்கு 5 லட்சம் வரை இலவச சிகிச்சை"},
    {"lang": "Telugu", "query": "చిన్న వ్యాపారం ప్రారంభించడానికి తక్కువ వడ్డీ రుణం ఎక్కడ దొరుకుతుంది"},
    {"lang": "Bengali", "query": "কলেজে পড়ার জন্য ছাত্রবৃত্তি ও শিক্ষার ঋণ প্রকল্প কী আছে"},
    {"lang": "Marathi", "query": "असंघटित कामगारांसाठी पेन्शन आणि अपघात विमा योजना कोणती आहे"},
    {"lang": "Santali", "query": "ᱪᱟᱥᱤ ᱠᱚ ᱞᱟᱹᱜᱤᱫ ᱥᱚᱨᱠᱟᱨᱤ ᱴᱟᱠᱟ ᱟᱨ ᱵᱤᱢᱟ ᱡᱚᱡᱚᱱᱟ"},
    {"lang": "Bodo", "query": "गोरिब नखरनि थाखाय न' बानायनो सरकारी अनसुंथाय"},
    {"lang": "English (RTI/Legal)", "query": "Government office is delaying my ration card for 6 months, how do I file a legal complaint or RTI?"},
]

app = FastAPI(
    title="HaqSetu API",
    description="Cross-Lingual Citizen Rights, Schemes & Grievance Engine powered strictly by Param2-Embedding-1.4B",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Param2Client()
_retriever: HaqSetuRetriever | None = None
_projector: VectorMapProjector | None = None


def _get_engine() -> tuple[HaqSetuRetriever, VectorMapProjector]:
    global _retriever, _projector
    if _retriever is None:
        _retriever = HaqSetuRetriever(CORPUS_PATH, EMBEDDINGS_PATH, client)
        _projector = VectorMapProjector(_retriever.emb_summary_2048, _retriever.records)
    assert _projector is not None
    return _retriever, _projector


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "param2_2048", "param2_256", "bm25"] = "hybrid"


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
def health() -> dict:
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        corpus_count = len(json.load(f))
    return {
        "status": "ok",
        "only_ai_model": client.model,
        "api_configured": client.is_configured,
        "embeddings_indexed": EMBEDDINGS_PATH.exists(),
        "corpus_count": corpus_count,
    }


@app.get("/api/presets")
def presets() -> dict:
    return {"presets": PRESET_QUERIES}


@app.get("/api/audit")
def audit() -> dict:
    return client.get_audit_summary()


@app.post("/api/search")
def search(req: SearchRequest) -> dict:
    try:
        retriever, projector = _get_engine()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        out = retriever.search(req.query, top_k=req.top_k, mode=req.mode)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    top_ids = {r["id"] for r in out["results"]}
    q_vec = out.pop("query_vector_2048", None)
    out["vector_map"] = projector.project_with_query(req.query, q_vec, top_ids)
    out["audit"] = client.get_audit_summary()
    return out
