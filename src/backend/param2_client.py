"""Param 2 Embedding API client with Matryoshka slicing and strict model-call auditing.

Only calls the BharatGen Param 2 Embedding (/v1/embeddings) endpoint.
No LLMs, rerankers, or secondary embedding models are used anywhere.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_URL = "https://api.bharatgen.com/v1/embeddings"
DEFAULT_MODEL = "param2-embedding"
VALID_DIMENSIONS = (256, 512, 1024, 2048)


@dataclass
class ModelCallRecord:
    """Audit record for a single Param 2 Embedding API call."""

    timestamp_ist: str
    endpoint: str
    model: str
    role: str  # "query" or "document"
    instruction: str | None
    batch_size: int
    dimensions: int
    latency_ms: float
    status: str
    cached: bool = False


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D array along the last axis."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def slice_matryoshka(vectors: np.ndarray, dim: int) -> np.ndarray:
    """Slice 2048-d embeddings to a smaller Matryoshka prefix and re-normalize."""
    if dim not in VALID_DIMENSIONS:
        raise ValueError(f"dim must be one of {VALID_DIMENSIONS}, got {dim}")
    if vectors.shape[-1] < dim:
        raise ValueError(f"Cannot slice {vectors.shape[-1]}-d vector to {dim}-d")
    if vectors.shape[-1] == dim:
        return l2_normalize(vectors)
    return l2_normalize(vectors[..., :dim])


class Param2Client:
    """Synchronous/async client for BharatGen Param2-Embedding-1.4B."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("BHARATGEN_API_KEY")
            or os.getenv("PARAM_API_KEY")
            or ""
        ).strip()
        self.api_url = (api_url or os.getenv("BHARATGEN_API_URL", DEFAULT_API_URL)).strip()
        self.model = (model or os.getenv("PARAM2_MODEL_NAME", DEFAULT_MODEL)).strip()
        self.timeout = timeout
        self._lock = threading.Lock()
        self._audit_log: deque[ModelCallRecord] = deque(maxlen=200)
        self._total_calls = 0
        self._query_cache: OrderedDict[tuple[str, int, str, tuple[str, ...]], np.ndarray] = OrderedDict()
        self._cache_maxsize = 256

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_url)

    def get_audit_summary(self) -> dict[str, Any]:
        """Return model-call audit log for UI transparency and compliance checks."""
        with self._lock:
            return {
                "only_ai_model": self.model,
                "endpoint": self.api_url,
                "total_api_calls": self._total_calls,
                "recent_calls": [asdict(r) for r in list(self._audit_log)[-25:]],
            }

    def embed_texts(
        self,
        texts: list[str],
        instruction: str | None = None,
        dimensions: int = 2048,
        role: str = "query",
    ) -> np.ndarray:
        """Embed texts via Param 2 /v1/embeddings and return L2-normalized float32 array.

        Per Param2-Embedding-1.4B spec:
        - Queries MUST pass a task instruction.
        - Documents MUST pass instruction=None.
        """
        if not texts:
            return np.zeros((0, dimensions), dtype=np.float32)
        if dimensions not in VALID_DIMENSIONS:
            raise ValueError(f"dimensions must be in {VALID_DIMENSIONS}, got {dimensions}")
        if not self.is_configured:
            raise RuntimeError(
                "BHARATGEN_API_KEY or BHARATGEN_API_URL is missing. "
                "Add them to .env before calling Param 2 Embedding."
            )

        cache_key = (self.model, dimensions, instruction or "", tuple(texts))
        if role == "query":
            t_cache = time.perf_counter()
            with self._lock:
                cached_arr = self._query_cache.get(cache_key)
                if cached_arr is not None:
                    self._query_cache.move_to_end(cache_key)
                    self._audit_log.append(
                        ModelCallRecord(
                            timestamp_ist=time.strftime("%Y-%m-%d %H:%M:%S"),
                            endpoint=self.api_url,
                            model=self.model,
                            role=role,
                            instruction=instruction,
                            batch_size=len(texts),
                            dimensions=dimensions,
                            latency_ms=round((time.perf_counter() - t_cache) * 1000.0, 2),
                            status="cached",
                            cached=True,
                        )
                    )
                    return cached_arr.copy()

        payload: dict[str, Any] = {
            "input": texts,
            "model": self.model,
            "dimensions": dimensions,
        }
        if instruction:
            payload["instruction"] = instruction

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        status = "ok"
        try:
            for attempt in range(2):
                try:
                    with httpx.Client(timeout=self.timeout) as client:
                        resp = client.post(self.api_url, json=payload, headers=headers)
                        resp.raise_for_status()
                        body = resp.json()
                    break
                except httpx.TransportError:
                    if attempt == 1:
                        raise
                    time.sleep(0.25)
        except Exception as exc:
            status = f"error: {type(exc).__name__}"
            raise
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                self._total_calls += 1
                self._audit_log.append(
                    ModelCallRecord(
                        timestamp_ist=time.strftime("%Y-%m-%d %H:%M:%S"),
                        endpoint=self.api_url,
                        model=self.model,
                        role=role,
                        instruction=instruction,
                        batch_size=len(texts),
                        dimensions=dimensions,
                        latency_ms=latency_ms,
                        status=status,
                        cached=False,
                    )
                )

        data = sorted(body["data"], key=lambda item: item["index"])
        arr = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        normed = l2_normalize(arr)
        if role == "query":
            with self._lock:
                self._query_cache[cache_key] = normed.copy()
                self._query_cache.move_to_end(cache_key)
                while len(self._query_cache) > self._cache_maxsize:
                    self._query_cache.popitem(last=False)
        return normed
