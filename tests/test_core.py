"""Unit tests for deterministic HaqSetu components (no live API needed)."""

from __future__ import annotations

import numpy as np

from src.backend.param2_client import l2_normalize, slice_matryoshka
from src.backend.retriever import reciprocal_rank_fusion
from src.backend.slot_extractor import evaluate_eligibility, extract_slots


def test_l2_normalize_and_matryoshka_slice() -> None:
    vec = np.arange(1, 2049, dtype=np.float32).reshape(1, 2048)
    normed = l2_normalize(vec)
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-5)

    sliced = slice_matryoshka(normed, 256)
    assert sliced.shape == (1, 256)
    assert np.isclose(np.linalg.norm(sliced), 1.0, atol=1e-5)


def test_slot_extraction_hinglish() -> None:
    slots = extract_slots("Maharashtra mein 28 saal ki mahila, family income 1.5 lakh aur 1.5 acre zameen")
    assert slots.state == "Maharashtra"
    assert slots.age == 28
    assert slots.annual_income_inr == 150000
    assert slots.land_acres == 1.5
    assert "woman" in slots.occupations


def test_eligibility_evaluation() -> None:
    slots = extract_slots("Maharashtra age 25 income 1.5 lakh")
    checks = evaluate_eligibility(
        slots,
        {"min_age": 21, "max_age": 65, "max_income_inr": 250000, "state": "Maharashtra"},
    )
    assert all(c["status"] == "matched" for c in checks)


def test_rrf_fusion_ranking() -> None:
    scores = reciprocal_rank_fusion([([2, 0, 1], 1.0), ([0, 2, 3], 0.5)], k=60)
    assert scores[2] > scores[1]
    assert scores[0] > scores[3]
