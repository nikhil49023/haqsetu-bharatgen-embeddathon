"""Deterministic slot extractor & rule-based eligibility checker (Zero AI).

Extracts numeric constraints (age, annual income in INR, land area in acres,
and Indian state mentions) using pure regex/keyword rules across English and
transliterated/Hinglish text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INDIAN_STATES = {
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "delhi": "Delhi",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "महाराष्ट्र": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "west bengal": "West Bengal",
}

OCCUPATION_KEYWORDS = {
    "farmer": ["farmer", "kisan", "किसान", "शेतकरी", "விவசாயி", "రైతు", "কৃষক", "krishi", "kheti", "land", "crop", "fasal", "zameen"],
    "student": ["student", "scholarship", "college", "school", "छात्र", "विद्यार्थी", "மாணவர்", "విద్యార్థి", "শিক্ষার্থী", "padhai"],
    "worker": ["worker", "labour", "labor", "mazdoor", "मजदूर", "कामगार", "தொழிலாளர்", "కార్మికుడు", "श्रमिक", "unorganized", "construction"],
    "entrepreneur": ["business", "loan", "shop", "mudra", "msme", "startup", "vyapar", "व्यापार", "दुकान", "कंपनी"],
    "woman": ["woman", "women", "female", "girl", "widow", "mahila", "महिला", "बेटी", "பெண்", "మహిళ", "মহিলা", "stree"],
    "senior": ["senior", "elderly", "old age", "pension", "बुजुर्ग", "पेंशन", "वृद्ध"],
}


@dataclass
class ExtractedSlots:
    """Structured citizen attributes extracted deterministically from query."""

    age: int | None = None
    annual_income_inr: int | None = None
    land_acres: float | None = None
    state: str | None = None
    occupations: list[str] = field(default_factory=list)


def extract_slots(query: str) -> ExtractedSlots:
    """Extract numeric and categorical citizen slots without any AI model."""
    q_lower = query.lower()
    slots = ExtractedSlots()

    # Age: e.g. "age 62", "62 years old", "62 saal", "उम्र 62", "5 साल की"
    # Exclude payout/duration phrases like "after 60 years" / "६० वर्षांनंतर" / "60 saal baad"
    age_match = re.search(
        r"(?:age\s*[:=]?\s*(\d{1,3})|(\d{1,3})\s*(?:years?\s*old|yrs?|saal|साल|वर्ष)(?![\w\u0900-\u097F]*(?:नंतर|बाद|baad|after))(?:\s|$|[,.]))",
        q_lower,
    )
    if age_match:
        val = int(age_match.group(1) or age_match.group(2))
        if 1 <= val <= 115:
            slots.age = val

    # Annual income: e.g. "2 lakh", "2.5L", "income 150000", "₹80,000"
    lakh_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lac|lakhs|लाख)\b", q_lower)
    if lakh_match:
        slots.annual_income_inr = int(float(lakh_match.group(1)) * 100_000)
    else:
        inc_match = re.search(
            r"(?:income|kamai|salary|aay|आय|कमाई)\s*(?:is|of|:|=|rs\.?|₹)?\s*(\d[\d,]{3,8})",
            q_lower,
        )
        if inc_match:
            slots.annual_income_inr = int(inc_match.group(1).replace(",", ""))

    # Land area: e.g. "1.5 acre", "2 hectare", "2 एकड़"
    land_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:acres?|acre|एकड़)", q_lower)
    if land_match:
        slots.land_acres = float(land_match.group(1))
    else:
        hect_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:hectares?|hectare|हेक्टेयर)", q_lower)
        if hect_match:
            slots.land_acres = round(float(hect_match.group(1)) * 2.47105, 2)

    # State mention (supports ASCII word boundary and non-ASCII Devanagari/Indic prefixes)
    for key, canonical in INDIAN_STATES.items():
        if key.isascii():
            if re.search(rf"\b{re.escape(key)}\b", q_lower):
                slots.state = canonical
                break
        elif key in query:
            slots.state = canonical
            break

    # Occupation / demographic tags
    for tag, words in OCCUPATION_KEYWORDS.items():
        if any(w in q_lower or w in query for w in words):
            slots.occupations.append(tag)

    return slots


def evaluate_eligibility(slots: ExtractedSlots, rules: dict) -> list[dict[str, str]]:
    """Compare extracted slots against structured scheme eligibility rules."""
    checks: list[dict[str, str]] = []

    min_age = rules.get("min_age")
    max_age = rules.get("max_age")
    if min_age is not None or max_age is not None:
        if slots.age is None:
            age_desc = f"Age {min_age or 0}–{max_age or 'any'} yrs"
            checks.append({"criterion": age_desc, "status": "check_needed", "detail": "Age not specified in query"})
        else:
            ok = (min_age is None or slots.age >= min_age) and (max_age is None or slots.age <= max_age)
            checks.append({
                "criterion": f"Age {min_age or 0}–{max_age or 'any'} yrs",
                "status": "matched" if ok else "ineligible",
                "detail": f"Detected age: {slots.age} yrs",
            })

    max_income = rules.get("max_income_inr")
    if max_income is not None:
        if slots.annual_income_inr is None:
            checks.append({
                "criterion": f"Annual income ≤ ₹{max_income:,}",
                "status": "check_needed",
                "detail": "Income not specified in query",
            })
        else:
            ok = slots.annual_income_inr <= max_income
            checks.append({
                "criterion": f"Annual income ≤ ₹{max_income:,}",
                "status": "matched" if ok else "ineligible",
                "detail": f"Detected income: ₹{slots.annual_income_inr:,}/yr",
            })

    max_acres = rules.get("max_land_acres")
    if max_acres is not None:
        if slots.land_acres is None:
            checks.append({
                "criterion": f"Landholding ≤ {max_acres} acres",
                "status": "check_needed",
                "detail": "Land area not specified in query",
            })
        else:
            ok = slots.land_acres <= max_acres
            checks.append({
                "criterion": f"Landholding ≤ {max_acres} acres",
                "status": "matched" if ok else "ineligible",
                "detail": f"Detected land: {slots.land_acres} acres",
            })

    raw_state = str(rules.get("state", "All India")).strip()
    if raw_state.startswith("[") and raw_state.endswith("]"):
        raw_state = ", ".join(s.strip(" '\"") for s in raw_state[1:-1].split(",") if s.strip(" '\""))
    scheme_state = raw_state or "All India"
    if scheme_state != "All India":
        if slots.state is None:
            checks.append({
                "criterion": f"Resident of {scheme_state}",
                "status": "check_needed",
                "detail": f"Scheme specific to {scheme_state}",
            })
        else:
            ok = slots.state.lower() in scheme_state.lower()
            checks.append({
                "criterion": f"Resident of {scheme_state}",
                "status": "matched" if ok else "ineligible",
                "detail": f"Detected state: {slots.state}",
            })

    if not checks:
        checks.append({
            "criterion": "Open to eligible Indian citizens",
            "status": "matched",
            "detail": "No restrictive numeric thresholds",
        })

    return checks
