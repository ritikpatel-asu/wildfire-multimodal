"""spaCy-based place-name extraction from free-text social-media posts.

Extracts GPE/LOC/FAC entities and applies lightweight heuristics to classify the entity's
place-type (city / county / state / park_or_forest / landmark), since the downstream spatial
compatibility scoring (src/geospatial/distance.py) needs a place-type, not just a string.
"""

from __future__ import annotations

import re
from functools import lru_cache

import spacy

from src.config import load_config

_STATE_NAMES = {
    "california",
    "oregon",
    "washington",
    "nevada",
    "arizona",
    "colorado",
    "idaho",
    "montana",
    "utah",
    "new mexico",
    "wyoming",
    "texas",
    "alaska",
}
_FOREST_PARK_KEYWORDS = (
    "national forest",
    "state forest",
    "national park",
    "state park",
    "wilderness",
    "reservation",
)
_COUNTY_PATTERN = re.compile(r"\bcounty\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _nlp():
    cfg = load_config("geospatial")["ner"]
    return spacy.load(cfg["spacy_model"])


def classify_place_type(entity_text: str) -> str:
    text_lower = entity_text.lower().strip()
    if text_lower in _STATE_NAMES:
        return "state"
    if any(kw in text_lower for kw in _FOREST_PARK_KEYWORDS):
        return "park_or_forest"
    if _COUNTY_PATTERN.search(text_lower):
        return "county"
    # heuristic: multi-word capitalized phrases that aren't states/counties/parks and contain a
    # recognizable landmark-ish suffix are treated as landmarks; everything else defaults to city,
    # which is the most common and most spatially precise category for short place mentions.
    if any(w in text_lower for w in ("ridge", "canyon", "peak", "lake", "creek", "trail")):
        return "landmark"
    return "city"


def extract_locations(text: str, gazetteer: list[tuple[str, str]] | None = None) -> list[dict]:
    """Return a list of {raw_text, place_type} dicts for candidate place mentions in `text`.

    `gazetteer`, if given, is a list of (name, place_type) pairs checked via case-insensitive
    whole-word substring matching for any name not already found by spaCy NER. This is a
    deliberate, documented mitigation for a real limitation: en_core_web_sm frequently misses or
    mislabels short/context-free place names as ORG or PERSON (see tests/test_ner.py's
    test_known_limitation_bare_placename_without_context_may_be_missed, and the ~47% miss rate
    measured on the demo-event corroboration posts in docs/error_analysis.md). Combining a
    statistical NER model with a maintained gazetteer of monitored place names is standard
    practice for production location-monitoring systems that track a known coverage area, so this
    is applied specifically where such a gazetteer is available (src/fusion/features.py), not as
    a blanket replacement for NER in the general-purpose path.
    """
    cfg = load_config("geospatial")["ner"]
    doc = _nlp()(text)
    results = []
    seen = set()
    for ent in doc.ents:
        if ent.label_ not in cfg["entity_labels"]:
            continue
        raw = ent.text.strip()
        if len(raw) < cfg["min_entity_length"]:
            continue
        key = raw.lower()
        if key in seen:
            continue
        seen.add(key)
        results.append({"raw_text": raw, "place_type": classify_place_type(raw)})

    if gazetteer:
        text_lower = text.lower()
        for name, place_type in gazetteer:
            key = name.lower()
            if key in seen:
                continue
            if re.search(rf"\b{re.escape(key)}\b", text_lower):
                seen.add(key)
                results.append({"raw_text": name, "place_type": place_type})

    return results
