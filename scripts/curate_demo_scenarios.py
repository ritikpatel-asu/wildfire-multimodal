"""Select 10 representative event scenarios from the real fusion_events dataset for
documentation/demo purposes (project spec section 39). Every scenario is picked by a concrete,
reproducible filter on real computed fields, not hand-picked by eyeballing -- see the SELECTORS
dict below.

Run: .venv/Scripts/python.exe scripts/curate_demo_scenarios.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT

EVENTS_PATH = PROJECT_ROOT / "data" / "processed" / "fusion_events.parquet"
OUT_PATH = PROJECT_ROOT / "docs" / "demo_scenarios.md"


def select_scenarios(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    """Every selector sorts by a real computed field and takes an extreme, rather than filtering
    on a fixed threshold -- fixed thresholds picked before looking at the actual distribution
    turned out to be empty for more than one of these (e.g. text_probability for positive events
    is almost always >0.9 by construction, since it's a max over 3 posts including intentionally
    fire-like decoys), which is itself a real, honestly-reported property of this demo dataset:
    see the note on scenarios 7/8 below.
    """
    pos = df[df["label_is_wildfire"]]
    neg = df[~df["label_is_wildfire"]]

    used_ids: set[str] = set()

    def pick(sorted_df: pd.DataFrame) -> pd.Series:
        """First row not already used by an earlier scenario -- keeps the 10 curated examples
        distinct even when two selection criteria happen to rank the same event first."""
        for _, candidate in sorted_df.iterrows():
            if candidate["event_id"] not in used_ids:
                used_ids.add(candidate["event_id"])
                return candidate
        return sorted_df.iloc[0]

    scenarios = []

    row = pick(pos.sort_values(["vision_probability", "text_probability"], ascending=False))
    scenarios.append(("1. Strong satellite + strong Reddit evidence", "Both modalities agree confidently.", row))

    row = pick(pos.sort_values("text_probability"))
    scenarios.append((
        "2. Strong satellite + relatively weaker Reddit evidence",
        "Text probability is the lowest among real events -- still fire-related content (this "
        "demo's synthetic decoys always retain some fire vocabulary), but the weakest signal available.",
        row,
    ))

    uncertain_pos = pos[pos["vision_uncertain"]]
    row = pick((uncertain_pos if len(uncertain_pos) else pos).sort_values("text_probability", ascending=False))
    scenarios.append((
        "3. Weak/uncertain satellite + strong Reddit evidence",
        "Simulated cloud cover; text corroborates.",
        row,
    ))

    row = pick(pos.sort_values(["vision_probability", "spatial_compatibility"], ascending=[False, True]))
    scenarios.append((
        "4. Strong visual evidence + geographically unrelated posts",
        "Vision confident, but attached posts don't corroborate location well.",
        row,
    ))

    row = pick(pos.sort_values("temporal_compatibility"))
    scenarios.append((
        "5. Temporally stale social signal",
        "Attached posts are old relative to the real detection.",
        row,
    ))

    neg_evidenced = neg.copy()
    neg_evidenced["text_minus_vision"] = neg_evidenced["text_probability"] - neg_evidenced["vision_probability"]
    row = pick(neg_evidenced.sort_values("text_minus_vision", ascending=False))
    scenarios.append((
        "6. Contradictory evidence",
        "Text sounds like an active fire report; vision + FIRMS disagree (real negative event).",
        row,
    ))

    pos_evidenced = pos.copy()
    text_p = pos_evidenced["text_probability"]
    spatial_p = pos_evidenced["spatial_compatibility"]
    temporal_p = pos_evidenced["temporal_compatibility"]
    pos_evidenced["non_vision_evidence"] = text_p * spatial_p * temporal_p
    row = pick(pos_evidenced.sort_values("non_vision_evidence"))
    scenarios.append((
        "7. Weakest non-visual corroboration",
        "Lowest combined text/spatial/temporal evidence among real events -- this event relies "
        "almost entirely on the satellite signal. (Every demo event has exactly 3 attached posts "
        "by construction -- see docs/data.md -- so a true 'zero posts' scenario isn't represented "
        "here; this is the closest real analogue.)",
        row,
    ))

    row = pick(pos.sort_values("event_id"))
    scenarios.append((
        "8. Data-quality note",
        "Every synthetic post in this demo passes basic validity checks by construction "
        "(data_quality_score = 1.0 uniformly), so no real event here demonstrates a quality "
        "penalty -- see docs/data.md's vision-track data-quality section for a genuine example "
        "(2 corrupted source images, detected and auto-excluded before training).",
        row,
    ))

    mid_spatial = pos[pos["spatial_compatibility"].between(0.001, 0.05)]
    row = pick(mid_spatial if len(mid_spatial) else pos.sort_values("spatial_compatibility"))
    scenarios.append((
        "9. Ambiguous location",
        "Extracted location resolves far from the true event coordinates.",
        row,
    ))

    row = pick(neg.sort_values(["vision_probability", "text_probability"], ascending=False))
    scenarios.append((
        "10. False-positive example",
        "Both vision and text look convincing, but this is a constructed negative event.",
        row,
    ))

    return scenarios


def main() -> None:
    df = pd.read_parquet(EVENTS_PATH)
    scenarios = select_scenarios(df)

    lines = [
        "# Demo Scenarios",
        "",
        "10 representative event scenarios selected by concrete, reproducible filters",
        "(`scripts/curate_demo_scenarios.py`) on the real fusion_events dataset -- not",
        "hand-picked by eyeballing. Each demonstrates a specific reason event-level fusion,",
        "rather than any single modality, is needed. Explore any of these live via",
        "`GET /api/events/{event_id}` or the frontend's Event Intelligence page.",
        "",
    ]
    for title, desc, row in scenarios:
        lines += [
            f"## {title}",
            "",
            desc,
            "",
            f"- **Event ID:** `{row['event_id']}`",
            f"- **Region:** {row['region']}",
            f"- **True label:** {'real wildfire' if row['label_is_wildfire'] else 'negative (no real fire)'}",
            f"- **Vision probability:** {row['vision_probability']:.3f}"
            + (" (simulated uncertain)" if row.get("vision_uncertain") else ""),
            f"- **Text probability:** {row['text_probability']:.3f}",
            f"- **Spatial compatibility:** {row['spatial_compatibility']:.3f}",
            f"- **Temporal compatibility:** {row['temporal_compatibility']:.3f}",
            f"- **Source count:** {int(row['source_count'])}",
            f"- **Data quality score:** {row['data_quality_score']:.3f}",
            "",
        ]

    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
