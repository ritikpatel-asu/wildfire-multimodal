"""Geocode the curated PLACES list (src/nlp/synthetic_generator.py) to real lat/lon once, cached.

Needed to link real FIRMS wildfire events to a plausible nearby named place for synthetic
corroborating posts (src/etl/build_demo_events.py) -- "nearest curated place to this real fire's
centroid" only works if the curated places have real coordinates.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT
from src.geospatial.geocode import geocode_location
from src.nlp.synthetic_generator import PLACES


def main() -> None:
    rows = []
    for name, place_type, state in PLACES:
        query = f"{name}, {state}" if name != state else name
        result = geocode_location(query, place_type=place_type)
        rows.append(
            {
                "name": name,
                "place_type": place_type,
                "state": state,
                "latitude": result["latitude"] if result else None,
                "longitude": result["longitude"] if result else None,
                "geocode_confidence": result["confidence"] if result else 0.0,
            }
        )
        status = "ok" if result else "FAILED"
        print(f"  [{status}] {query}")

    df = pd.DataFrame(rows)
    n_failed = df["latitude"].isna().sum()
    out_path = PROJECT_ROOT / "data" / "interim" / "geocoded_places.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\n{len(df) - n_failed}/{len(df)} geocoded successfully")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
