"""Prepare the CrisisLexT26 2012 Colorado wildfires labeled tweets as a REAL held-out eval set.

*** REAL DATA *** -- actual tweets posted during a real wildfire, human-labeled by crowdworkers.
Source: Olteanu, Vieweg, Castillo (2015), CSCW '15. https://github.com/sajao/CrisisLex
Used ONLY for cross-domain evaluation (docs/experiments.md), never for training -- this is the
sanity check for whether a model trained on SYNTHETIC Reddit-style posts generalizes to genuine
social-media text, not just to the synthetic generator's own template distribution.

The CrisisLexT26 3-level "Informativeness" label doesn't map cleanly onto this project's 6-class
wildfire-relevance/context taxonomy (that taxonomy doesn't exist in the source data, and inventing
a forced mapping would be exactly the kind of unsupported real-world label section 8 warns
against). Instead we collapse both sides to a binary "is this post wildfire-relevant" task for
the cross-domain comparison -- a coarser but honest evaluation.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config

RELEVANT_LABELS = {"Related and informative", "Related - but not informative"}
NOT_RELEVANT_LABELS = {"Not related"}
# "Not applicable" (9 rows) is dropped -- crowdworkers could not agree/apply a label at all.


def main() -> None:
    cfg = load_config("data")["text_real_eval"]
    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    zip_path = raw_dir / "CrisisLexT26-v1.0.zip"
    extracted_dir = raw_dir / "CrisisLexT26"

    if not extracted_dir.exists() and zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(raw_dir)

    csv_path = extracted_dir / "2012_Colorado_wildfires" / "2012_Colorado_wildfires-tweets_labeled.csv"
    df = pd.read_csv(csv_path, quotechar='"')
    df.columns = [c.strip() for c in df.columns]

    df = df[df["Informativeness"].isin(RELEVANT_LABELS | NOT_RELEVANT_LABELS)].copy()
    df["is_wildfire_relevant"] = df["Informativeness"].isin(RELEVANT_LABELS)
    df["text"] = df["Tweet Text"].astype(str)
    df["tweet_id"] = df["Tweet ID"].astype(str)
    df["provenance"] = "REAL"
    df["source"] = "CrisisLexT26_2012_Colorado_wildfires"

    out_df = df[["tweet_id", "text", "Informativeness", "is_wildfire_relevant", "provenance", "source"]]
    out_path = raw_dir / "crisislex_wildfire_eval.parquet"
    out_df.to_parquet(out_path, index=False)

    print(f"kept {len(out_df)} / {len(df)} rows (dropped 'Not applicable')")
    print(out_df["is_wildfire_relevant"].value_counts())
    print(f"wrote {out_path}")

    if zip_path.exists():
        zip_path.unlink()
        print(f"removed {zip_path} (extracted contents kept)")


if __name__ == "__main__":
    main()
