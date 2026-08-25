"""Generate the synthetic Reddit-style training set and produce leakage-safe splits.

IMPORTANT FINDING (see docs/experiments.md "text leakage ablation"): a naive random post-level
split (`split_random` below, by post_id hash) lets the same template sentence -- with only the
place name and cosmetic noise changed -- appear in both train and test. Because this generator
draws from a small closed set of templates per label, a DistilBERT model trained on that split
reaches ~100% test accuracy almost immediately, including on the deliberately "hard" subtypes
(sarcasm, hypothetical, stale news, etc.) -- a clear sign of template memorization, not semantic
generalization, exactly analogous to the vision near-duplicate leakage found in
scripts/check_vision_leakage.py.

`split_template` fixes this the same way build_vision_splits.py fixes the image leakage: assign
whole TEMPLATES (never individual posts) to a split, so no sentence pattern seen at test time was
ever seen, in any place-filled form, during training. This is the split actually used for model
training/evaluation (src/nlp/train.py); `split_random` is kept in the manifest only to reproduce
the leakage-ablation comparison.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config
from src.nlp.synthetic_generator import generate_posts

SPLIT_RATIOS = {"train": 0.7, "valid": 0.15, "test": 0.15}


def assign_split_by_id(post_id: str, ratios: dict[str, float] = SPLIT_RATIOS, seed: int = 42) -> str:
    h = hashlib.sha256(f"{seed}:{post_id}".encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    cumulative = 0.0
    for split, ratio in ratios.items():
        cumulative += ratio
        if frac < cumulative:
            return split
    return list(ratios.keys())[-1]


def stratified_template_split(
    df: pd.DataFrame, ratios: dict[str, float] = SPLIT_RATIOS, seed: int = 42
) -> dict[str, str]:
    """Assign each distinct template to a split, independently per label.

    A single global hash-based split over all ~80 templates pooled together starves small
    classes: with only 10-14 templates per label, plain proportional hashing can (and did, see
    docs/experiments.md) assign a label's ENTIRE template pool to train+valid, leaving zero test
    examples for that class. Splitting per label instead guarantees every label is represented in
    every split, while still keeping every split template-disjoint (a template's place-filled
    variants only ever appear in the one split its template was assigned to).
    """
    template_to_split: dict[str, str] = {}
    for label, group in df.groupby("label"):
        templates = sorted(group["template"].unique())
        rng_local = hashlib.sha256(f"{seed}:{label}".encode()).digest()
        # deterministic shuffle, seeded per-label so different labels don't share an ordering
        order_rng = random.Random(int.from_bytes(rng_local[:8], "big"))
        order_rng.shuffle(templates)

        n = len(templates)
        n_test = max(1, round(n * ratios["test"])) if n >= 3 else (1 if n >= 2 else 0)
        n_valid = max(1, round(n * ratios["valid"])) if n - n_test >= 2 else max(0, n - n_test - 1)
        n_train = n - n_test - n_valid

        for t in templates[:n_train]:
            template_to_split[t] = "train"
        for t in templates[n_train : n_train + n_valid]:
            template_to_split[t] = "valid"
        for t in templates[n_train + n_valid :]:
            template_to_split[t] = "test"

    return template_to_split


def main() -> None:
    cfg = load_config("data")["text_synthetic"]
    posts = generate_posts(n_posts=cfg["n_posts"], seed=cfg["seed"])

    df = pd.DataFrame(
        [
            {
                "post_id": p.post_id,
                "text": p.text,
                "label": p.label,
                "subtype": p.subtype,
                "place_mentioned": p.place_mentioned,
                "place_type": p.place_type,
                "created_at": p.created_at,
                "template": p.template,
                "provenance": p.provenance,
            }
            for p in posts
        ]
    )

    n_exact_dup_texts = int(df["text"].duplicated().sum())
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    df["split_random"] = df["post_id"].apply(lambda pid: assign_split_by_id(pid, seed=cfg["seed"]))
    template_split_map = stratified_template_split(df, seed=cfg["seed"])
    df["split_template"] = df["template"].map(template_split_map)
    df["split"] = df["split_template"]  # default split used by src/nlp/dataset.py

    out_dir = PROJECT_ROOT / cfg["raw_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synthetic_reddit_posts.parquet"
    df.to_parquet(out_path, index=False)

    n_templates = df["template"].nunique()
    print(f"generated {len(posts)} posts, {n_exact_dup_texts} exact-duplicate texts dropped")
    print(f"final dataset size: {len(df)}, from {n_templates} distinct templates")
    print("label distribution:\n", df["label"].value_counts())
    print("\ntemplate-disjoint split sizes (used for training):\n", df["split_template"].value_counts())
    print("\nsubtype distribution:\n", df["subtype"].value_counts())
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
