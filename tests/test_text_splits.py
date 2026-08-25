import pandas as pd

from src.etl.build_text_datasets import assign_split_by_id, stratified_template_split


def _make_df(label_template_counts: dict[str, int]) -> pd.DataFrame:
    rows = []
    for label, n in label_template_counts.items():
        for i in range(n):
            rows.append({"label": label, "template": f"{label}_template_{i}"})
    return pd.DataFrame(rows)


def test_every_label_has_every_split_present_when_enough_templates():
    df = _make_df({"a": 12, "b": 10, "c": 14})
    mapping = stratified_template_split(df, seed=1)
    df["split"] = df["template"].map(mapping)
    counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)
    assert (counts > 0).all().all()


def test_small_label_still_gets_at_least_one_test_template():
    # only 3 templates for a label -- must not silently drop test/valid coverage to zero
    df = _make_df({"rare": 3})
    mapping = stratified_template_split(df, seed=1)
    splits = set(mapping.values())
    assert "test" in splits


def test_template_split_is_disjoint_per_template():
    df = _make_df({"a": 20})
    mapping = stratified_template_split(df, seed=1)
    # every template maps to exactly one split (guaranteed by dict, but assert no None)
    assert all(v in ("train", "valid", "test") for v in mapping.values())


def test_template_split_deterministic():
    df = _make_df({"a": 10, "b": 10})
    m1 = stratified_template_split(df, seed=7)
    m2 = stratified_template_split(df, seed=7)
    assert m1 == m2


def test_assign_split_by_id_deterministic_and_valid():
    s1 = assign_split_by_id("some_id", seed=42)
    s2 = assign_split_by_id("some_id", seed=42)
    assert s1 == s2
    assert s1 in ("train", "valid", "test")
