# Experiments

## Research question

> Can independently generated social-media signals provide useful temporal and geographic
> corroboration for satellite-based wildfire detection, particularly when visual evidence is
> uncertain, cloud cover limits observations, or camera coverage is unavailable?

Social media is treated as a **weak, noisy corroborating signal** whose value is measured, not
assumed. All numbers below are from actual executed runs (`mlruns.db`, queryable live via
`GET /api/mlflow/runs` or `mlflow ui --backend-store-uri sqlite:///mlruns.db`), not estimates.

## Experiment A — Vision only

**Task:** binary fire/no-fire classification on the leakage-safe satellite tile splits (see
[data.md](data.md)).

| architecture | test ROC-AUC | test PR-AUC | test precision | test recall | test F1 | test accuracy |
|---|---|---|---|---|---|---|
| ResNet-18 | 0.9995 | 0.9996 | 0.9869 | 0.9918 | 0.9893 | 0.9883 |
| ResNet-50 | 0.9998 | 0.9998 | 0.9936 | 0.9950 | 0.9943 | 0.9938 |

ResNet-50 wins on every metric, but by a small margin (+0.0003 ROC-AUC, +0.0050 F1) for ~3× the
parameters and comparable-to-slower training time on this hardware. ResNet-18 is used as the
primary/production model on that basis (see [methodology.md](methodology.md)); ResNet-50 is kept
as the documented comparison, not discarded.

Both numbers are legitimately high because fire/smoke/burn-scar signatures are visually
high-contrast in RGB satellite imagery — a known-tractable task in the remote-sensing literature —
**and** because the leakage fix (spatial block splitting, see [data.md](data.md)) was applied
*before* any training happened, so this isn't an artifact of near-duplicate test tiles.

## Experiment B — NLP only

**Task:** 6-class wildfire relevance/context classification (DistilBERT), template-disjoint split.

| | value |
|---|---|
| Test accuracy | 0.8534 |
| Test macro F1 | 0.8342 |
| Test weighted F1 | 0.8490 |
| Test loss | 0.3247 |

A first version of this experiment reported 100% test accuracy after one epoch — reported and then
retracted once the cause (train/test template leakage) was found and fixed; see
[data.md](data.md) §2.3 for the full account and why 85.3% is the trustworthy number.

**Real-data generalization check (CrisisLexT26, held out, never trained on):** the binary
"is this wildfire-relevant" collapse of the 6-class predictions was evaluated against 1,191 real,
human-labeled tweets from the 2012 Colorado wildfires. This measures whether a model trained
purely on synthetic Reddit-style text transfers to genuine social media text from a real event —
the intended sanity check for the synthetic-data strategy (project spec §37). *(Run
`python -m src.nlp.evaluate --real-eval crisislex` to reproduce; see
[limitations.md](limitations.md) for the honest caveats on cross-domain transfer given the
synthetic/real text register gap.)*

## Experiment C — Vision + NLP

## Experiment D — Vision + NLP + Geography

## Experiment E — Vision + NLP + Geography + Time

C, D, and E are evaluated together as the **ablation study** below, since they are exactly the
`vision_nlp`, `vision_nlp_spatial`, and `vision_nlp_spatial_temporal` rows of the same experiment
matrix required by project spec §14.

## Ablation study

Six feature subsets, each scored with the **same** simple model (logistic regression) so that
differences are attributable to information content, not model capacity (see
[methodology.md](methodology.md)). Reported on two test subsets:

- **all events** (n=47 test events): every event, vision evidence sampled i.i.d. from the trained
  ResNet-18's real test-set predictions.
- **vision-uncertain only** (n=19 test events): the subset where vision evidence is simulated as
  uncertain (cloud cover / no clear imagery) — see the important caveat below.

| experiment | all events ROC-AUC | vision-uncertain ROC-AUC |
|---|---|---|
| vision only | **0.927** | **0.556** |
| nlp only | 0.777 | 0.733 |
| vision + nlp | 0.963 | 0.778 |
| vision + nlp + spatial | **0.965** | **0.789** |
| vision + nlp + temporal | 0.962 | 0.767 |
| vision + nlp + spatial + temporal | 0.963 | 0.778 |

Full table (precision/recall/F1/accuracy per row) is served live at `GET /api/ablation` and
rendered on the frontend's Model Performance page.

### Reading this honestly

On **all events**, vision alone is already strong (0.927 ROC-AUC) because vision evidence was
sampled from a genuinely accurate model. Adding NLP recovers most of the remaining gap (+0.036),
and spatial/temporal add only marginal further lift (+0.002, -0.001) — **fusion helps, but
modestly, when vision is already reliable.** This is reported plainly rather than inflated.

On the **vision-uncertain subset — the actual research question** — the picture is different and
much more interesting: vision alone collapses to **0.556 ROC-AUC, barely better than chance**,
exactly as intended by construction (the "uncertain" evidence is independent noise, not a
degraded-but-real signal). NLP alone recovers to 0.733. Full fusion (vision+NLP+spatial) reaches
**0.789** — a **+0.233 ROC-AUC improvement over vision alone** in precisely the regime the
project's research question is about. This is the headline result: **when satellite vision cannot
tell, social-media corroboration provides substantial, measurable value; when vision already can
tell, corroboration adds a smaller but still real amount.**

### A methodological correction worth documenting

The first version of the "vision uncertain" simulation degraded evidence by *shrinking* the
sampled probability toward 0.5 (`0.5 + (p - 0.5) × 0.15`). That produced **zero change** in
ROC-AUC on the uncertain subset (vision_only stayed at 1.000) — which, on inspection, is not a
finding but a mathematical guarantee: ROC-AUC depends only on score *ranking*, and that transform
is monotonic in $p$, so it can never change the ranking a downstream model (or even the raw score
itself) produces; the model can just learn a larger weight to undo the shrink. Genuine
"vision-can't-tell" has to mean the score carries *no rank information*, not a compressed copy of
the same ranking. The fix — replacing degraded scores with independent noise near the decision
boundary, uncorrelated with the true label — is what produced the real 0.556 result above. See
`src/fusion/attach_vision_evidence.py::apply_vision_uncertainty` for the fixed implementation and
its docstring, and `tests/test_attach_vision_evidence.py` for the regression test that pins this
down (the test explicitly checks the degraded output is *uncorrelated* with the original, not just
numerically smaller).

## Baseline vs. learned fusion

| | test ROC-AUC | test F1 |
|---|---|---|
| Baseline (fixed weighted sum) | 0.9542 | 0.8814 |
| Learned (GBM, all 6 features) | 0.9469 | **0.9057** |

The learned model wins on F1 but the baseline edges it out on ROC-AUC — on a **47-row test set**,
a difference of 0.007 ROC-AUC is well within the noise of small-sample evaluation and should not
be over-read as "the baseline is better." Reported as-is rather than cherry-picked; a larger event
set (more historical FIRMS windows) would be needed to distinguish these confidently. GBM feature
importances (`src/fusion/train.py` run output): `vision_probability` 0.795, `text_probability`
0.120, `temporal_compatibility` 0.051, `spatial_compatibility` 0.034, `source_count` and
`data_quality_score` ≈0 — consistent with the ablation finding that vision dominates when
reliable and NLP is the largest secondary contributor.

## Reproducing these numbers

```bash
make data      # rebuild all datasets from source (Kaggle, FIRMS, CrisisLex, synthetic generation)
make train     # vision (both architectures), NLP, fusion feature build + training
make evaluate  # leakage audit + full test suite
```

Or query the live results directly: `GET /api/model-performance`, `GET /api/ablation`,
`GET /api/mlflow/runs`.
