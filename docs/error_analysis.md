# Error Analysis

Every example on this page is a real, reproducible output from this project's actual trained
models and pipeline runs — not constructed to illustrate a point. Reproduction commands are given
where practical.

## Vision errors

### False negative: a "wildfire"-labeled tile with no visible fire signature

Test-set example (path `train/wildfire/-65.2525,48.0594.jpg`, true label = wildfire, ResNet-18
predicted probability = **0.246**, a false negative):

| Original tile | Grad-CAM overlay |
|---|---|
| ![original](assets/gradcam_error_case_original.png) | ![gradcam](assets/gradcam_error_case.png) |

The tile shows ordinary farmland, a lake, and forest — no visible fire, smoke, or burn scar to the
naked eye. Two explanations are plausible and not mutually exclusive: (1) the dataset's
`wildfire` label may reflect a wider fire-event bounding region rather than this specific crop
containing visible fire evidence (a known issue with satellite datasets built from event-level
polygons rather than pixel-level annotation), or (2) genuine label noise. **The model's
disagreement here is arguably justified by the visual evidence actually present in the tile** —
this is reported as a probable dataset-quality issue, not purely a model failure.

The Grad-CAM heatmap shows the model's (correctly weak, ~0.25) activation concentrated on the
lake's high-contrast edge against surrounding vegetation — a plausible explanation for *why* this
particular tile pulled the prediction up from near-zero at all: dark, high-contrast regions
against green vegetation are a feature the model has learned to associate (correctly, on true
positives) with burn scars, and a lake edge superficially shares that low-level statistic.

### True positive, for comparison

`train/wildfire/-60.9444,50.3885.jpg`, predicted probability 1.000:

| Original tile | Grad-CAM overlay |
|---|---|
| ![original](assets/gradcam_true_positive_original.png) | ![gradcam](assets/gradcam_true_positive.png) |

Attention concentrates tightly on the pale/tan burn-scar patches visible in the lower portion of
the tile — a genuine, visually-grounded activation, not a spurious correlate.

### Aggregate failure count

47 misclassifications out of 4,025 test tiles (ResNet-18, threshold 0.5) — see
`models/vision/resnet18_test_predictions.npz` for the full list, reproducible via:
```bash
.venv/Scripts/python.exe -c "
import numpy as np
d = np.load('models/vision/resnet18_test_predictions.npz', allow_pickle=True)
probs, labels, paths = d['probs'], d['labels'], d['paths']
errors = np.where((probs>=0.5).astype(int) != labels)[0]
print(len(errors), 'errors out of', len(labels))
"
```

## NLP errors

### Real confusion pattern (test set, template-disjoint split)

|  | precision | recall | f1 |
|---|---|---|---|
| not_wildfire | 0.98 | 1.00 | 0.99 |
| active_report | 0.54 | 0.45 | 0.49 |
| smoke_observation | 0.64 | 1.00 | 0.78 |
| evacuation_impact | 1.00 | 0.98 | 0.99 |
| general_discussion | 1.00 | 1.00 | 1.00 |
| false_alarm_noise | 1.00 | 0.61 | 0.76 |

`active_report`, `smoke_observation`, and `false_alarm_noise` share heavy vocabulary overlap
(fire, smoke, flames) and differ mainly in narrative framing rather than topic keywords — exactly
the harder distinction a template-disjoint split is supposed to expose. `smoke_observation`'s
recall of 1.00 alongside precision of only 0.64 indicates the model over-predicts this class,
likely as a "default fire-adjacent" guess when it recognizes fire vocabulary but can't confidently
place the narrative framing (active vs. resolved vs. observed-but-uncertain) it saw only in unseen
template phrasings.

### Known NER limitation: bare place names misclassified

`en_core_web_sm` frequently tags a short, low-context place name as `ORG` or `PERSON` rather than
`GPE`/`LOC`. Concretely:

```
"Seeing heavy smoke near Flagstaff this morning, sky is orange"
  -> spaCy tags "Flagstaff" as ORG (dropped by extract_locations)

"Evacuations ordered near Flagstaff, Arizona as wildfire spreads"
  -> spaCy tags "Flagstaff" as GPE, "Arizona" as GPE (both correctly extracted)
```

The difference is purely the presence of disambiguating context ("Arizona", "Evacuations
ordered"). This is pinned down as a regression test
(`tests/test_ner.py::test_known_limitation_bare_placename_without_context_may_be_missed`) so a
future spaCy/model upgrade that fixes it gets noticed rather than silently masked.

**Measured impact:** on the 900 demo-event corroboration posts (each with a place name
deliberately inserted into the text), spaCy alone missed the location in **47% of
`true_corroboration` posts**. A gazetteer fallback (`src/geospatial/ner.py`, word-boundary
matching against the project's 67-place coverage list) recovered essentially all of them for this
project's specific monitored-area use case — see [methodology.md](methodology.md) — but this
fallback only applies where such a gazetteer legitimately exists; general-purpose text in the wild
would still hit this ~47% miss rate.

### Geocoding ambiguity — a real, observed example

Live inference on the text *"Evacuation order just issued near Paradise, fire is close"* resolved
"Paradise" to **Paradise, Nevada** (the Las Vegas suburb, lat 36.07/-115.15) via unconstrained
Nominatim lookup — not Paradise, California, the town devastated by the 2018 Camp Fire and the
one actually meant by essentially every real wildfire-context usage of that name. There are
multiple US towns named Paradise; the live-inference path (unlike the demo-event construction
pipeline, which passes an explicit place-type and benefits from the curated gazetteer) geocodes
the bare string with no disambiguating context. Reproducible via `POST /api/predict/text` with
that exact text, or the Live Inference page in the frontend.

This is reported as a genuine limitation of unconstrained geocoding, not fixed by ad hoc
special-casing (which would just overfit to this one example) — see
[limitations.md](limitations.md).

## Fusion / event-level errors

### Vision-uncertain events are where fusion earns its keep, and where it also fails most

On the vision-uncertain test subset (n=19), even the best fusion configuration
(vision+NLP+spatial) only reaches ROC-AUC 0.789 — a large improvement over vision-only (0.556),
but far from perfect. The remaining errors are exactly the intended hard cases:

- **Missing/weak text evidence:** an event whose 3 attached posts happen to be dominated by
  `off_topic` or `stale_or_distant` decoys (documented ~15%+15% of positive-event posts, see
  [data.md](data.md)) gets little real corroboration to fall back on when vision is uncertain —
  by construction, since real events don't guarantee useful social coverage either.
- **Misleading false alarms on negative events:** ~35% of negative-event posts are constructed to
  be spatially/temporally aligned despite describing no real fire. When vision is *also* uncertain
  on that same (real-negative) event, the fusion model has two weakly-informative-or-wrong signals
  agreeing with each other — the single hardest case in the dataset by design, and a genuine
  demonstration of why source count and cross-checking multiple independent posts matters more
  than trusting any single one.

### Small-sample caveat

The vision-uncertain ablation subset is only 19 test events (104 events total have
`vision_uncertain=True`, split ~70/15/15 across train/valid/test). The *direction* and rough
*magnitude* of the effect (vision collapsing toward random, fusion recovering most of the gap) is
robust and expected by construction, but exact metric values at this sample size carry real
variance — a larger historical FIRMS pull (more than 90 days, more regions) would tighten these
estimates. Documented honestly rather than presented with false precision.
