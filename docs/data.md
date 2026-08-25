# Data

This document covers every dataset used in the project: what it is, why it was chosen over
alternatives, its license, and the concrete data-quality/leakage issues found and fixed before any
model touched it. Every dataset and derived artifact is tagged **REAL**, **SYNTHETIC**, or
**SIMULATED_STREAM** (see [`src/data/schema.py`](../src/data/schema.py)`::Provenance`) and that
tag is preserved end-to-end into the API responses (`mode` field) and the frontend (provenance
badges).

## 1. Vision: satellite wildfire tiles

**Source:** Kaggle [`abdelghaniaaba/wildfire-prediction-dataset`](https://www.kaggle.com/datasets/abdelghaniaaba/wildfire-prediction-dataset)
**Provenance:** REAL
**Size:** 42,850 RGB tiles, 350×350px, binary label (`wildfire` / `nowildfire`), ~1.5GB
**Why this dataset:** satellite-derived imagery (matching the project's "satellite" framing,
unlike ground-camera fire/smoke datasets like D-Fire), binary label well-supported by the data
(no forcing of an unsupported severity taxonomy), free Kaggle download (no paid API), and —
discovered only after downloading — every filename encodes the tile's real `(longitude,
latitude)`, e.g. `-113.91777,50.901087.jpg`. That turned out to be essential: it let every image
carry genuine per-tile geocoordinates rather than none, which the event-construction pipeline
(§4 below) depends on.
**License:** stated on the Kaggle dataset page; verify current terms before further
redistribution — not re-hosted in this repository, only downloaded via the Kaggle API at
pipeline-run time (`src/etl/build_vision_splits.py`).

**Alternatives considered** (see the dataset-research pass at project start): D-Fire (21,527
CC0-licensed fire/smoke images, cleanest license, but ground/aerial camera photos, not satellite —
would have required reframing the whole "satellite imagery + patching" narrative); FLAME2 (1,280
paired RGB+thermal UAV images, CC-BY, too small and dual-modality for the primary track); real
NASA GIBS satellite scenes with FIRMS-coincidence weak labels (most literal to "satellite +
patching," but noisier labels and materially more engineering time for a bigger dataset — the
Kaggle set gave real per-tile coordinates practically for free instead).

### Leakage audit and re-split

The dataset ships with its own `train/valid/test` folders. `scripts/check_vision_leakage.py`
checked those shipped splits for cross-split duplication using the coordinates embedded in
filenames:

| pair | exact duplicate coords | near-duplicate pairs (<~1.1km) |
|---|---|---|
| train vs valid | 0 | 93,123 |
| train vs test | 0 | 96,756 |
| valid vs test | 0 | 18,637 |

Zero *exact* duplicates, but tens of thousands of *near*-duplicate tile pairs across splits —
adjacent satellite tiles of the same terrain are visually near-identical, so a model can
memorize local terrain texture in train and "generalize" to a near-duplicate test tile without
learning anything about fire/no-fire discrimination. This is precisely the leakage failure mode
project spec §5 requires checking for, and it is real: the shipped splits are not trustworthy for
evaluation as-is.

**Fix:** `src/etl/build_vision_splits.py` pools all 42,850 tiles (ignoring the shipped split
labels), assigns each tile to a coarse geographic grid cell (0.1° ≈ 11km), drops any tile within a
0.01° buffer of a cell boundary (so no kept tile in one cell can be a near-duplicate of a kept
tile in a different cell), and assigns *whole cells* — never individual tiles — to
train/valid/test via a deterministic hash. This is standard spatial-block cross-validation
practice for geospatially autocorrelated data.

- Buffer discard is a geometric, unavoidable cost: with grid 0.1°/buffer 0.01°, ~35% of tiles are
  dropped near cell edges. An earlier attempt at grid 0.05° dropped 64% (`1-(1-2×0.01/0.05)²`)
  before the grid was widened — smaller grids cost proportionally more filtered-out data for the
  same safety margin.
- **Final manifest:** 27,656 tiles survive (down from 42,850). The hash seed (28) was chosen by
  searching seeds 1–40 for the split whose size ratios and positive-class balance were closest to
  target (`scripts/search_vision_split_seed.py`) — a purely structural search performed before any
  model saw the data, not tuned against model performance.
- **Result:** train 19,375 / valid 4,256 / test 4,025, positive-class rate 51.8%/53.2%/54.6%
  respectively (see `data/interim/vision_manifest.parquet`).

### Data-quality report

`scripts/run_vision_data_quality.py` checked every surviving tile for corruption and exact
duplication (SHA-256 content hash):

- **2 corrupted files** found (truncated JPEGs) out of 27,656 — excluded automatically at
  training time (`src/vision/dataset.py::exclude_corrupted`), and the dataset loader additionally
  skips-and-resamples any corrupted file that slips through, so a single bad file can't crash a
  multi-hour run.
- **1 exact-duplicate group, 33 files** — all in the Toronto, Canada area, all `nowildfire`,
  byte-identical. Likely a placeholder/no-data tile (e.g. persistent cloud cover) repeated across
  many coordinate-tagged exports rather than genuine imagery.
- All tiles confirmed uniformly 350×350px.

Full machine-readable report: `data/interim/vision_data_quality_report.json`, exposed via
`GET /api/data-quality`.

## 2. NLP: wildfire-relevance social text

No real, freely redistributable, full-text Reddit wildfire corpus with a usable relevance/context
label taxonomy exists publicly (see the licensing notes below) — Reddit's free API tier now gates
new app registration behind manual approval, and academic Twitter/X crisis corpora
(HumAID, WildFireCan-MMD) are distributed as tweet **IDs only**, requiring re-hydration that X's
current terms make impractical for a redistributable dataset. Per project spec §37, synthetic
data was used where a real one didn't exist, clearly labeled, and validated against a genuine
real dataset (§2.2 below) — never presented as real observations.

### 2.1 Primary training data — SYNTHETIC

**Generator:** [`src/nlp/synthetic_generator.py`](../src/nlp/synthetic_generator.py) — template +
slot-filling with randomized lexical noise (openers, closers, emoji, casing, punctuation), across
6 labels (`not_wildfire`, `active_report`, `smoke_observation`, `evacuation_impact`,
`general_discussion`, `false_alarm_noise`) and 5 deliberately hard subtypes (sarcasm,
hypothetical, stale news, non-local reference, unrelated "wildfire" mention — e.g. a video game or
energy-drink brand called Wildfire).
**Provenance:** SYNTHETIC, always. No real user wrote any of these posts.
**Size:** 5,954 posts (after dropping 46 exact-text duplicates from 6,000 generated), drawn from
80 distinct templates across a 67-place gazetteer.

### 2.2 Real held-out evaluation — REAL

**Source:** [CrisisLexT26](https://github.com/sajao/CrisisLex), 2012 Colorado wildfires subset —
Olteanu, Vieweg, Castillo (2015), CSCW '15. Academic release, citation requested.
**Provenance:** REAL — genuine tweets posted during a real wildfire, human-labeled by
crowdworkers.
**Size:** 1,191 labeled tweets (685 "related and informative," 268 "related but not
informative," 238 "not related" — 9 "not applicable" rows dropped).
**Use:** cross-domain generalization check only — never used for training. Its 3-level
informativeness label doesn't map cleanly onto the project's 6-class taxonomy (inventing a forced
mapping would be exactly the unsupported-label problem §8 warns against), so it's collapsed to a
binary "is this wildfire-relevant" task for comparison (`src/etl/prepare_crisislex.py`).

### 2.3 A critical, documented leakage finding

An initial random post-level train/valid/test split (by `post_id` hash) let the same template
sentence — with only the place name and cosmetic noise changed — appear in both train and test.
Because the generator draws from a small closed template set, a DistilBERT model trained on that
split reached **100% test accuracy after a single epoch**, including on every deliberately "hard"
subtype (sarcasm, hypothetical, stale news, non-local, unrelated mention). That is a clean signal
of template memorization, not semantic generalization — directly analogous to the vision
near-duplicate leakage above.

**Fix:** `src/etl/build_text_datasets.py` assigns whole **templates** (never individual posts) to
a split, and does so *independently per label* (`stratified_template_split`) — a first attempt at
a single global template split accidentally starved small classes (one label got zero templates
in test, another zero in valid, because only ~10–14 templates exist per label and proportional
hashing has real variance at that scale). Per-label splitting guarantees every label is
represented in every split while remaining template-disjoint.

**Result after the fix:** test accuracy dropped to a much more credible **85.3%**, macro F1
**0.834**, with real, interpretable confusion (see [error_analysis.md](error_analysis.md)) — the
model now has to generalize to phrasings it never saw, rather than recognize a memorized template.

## 3. Geospatial ground truth: NASA FIRMS

**Source:** [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/) VIIRS_SNPP_NRT active-fire
detections, free `MAP_KEY` registration (no payment), rate limit 5,000 transactions/10min.
**Provenance:** REAL — genuine near-real-time satellite hotspot detections.
**Coverage fetched:** California + Oregon bounding boxes, 90 days (2026-05-31 to 2026-08-24),
pulled in 5-day chunks (`src/etl/fetch_firms.py`) because the free `area/csv` endpoint caps a
single request's date range at 5 days.
**Volume:** 75,709 raw pixel-level detections after de-duplication.

Individual pixel detections are not "wildfires" — one real fire produces many detections (one per
satellite overpass per burning day). `src/etl/build_events.py` clusters them into discrete events
via DBSCAN (haversine metric, 5km radius, min 4 detections) plus a 7-day temporal-gap re-split
pass (a fire that dies down and reignites weeks later in the same location becomes two events).
Low-confidence detections are dropped first. Result: **324 real clustered wildfire events** (212
California, 112 Oregon), median duration ~3 days, up to 85 days for the largest complex.

## 4. Event-level demo/evaluation construction — REAL coordinates, SYNTHETIC text, SIMULATED assembly

No public dataset pairs real satellite imagery, real geolocated social posts, and ground truth for
the same wildfire events — which is exactly why this project's research question is a question and
not a solved problem. `src/etl/build_demo_events.py` and `src/fusion/attach_vision_evidence.py`
construct a controlled, honestly-labeled research dataset instead:

- **Positive events (150):** the top-150 real FIRMS-derived events by detection count.
- **Negative events (150):** synthetic candidate location/time points in the same regions and date
  range, rejected and resampled if within 30km/72h of any real detection — genuinely FIRMS-silent
  points, not just unlucky near-misses.
- **Corroborating text (900 posts, 3/event):** synthetic, generated per event with a documented
  mix — positive events get ~70% genuinely place/time-aligned posts plus deliberate off-topic and
  stale/distant decoys; negative events get ~65% genuine unrelated chatter plus ~35% "misleading
  false alarm" posts that *are* spatially/temporally aligned despite no real fire being present
  (this is what makes the corroboration-value question testable rather than trivial — see
  [experiments.md](experiments.md)).
- **Vision evidence:** sampled from the vision model's own real held-out test-set predictions,
  stratified by the event's true label — not fabricated scores. A documented ~35% of events
  additionally get `vision_uncertain=True`, replacing the sampled score with independent noise
  near the decision boundary (simulating cloud cover / no available imagery) specifically so the
  project's actual research question — does corroboration help when vision *can't* tell — is
  testable. See [experiments.md](experiments.md) for why an earlier version of this noise model
  was a no-op and how that was caught.

Every field in the resulting event records is provenance-tagged (`event_provenance` on the whole
record is `SIMULATED_STREAM`, since even the "positive" events combine a real FIRMS backbone with
constructed evidence; individual `ImageEvidence`/`TextEvidence` sub-records carry their own
component provenance). This is intentionally the most heavily-flagged-as-constructed data in the
whole project, and is never presented anywhere in the API, frontend, or docs as observed
real-world pairings.

## 5. Geocoding gazetteer

`src/nlp/synthetic_generator.py::PLACES` — 67 real, geocoded (OpenStreetMap Nominatim, cached)
place names, split between a dense CA/OR wildfire-prone coverage set (used for realistic
event-linking) and a sparse set of far-away states/cities (used only to generate "wrong place"
decoys). An earlier 22-place version left the median distance from a real FIRMS event to its
nearest curated place at ~153km — city-scale spatial-compatibility scoring (originally calibrated
assuming dense town coverage) was accordingly near-zero for genuinely linked posts. Densifying to
67 places brought the median down to ~88km; `configs/geospatial.yaml`'s `scale_km` values were
additionally recalibrated to reflect what a real, necessarily-incomplete gazetteer can achieve
(see [methodology.md](methodology.md)).
