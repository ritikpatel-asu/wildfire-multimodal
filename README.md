# Multimodal Wildfire Intelligence

**Can social media corroborate what a satellite can't see?** A research system combining computer
vision, NLP, geospatial/temporal reasoning, and event-level fusion to measure — not assume —
whether social-media signals help corroborate satellite wildfire detections, especially when
visual evidence is uncertain.

[Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Experiments](docs/experiments.md) · [Error Analysis](docs/error_analysis.md) · [Limitations](docs/limitations.md) · [Data](docs/data.md) · [Deployment](docs/deployment.md) · [Model Cards](docs/model_cards.md) · [Demo Scenarios](docs/demo_scenarios.md)

---

## Why this project matters

Satellite-based wildfire detection (NASA FIRMS, VIIRS/MODIS) is powerful but has real blind spots:
cloud cover, smoke self-obscuration, revisit-time gaps, and coarse pixel resolution can all delay
or miss a detection. People on the ground often notice a fire before or alongside a satellite
pass — but social media is also a famously noisy, unreliable, sarcastic, and sometimes-wrong
channel. **Is it noisy enough to be useless, or does it carry real corroborating signal — and does
that signal matter more precisely when satellite evidence is weakest?** This project builds a full
pipeline to answer that empirically, rather than assume an answer either way, and reports the
result honestly even where it's modest.

**Headline finding:** when satellite vision evidence is simulated as uncertain (cloud
cover / no clear imagery), vision-only classification collapses to **ROC-AUC 0.556** — barely
better than chance. Adding text, spatial, and temporal corroboration recovers it to **0.789**, a
**+0.233 improvement in exactly the regime this matters most**. When vision is already reliable,
fusion still helps, but only modestly (0.927 → 0.965). See [experiments.md](docs/experiments.md)
for the full ablation study, including a methodological bug that was caught and fixed along the
way (the first version of the "vision uncertain" simulation was, provably, a no-op — a good
illustration of why you check your own evaluation harness).

## Architecture

```mermaid
flowchart LR
    A["Satellite tiles\n(Kaggle, REAL)"] --> V["ResNet-18/50\nVision Classifier"]
    B["Reddit-style posts\n(SYNTHETIC generator)"] --> N["DistilBERT\nRelevance Classifier"]
    C["NASA FIRMS\nactive-fire detections\n(REAL)"] --> E["DBSCAN Event\nClustering"]
    E --> F["Event Fusion Layer"]
    V -->|vision_probability| F
    N -->|text_probability| F
    G["spaCy NER + Geocoding"] --> S["Spatial + Temporal\nCompatibility"]
    S --> F
    F --> AL["Alert Classification\n+ Explanation"]
    AL --> API["FastAPI"]
    API --> UI["React Console"]
```

Full breakdown of every component and request flow: [architecture.md](docs/architecture.md).

## Key results

| Track | Metric | Value |
|---|---|---|
| Vision (ResNet-18) | Test ROC-AUC | **0.9995** |
| Vision (ResNet-50) | Test ROC-AUC | **0.9998** |
| NLP (DistilBERT, 6-class) | Test macro F1 | **0.834** |
| Fusion (learned GBM) | Test ROC-AUC | **0.947** |
| Ablation: vision-only, vision-uncertain subset | ROC-AUC | **0.556** |
| Ablation: full fusion, vision-uncertain subset | ROC-AUC | **0.789** |

Every number above is from an actual executed MLflow run, queryable live at
`GET /api/model-performance`, `GET /api/ablation`, `GET /api/mlflow/runs`, or via
`mlflow ui --backend-store-uri sqlite:///mlruns.db`. None are estimated or fabricated — see
[experiments.md](docs/experiments.md) for the full table and methodology, and
[error_analysis.md](docs/error_analysis.md) for real failure examples (including a Grad-CAM
visualization revealing a probable label-quality issue in the source vision dataset, and a real
geocoding-ambiguity failure caught during live testing).

## Technical highlights

- **Computer vision:** ResNet-18/50 transfer learning, overlapping-patch extraction + 3 compared
  aggregation strategies, Grad-CAM explainability
- **NLP:** DistilBERT fine-tuning, synthetic data generation with deliberately hard adversarial
  subtypes (sarcasm, stale news, unrelated mentions), real cross-domain validation
- **Geospatial/temporal reasoning:** haversine distance, exponential spatial/temporal
  compatibility decay, spaCy NER + gazetteer fallback, cached Nominatim geocoding
- **Multimodal fusion:** shared event schema with explicit data-provenance tagging, two compared
  fusion strategies (weighted baseline vs. gradient-boosted), 6-experiment ablation study
- **MLOps:** MLflow experiment tracking (SQLite backend), FastAPI serving layer with explicit
  DEMO_PRECOMPUTED vs. LIVE_MODEL_INFERENCE modes, Docker + docker-compose, GitHub Actions CI
  (lint, unit tests, frontend type-check/build, Docker build smoke test)
- **Data engineering:** two independently-discovered-and-fixed data leakage bugs (satellite tile
  near-duplication across splits; NLP template memorization), machine-readable data-quality
  reports, DBSCAN-based real-event clustering from raw satellite hotspot detections
- **Frontend:** React + TypeScript + Vite console with Leaflet event map, Recharts model-metrics
  visualization, and a genuine live-inference page (not just precomputed data)

Every technology listed above is actually implemented in this repository — nothing here is
aspirational.

## Datasets (see [data.md](docs/data.md) for full provenance/licensing)

| Dataset | Provenance | Size | Use |
|---|---|---|---|
| Kaggle wildfire-prediction-dataset | REAL | 27,656 tiles (post leakage-fix) | Vision training/eval |
| Synthetic Reddit-style generator | SYNTHETIC | 5,954 posts, 80 templates | NLP training |
| CrisisLexT26 (2012 CO wildfires) | REAL | 1,191 labeled tweets | NLP cross-domain eval |
| NASA FIRMS (VIIRS NRT) | REAL | 75,709 detections → 324 clustered events | Event backbone |
| Demo event construction | REAL coords + SYNTHETIC text | 300 events, 900 posts | Fusion training/eval |

## Methodology in one paragraph

Every dataset was leakage-audited before training, not after: the vision dataset's shipped
train/valid/test split had near-zero exact duplicates but tens of thousands of near-duplicate
satellite tiles across splits (adjacent terrain, visually identical), fixed via geographic-block
re-splitting. The NLP synthetic dataset hit a subtler version of the same problem — a naive
post-level split let the same sentence template leak across train/test, producing a suspicious
100% test accuracy that was caught, diagnosed, and fixed via template-disjoint stratified
splitting (85.3% accuracy afterward — the trustworthy number). See
[methodology.md](docs/methodology.md) for every formula (spatial/temporal compatibility decay,
patch aggregation strategies, fusion architecture) and the reasoning behind each model choice.

## Repository structure

```
wildfire-multimodal/
├── src/            # data/etl/vision/nlp/geospatial/fusion/evaluation/inference modules
├── api/             # FastAPI app
├── frontend/        # React + TypeScript + Vite console
├── configs/         # every tunable parameter, no hardcoding
├── tests/           # 116 tests (unit + integration-marked)
├── scripts/         # leakage audits, data-quality checks, demo curation
├── docs/            # architecture, methodology, experiments, error analysis, limitations, data, deployment, model cards
├── .github/workflows/ci.yml
├── Dockerfile, frontend/Dockerfile, docker-compose.yml
└── Makefile          # setup, data, train, evaluate, api, frontend, demo
```

## Reproducibility

```bash
git clone <repo-url> && cd wildfire-multimodal
make setup      # Python env + CUDA/CPU torch + spaCy model
make data       # Kaggle + FIRMS + CrisisLex + synthetic generation, all leakage-audited
make train      # vision (2 architectures) + NLP + fusion (baseline + learned + ablation)
make evaluate   # leakage audit + full test suite
make api        # FastAPI on :8000
make frontend   # React console on :5173
```

Or `docker compose up --build` after `make data && make train` (see
[deployment.md](docs/deployment.md) — Docker build/run was verified locally on this project's
build machine). Random seeds are fixed and documented everywhere they matter (dataset splits,
model init); the Kaggle vision-split hash seed (28) and its selection process are documented in
[data.md](docs/data.md) as a specific example of "how was this chosen, and was it tuned against
results" (it wasn't — see that section for the actual criterion used).

## Screenshots

See the frontend console live via `make frontend` (after `make api`), or the curated
[demo scenarios](docs/demo_scenarios.md) for 10 real, reproducible event examples spanning strong
agreement, contradictory evidence, ambiguous geocoding, and constructed false positives.

## Limitations (see [limitations.md](docs/limitations.md) for the full, honest account)

This is a research prototype, not an operational wildfire detection system. No public dataset
pairs real satellite imagery with real geolocated social posts for the same events — the
event-level fusion evaluation is built on a documented, honestly-labeled construction (real FIRMS
coordinates/timestamps + real trained-model vision scores + synthetic corroborating text with
controlled decoy ratios), not observed real-world pairings. The evaluation set is small (300
events, 47 test, 19 in the vision-uncertain subset) — directionally robust, not statistically
powered at production scale. Full details, including every dataset bias, geocoding failure mode,
and NER limitation actually observed during development, are documented rather than glossed over.

## Future work

A genuinely paired real dataset (satellite + geolocated social text + ground truth) would need new
data collection under current platform terms; a real degraded-imagery vision track (actual cloud
cover / night imagery) would replace the current simulated-uncertainty approximation; a larger
historical FIRMS pull (multiple fire seasons, more regions) would tighten the ablation study's
confidence intervals.

---

*Built as an end-to-end demonstration of applied ML engineering: dataset selection and licensing
research, leakage-safe data pipelines, multimodal model training, event-level fusion, MLOps
tooling, and full-stack serving — with every claim in this README backed by an actual executed run
rather than an estimate.*
