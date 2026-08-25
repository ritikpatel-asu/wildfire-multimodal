# Architecture

## System diagram

```mermaid
flowchart TB
    subgraph Sources["Data Sources"]
        Kaggle[("Kaggle satellite tiles\n(REAL)")]
        FIRMS[("NASA FIRMS\nactive-fire detections\n(REAL)")]
        CrisisLex[("CrisisLexT26\n2012 CO wildfires\n(REAL)")]
        SynGen["Synthetic Reddit-style\npost generator\n(SYNTHETIC)"]
    end

    subgraph ETL["ETL / src/etl"]
        VisionSplit["build_vision_splits.py\nspatial-block leakage fix"]
        TextSplit["build_text_datasets.py\ntemplate-disjoint leakage fix"]
        Events["build_events.py\nDBSCAN clustering"]
        DemoEvents["build_demo_events.py\nnegative-event construction\n+ synthetic corroboration"]
    end

    subgraph Models["Model Training"]
        VisionTrain["src/vision/train.py\nResNet-18 / ResNet-50"]
        NLPTrain["src/nlp/train.py\nDistilBERT"]
        FusionTrain["src/fusion/train.py\nbaseline + GBM + ablation"]
    end

    subgraph Reasoning["Geospatial / Temporal"]
        NER["NER + gazetteer\n(src/geospatial/ner.py)"]
        Geocode["Nominatim geocoding\n(cached)"]
        SpatialTemporal["spatial/temporal\ncompatibility scoring"]
    end

    subgraph Serving["Serving Layer"]
        API["FastAPI\n(api/main.py)"]
        MLflow[("MLflow\nsqlite tracking store")]
        Frontend["React + Vite console"]
    end

    Kaggle --> VisionSplit --> VisionTrain
    FIRMS --> Events --> DemoEvents
    SynGen --> TextSplit --> NLPTrain
    CrisisLex -.eval only.-> NLPTrain
    SynGen --> DemoEvents
    DemoEvents --> NER --> Geocode --> SpatialTemporal --> FusionTrain
    VisionTrain -->|test predictions| FusionTrain
    NLPTrain -->|live + precomputed scores| FusionTrain
    VisionTrain --> MLflow
    NLPTrain --> MLflow
    FusionTrain --> MLflow
    FusionTrain --> API
    MLflow --> API
    API --> Frontend
```

## Component responsibilities

| component | responsibility | key files |
|---|---|---|
| **ETL** | acquire, validate, and leakage-audit every dataset; construct the event-level demo/eval set | `src/etl/`, `scripts/*.py` |
| **Vision** | ResNet fire/no-fire classifier, overlapping-patch aggregation, Grad-CAM | `src/vision/` |
| **NLP** | DistilBERT relevance/context classifier, synthetic post generation | `src/nlp/` |
| **Geospatial** | NER, geocoding (cached), haversine distance, spatial/temporal compatibility scoring | `src/geospatial/` |
| **Fusion** | event feature engineering, baseline + learned fusion models, ablation study | `src/fusion/` |
| **Inference** | thin live-inference wrappers, simulated streaming replay | `src/inference/` |
| **Data schema** | canonical `WildfireEvent` pydantic model with explicit provenance tagging, data-quality checks | `src/data/` |
| **API** | serves precomputed events/metrics + live text/event-corroboration inference | `api/` |
| **Frontend** | ML-ops console: overview, event map/detail, model performance, data quality, experiments, live inference | `frontend/` |
| **Config** | every tunable parameter lives in `configs/*.yaml`, never hardcoded | `configs/` |

## Why an event-level schema instead of a table join

Rather than joining an image table to a Reddit-post table by row proximity, every subsystem reads
and writes a single `WildfireEvent` pydantic model (`src/data/schema.py`). This buys three things
concretely used elsewhere in the codebase:

1. **Provenance travels with the data.** Every field's `Provenance` (REAL / SYNTHETIC /
   SIMULATED_STREAM) is explicit and checked by pydantic at construction time, so it's impossible
   to silently forget which parts of a record are observed vs. constructed — this is what lets the
   API's `mode` field and the frontend's provenance badges be correct without a separate bookkeeping
   layer.
2. **Fusion features are computed once, consistently.** `src/fusion/features.py` populates the
   same schema fields (`spatial_compatibility`, `temporal_compatibility`, `text_probability`,
   `vision_probability`) that the API's `explain_event` reads directly — there's one definition of
   what these numbers mean, not a training-time version and a serving-time version that could
   drift apart.
3. **The explainability endpoint is a direct read, not a re-derivation.** `GET /api/events/{id}`
   returns the evidence breakdown by reading the same fields the fusion model was trained on,
   rather than recomputing an approximation for display purposes.

## Request flow: event detail page

```
Frontend (EventDetail.tsx)
  → GET /api/events/{event_id}
    → api/data_access.py: read data/processed/fusion_events.parquet (cached in memory)
    → src/inference/pipeline.py::explain_event(): baseline_weighted_fusion() + LearnedFusionModel.predict_proba()
    → read data/interim/demo_event_posts_featured.parquet, filter by event_id
  ← { event, explanation, related_posts }
```

No model inference happens on this path — everything is a read of precomputed artifacts, so this
route is fast (~10-50ms) regardless of vision/NLP model size. Model inference only happens on the
explicitly-labeled `LIVE_MODEL_INFERENCE` routes (`/api/predict/text`,
`/api/predict/event-corroboration`).

## Request flow: live text inference

```
Frontend (Live.tsx)
  → POST /api/predict/text {text}
    → src/nlp/inference.py::score_texts(): DistilBERT forward pass (real, live)
    → src/geospatial/ner.py::extract_locations(): spaCy NER (real, live)
    → src/geospatial/geocode.py::geocode_location(): Nominatim lookup, cached (real, live network call on cache miss)
  ← { mode: "LIVE_MODEL_INFERENCE", predicted_label, label_probabilities, extracted_locations }
```

## Deployment topology

See [deployment.md](deployment.md) for full instructions. In brief: `Dockerfile` builds a
CPU-only API image (torch installed from the CPU wheel index, not the CUDA default, to avoid
bundling ~2GB of unused CUDA runtime); `frontend/Dockerfile` is a multi-stage Node build served by
nginx. Trained model checkpoints and precomputed event data are **not** baked into the API image —
they're mounted as read-only volumes at runtime (`docker-compose.yml`), which lets the image build
succeed in CI without ever training a model, and matches a standard "immutable code image, external
model artifacts" production pattern.
