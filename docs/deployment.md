# Deployment

## Local development (no Docker)

Requires: Python 3.12, [`uv`](https://github.com/astral-sh/uv), Node 20+, a free Kaggle account
(for the vision dataset) and a free NASA FIRMS `MAP_KEY` (see `.env.example`).

```bash
# 1. environment + dependencies
make setup

# 2. pull and prepare every dataset (Kaggle, FIRMS, CrisisLex, synthetic generation)
make data

# 3. train every model + build the fusion feature set
make train

# 4. run the full test suite + leakage audit
make evaluate

# 5a. API (terminal 1)
make api          # http://localhost:8000, docs at /docs

# 5b. frontend (terminal 2)
make frontend      # http://localhost:5173
```

`configs/*.yaml` holds every tunable parameter (batch sizes, image size, thresholds, patch
overlap, etc.) — nothing important is hardcoded in source. `.env.example` documents every
environment variable the pipeline reads (Kaggle credentials are handled by the `kaggle` CLI's own
`~/.kaggle/kaggle.json` or `~/.kaggle/access_token`, never by this project's own `.env`).

## Docker

```bash
docker compose up --build
```

- `api` service: `Dockerfile` (project root) — CPU-only PyTorch (installed from the dedicated CPU
  wheel index, not the CUDA-bundled PyPI default, to avoid ~2GB of unused CUDA runtime in the
  image), exposes port 8000, healthcheck on `/health`.
- `frontend` service: `frontend/Dockerfile` — multi-stage Node build served by nginx, exposes port
  3000, SPA routing configured in `frontend/nginx.conf`.

**Trained model checkpoints, precomputed event data, and the MLflow tracking DB are mounted as
read-only volumes, not baked into the API image** (`docker-compose.yml`'s `volumes:` section) —
run `make data && make train` locally first so `models/`, `data/processed/`, `data/interim/`, and
`mlruns.db` exist, then `docker compose up`. This keeps the image build itself independent of any
trained artifact (verified: `docker build .` succeeds from a clean checkout with none of those
paths present, matching CI's `docker-build` job in `.github/workflows/ci.yml`), and matches a
standard "immutable code image, externally-supplied model artifacts" production pattern rather
than baking large, frequently-changing binaries into the image layer cache.

**Verified locally** (Docker Desktop on Windows/WSL2): `docker build .` succeeds standalone with
no model artifacts present. `docker compose up --build` brings up both services with the volume
mounts populated; confirmed end-to-end:
- `GET /health` → `200 {"status": "ok"}`
- `GET /api/events` and `GET /api/model-performance` → real precomputed data served correctly
  through the mounted volumes (i.e. the mount-instead-of-bake pattern above actually works, not
  just builds)
- `POST /api/predict/text` → genuine live inference *inside the container* (DistilBERT forward
  pass from the mounted checkpoint + a live Nominatim geocoding network call), returning correct
  results
- frontend container reachable at `http://localhost:3000`, serving the built SPA

## CI/CD

`.github/workflows/ci.yml`, three jobs on every push/PR to `main`:

1. **lint-and-test** — ruff lint, then `pytest -m "not integration"` (the fast unit suite, ~103
   tests, no trained-model or live-network dependency — see `tests/test_api.py`'s docstring for
   why the `integration` marker exists and what it excludes).
2. **frontend** — `npx tsc -b --noEmit` (type check) + `npm run build`.
3. **docker-build** — `docker build .` as a build-only smoke test (no push), depends on
   `lint-and-test` passing first. Deliberately does **not** train any model or require trained
   artifacts (project spec §32: no expensive workflows on every commit).

Integration tests (`pytest -m integration`) and the full `make data && make train` pipeline are
intentionally **not** run in CI — they require real trained checkpoints, GPU time, and live
network geocoding calls, none of which belong in a per-commit workflow. Run them locally via
`make evaluate` (which runs both marker sets) after `make train`.

## Hosting strategy (zero-cost)

This project is designed to cost $0 to build, run, and demonstrate, per project spec §22/§41. The
realistic zero-cost hosting picture for a project with this shape (a CPU-inference FastAPI backend
+ a static-buildable React frontend):

- **Frontend:** trivially free and straightforward — any static host with a generous free tier
  (Vercel, Netlify, GitHub Pages, Cloudflare Pages) can serve the Vite build output
  (`frontend/dist/`) directly, pointed at a hosted API via `VITE_API_BASE_URL`.
- **API:** the harder piece. A CPU-inference FastAPI service (DistilBERT + spaCy + geocoding) is
  more than a pure static site but well within what free tiers on Render, Railway, or Fly.io
  target — with the caveat that all of them impose cold-start delays and/or monthly usage caps on
  their free tiers, and none were exercised in this project as a live public deployment (that
  would require creating and configuring a third-party account, which is a decision for whoever
  publishes this repository, not something to do unprompted).
- **Recommended realistic path**, matching project spec §22's explicit fallback for exactly this
  situation: host the frontend for free, pointed at precomputed/demo data (already the
  `DEMO_PRECOMPUTED` mode built into every relevant API route) rather than a live backend, and
  provide full local `docker compose up` instructions (above) as the way to run live inference.
  This repository is structured so that split is a `VITE_API_BASE_URL` build-arg change away, not
  a rearchitecture.

## Environment notes specific to this build machine

Documented honestly per project spec §21/§46 ("local Dell G16 execution verified"): this project
was built and verified on a Windows laptop with an RTX 4060 (8GB VRAM) and 16GB system RAM. Two
concrete, real constraints were hit and worked around, both worth knowing if reproducing on
similar hardware:

- **DataLoader worker count.** `num_workers=4` with `persistent_workers` and `pin_memory` caused a
  Windows "paging file too small" crash (`error 1455`) under concurrent load on this 16GB-RAM
  machine; `configs/vision.yaml` now uses `num_workers=2`. Raise it if more RAM is available.
- **CUDA vs. CPU PyTorch wheel.** The default `pip install torch` on Windows/Linux pulls a
  CUDA-bundled wheel (~2GB+); this project installs from
  `https://download.pytorch.org/whl/cu121` (local dev, GPU) or
  `https://download.pytorch.org/whl/cpu` (Docker image) explicitly — see `Makefile`'s `setup`
  target and the `Dockerfile`.
