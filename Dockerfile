# API service -- serves precomputed event/model data plus live NLP/geospatial inference.
# CPU-only by design: the container runs the trained checkpoints for inference, not training,
# and torch gracefully falls back to CPU (src/vision/model.py::get_device) when no GPU is present.
FROM python:3.12-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
# CPU-only torch wheels explicitly, from the dedicated index -- the default PyPI `torch` wheel
# bundles CUDA and is several times larger, which is wasted weight in a CPU-only container.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e ".[vision,nlp]" \
    && python -m spacy download en_core_web_sm

COPY api ./api
COPY configs ./configs

# Trained model checkpoints, precomputed event data, and the MLflow tracking DB are intentionally
# NOT baked into this image (they're large binaries, correctly excluded from git -- see
# project spec section 28). Mount them at runtime instead: `docker compose up` does this via
# docker-compose.yml's volumes, matching a common ML deployment pattern (immutable code image +
# externally-supplied model artifacts) and letting `docker build` succeed in CI without a trained
# model ever existing. The API degrades gracefully (empty lists / 503, never a crash) when these
# paths are missing -- see api/data_access.py.
RUN mkdir -p models data/processed data/interim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
