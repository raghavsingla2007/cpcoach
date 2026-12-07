# syntax=docker/dockerfile:1
# CPCoach API image (Render free web service, Docker runtime). Build from the REPO ROOT:
#   docker build -f apps/api/Dockerfile -t cpcoach-api .
# Installs only cpcoach-api and its workspace dependencies (cpcoach-cf-client, cpcoach-core),
# exactly as pinned in uv.lock (--frozen). 512 MB RAM: no pandas/polars/pyarrow/duckdb/sklearn
# may enter this image (lightgbm + numpy + scipy only; tests/test_runtime_footprint.py).

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# ----------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# 1) Third-party dependencies only (cached layer; changes only when the lock changes).
#    uv needs every workspace member's pyproject.toml to read the workspace, even ones it
#    does not install (ml). New members must be added here (and to .dockerignore).
COPY pyproject.toml uv.lock ./
COPY apps/api/pyproject.toml apps/api/
COPY packages/cf_client/pyproject.toml packages/cf_client/
COPY packages/core/pyproject.toml packages/core/
COPY ml/pyproject.toml ml/
RUN uv sync --frozen --no-dev --package cpcoach-api --no-install-workspace

# 2) Workspace packages, installed as regular (non-editable) wheels so /src is not needed later.
COPY packages/cf_client/README.md packages/cf_client/
COPY packages/cf_client/src packages/cf_client/src
COPY packages/core/README.md packages/core/
COPY packages/core/src packages/core/src
COPY apps/api/src apps/api/src
RUN uv sync --frozen --no-dev --package cpcoach-api --no-editable

# ----------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
# libgomp1: the OpenMP runtime LightGBM's Linux wheel links against (slim images lack it).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
# The committed, gated model bundle (PLAN.md §5.7), verified (sha256 + feature spec) at startup.
COPY --chown=app:app apps/api/models /app/models

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    LOG_FORMAT=json \
    MODEL_DIR=/app/models
WORKDIR /app
USER app
EXPOSE 8000

# One uvicorn worker (the Codeforces limiter is per process). Host/port come from settings:
# Render injects PORT at runtime, overriding the default above.
CMD ["python", "-m", "cpcoach_api"]
