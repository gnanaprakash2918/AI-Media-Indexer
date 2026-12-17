# Stage 1: Build React + Vite frontend
FROM node:22-alpine AS web-builder
WORKDIR /build/apps/web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

# Stage 2: Runtime image for API & Worker
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock alembic.ini ./
COPY packages/core/pyproject.toml packages/core/pyproject.toml
COPY apps/api/pyproject.toml apps/api/pyproject.toml
COPY apps/worker/pyproject.toml apps/worker/pyproject.toml
COPY eval/pyproject.toml eval/pyproject.toml

ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then \
      uv pip install --no-cache -r pyproject.toml --extra ml; \
    else \
      uv pip install --no-cache .; \
    fi

COPY packages ./packages
COPY apps ./apps
COPY migrations ./migrations
COPY profiles ./profiles
COPY eval ./eval
COPY scripts ./scripts
COPY --from=web-builder /build/apps/web/dist ./apps/web/dist

RUN mkdir -p /app/data/objects /app/models

EXPOSE 8000
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
