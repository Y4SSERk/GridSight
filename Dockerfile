# GridSight API image: API, workflow and the model stack (models download on first use into the
# hf-cache volume, see docker-compose.yml); Ollama runs outside the container.
# Base images pinned by digest (reproducible builds); bump deliberately.
FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS build
COPY --from=ghcr.io/astral-sh/uv:0.9@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY alembic.ini ./
RUN uv sync --frozen --no-dev

FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604
# Tesseract OCR (French + English) for scanned manual pages, used through PyMuPDF.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 gridsight
WORKDIR /app
COPY --from=build --chown=gridsight:gridsight /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 LOG_JSON=true
USER gridsight
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
# Behind a TLS reverse proxy, set FORWARDED_ALLOW_IPS to the proxy's address so the real client
# IP (X-Forwarded-For) reaches the login lockout and the audit log. Only those addresses are
# trusted; nobody else can spoof the header.
ENV FORWARDED_ALLOW_IPS=127.0.0.1
# Apply pending migrations (serialized by an advisory lock), then serve.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn gridsight.api.app:app --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips \"$FORWARDED_ALLOW_IPS\""]
