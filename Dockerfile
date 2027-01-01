# CPU-only image for the seg_suite CLI and FastAPI service.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SEG_SUITE_BACKEND=reference

WORKDIR /app

# Non-root runtime user.
RUN groupadd --system app && useradd --system --gid app --uid 10001 --home /app app

# Pinned dependencies first for better layer caching.
COPY requirements.txt requirements-service.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts
COPY data ./data
RUN pip install --no-cache-dir --no-deps -e .

RUN mkdir -p /data && chown -R app:app /app /data

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import json,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3); raise SystemExit(0 if json.load(r).get('status')=='ok' else 1)"

CMD ["uvicorn", "seg_suite.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
