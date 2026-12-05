# Days-to-Sell v2 scoring service.
#   docker build -f deploy/Dockerfile -t dts-service .
#   docker run -p 8080:8080 -e DTS_API_KEYS=... -e DTS_BUNDLE_SIGNING_KEY=... \
#     -v /srv/dts/bundles:/app/models/v2/bundles:ro -v /srv/dts/data:/var/lib/dts dts-service
# Bundles are mounted read-only, not baked in: promotion is a pointer change, not a rebuild.
# Decisions and outcomes go to a SQLite (WAL) store in DTS_DATA_DIR, safe for several workers.
# Each worker holds one bundle in memory (~1-2 GB peak while scoring 50k units): size DTS_WORKERS
# to the container's memory.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DTS_PROJECT_ROOT=/app DTS_DATA_DIR=/var/lib/dts DTS_WORKERS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 dts && mkdir -p /var/lib/dts && chown dts /var/lib/dts
WORKDIR /app
COPY deploy/requirements-serving.lock /app/deploy/requirements-serving.lock
RUN pip install --no-cache-dir --no-deps -r deploy/requirements-serving.lock
COPY dts /app/dts
COPY config /app/config
COPY docs/v2/THIRD_PARTY_V2.md /app/THIRD_PARTY_NOTICES.md
USER dts
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/v1/health').status==200 else 1)"
CMD ["sh", "-c", "exec uvicorn dts.serve.api:app --host 0.0.0.0 --port 8080 --workers ${DTS_WORKERS}"]
