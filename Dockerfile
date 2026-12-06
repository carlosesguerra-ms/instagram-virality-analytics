# BAN6800 Module 3 (Sprint 1): Reproducible Instagram Virality Data Pipeline Container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CAPSTONE_DATA_DIR=/app/data \
    PIPELINE_ACTOR_ROLE=docker_pipeline_runner

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY dags/ ./dags/
COPY gx/ ./gx/
COPY src/ ./src/
COPY tests/ ./tests/
COPY docs/ ./docs/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/raw /app/data/processed /app/data/final /app/logs /app/reports \
    && chown -R appuser:appuser /app

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -m unittest discover -s tests || exit 1

CMD ["sh", "-c", "python -m unittest discover -s tests -v && python dags/instagram_virality_pipeline_dag.py --run-local"]
