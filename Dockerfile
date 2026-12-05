FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml Makefile ./
COPY policies ./policies
COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip==24.3.1 && \
    pip install --no-cache-dir -e . && \
    mkdir -p artifacts

ENTRYPOINT ["make", "run"]