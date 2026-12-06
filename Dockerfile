
FROM python:3.12-slim

LABEL org.opencontainers.image.title="COURTSIDE"
LABEL org.opencontainers.image.version="2.0"
LABEL org.opencontainers.image.description="Tennis Predictive Analytics"

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir \
    -r requirements.txt

COPY app.py .
COPY src/ ./src/
COPY assets/ ./assets/
COPY reports/ ./reports/
COPY .streamlit/config.toml ./.streamlit/config.toml

COPY data/processed/matches_clean.csv \
     ./data/processed/matches_clean.csv

COPY data/processed/player_matches.csv \
     ./data/processed/player_matches.csv

COPY data/processed/feature_config.json \
     ./data/processed/feature_config.json

COPY models/courtside_v2_atp.joblib \
     ./models/courtside_v2_atp.joblib

COPY models/courtside_v2_wta.joblib \
     ./models/courtside_v2_wta.joblib

COPY DATA_LICENSE.md .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
