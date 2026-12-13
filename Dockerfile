FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BANKLENS_MODEL_PATH=/app/models_store/fraud_model.joblib \
    BANKLENS_DATA_DIR=/app/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Train a demo model on synthetic data at build time so the image works out of the box.
# For real data, mount a PaySim CSV and retrain, or mount your own model file.
RUN python -m banklens.models.train --generate-rows 50000 \
    && rm -f /app/data/transactions.csv

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "banklens.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
