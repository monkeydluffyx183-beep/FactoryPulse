FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    SQLITE_PATH=/data/factorypulse.db
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY factorypulse ./factorypulse
COPY services ./services
COPY scripts ./scripts
COPY ml ./ml

RUN mkdir -p /data /app/artifacts/models
EXPOSE 8000 8001 8002 8003 8501
CMD ["python", "-m", "factorypulse.web", "--host", "0.0.0.0", "--port", "8000"]
