FROM python:3.11-slim
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY factorypulse ./factorypulse
COPY services ./services
CMD ["python", "-m", "factorypulse.simulator", "--transport", "http", "--url", "http://ingestion:8000/api/v1/telemetry"]
