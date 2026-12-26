FROM python:3.11-slim
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY factorypulse ./factorypulse
COPY services ./services
EXPOSE 8003
CMD ["uvicorn", "factorypulse.alerting_service:app", "--host", "0.0.0.0", "--port", "8003"]
