FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg curl unzip libgl1 libglib2.0-0 fonts-dejavu-core procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN curl -L -o /tmp/vosk-model.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip \
    && unzip -q /tmp/vosk-model.zip -d /app \
    && mv /app/vosk-model-small-en-us-0.15 /app/vosk-model \
    && rm /tmp/vosk-model.zip
ENV VOSK_MODEL_PATH=/app/vosk-model
COPY . .
CMD gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --worker-class gthread --workers 1 --threads 8 --timeout 600
