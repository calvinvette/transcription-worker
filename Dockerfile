# Multi-stage Dockerfile for Transcription Worker (GPU)
FROM nvidia/cuda:12.1-devel-ubuntu22.04 as base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3-pip \
    python3.12-dev \
    gcc \
    g++ \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip3 install uv

# Copy dependency files
COPY pyproject.toml .

# Install dependencies
RUN uv pip install --system -e .

# Download models (optional - can be done at runtime)
# RUN python3 -c "import whisperx; whisperx.load_model('large-v3')"

# Production stage
FROM base as production
ENV ENVIRONMENT=production
ENV LOG_LEVEL=info
ENV PYTHONUNBUFFERED=1

COPY . .

# Run as non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Run Celery worker
CMD ["celery", "-A", "transcription_worker.celery_app", "worker", \
     "--loglevel=info", "--queues=transcription", "--concurrency=1"]
