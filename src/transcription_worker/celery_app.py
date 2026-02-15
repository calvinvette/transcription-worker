"""Celery application configuration."""

from celery import Celery
from transcription_worker.config import get_settings

settings = get_settings()

celery_app = Celery(
    "transcription_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["transcription_worker.main"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max per task
    worker_prefetch_multiplier=1,  # Don't prefetch tasks
    worker_concurrency=1,  # One task at a time per worker
)

# Queue configuration
celery_app.conf.task_routes = {
    "transcription_worker.main.transcribe_audio": {"queue": "transcription"},
    "transcription_worker.main.process_chunk": {"queue": "transcription"},
    "transcription_worker.main.warmup_models": {"queue": "transcription"},
}
