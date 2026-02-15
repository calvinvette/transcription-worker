"""Transcription Worker - GPU-powered transcription and diarization.

This worker:
- Loads WhisperX and diarization models in memory
- Processes transcription tasks from Celery queue
- Performs first-pass diarization (fast)
- Extracts speaker embeddings
- Stores results in database and S3
"""

from typing import Any

import structlog

from transcription_worker.celery_app import celery_app
from transcription_worker.config import Settings, get_settings
from transcription_worker.models import ModelManager
from transcription_worker.storage import StorageManager

logger = structlog.get_logger()

# Global model manager (persisted across tasks)
_model_manager: ModelManager | None = None


def get_model_manager() -> ModelManager:
    """Get or create model manager (singleton)."""
    global _model_manager
    if _model_manager is None:
        settings = get_settings()
        _model_manager = ModelManager(settings)
        _model_manager.load_models()
    return _model_manager


@celery_app.task(bind=True, max_retries=3)
def transcribe_audio(self, transcription_id: str, audio_path: str, **kwargs) -> dict:
    """Transcribe audio file.
    
    Args:
        transcription_id: UUID of the transcription record
        audio_path: Path to normalized audio file
        **kwargs: Additional parameters (language, speaker_count, etc.)
    
    Returns:
        Dictionary with transcription results
    """
    logger.info(
        "transcription.started",
        transcription_id=transcription_id,
        audio_path=audio_path,
    )
    
    try:
        settings = get_settings()
        manager = get_model_manager()
        storage = StorageManager(settings)
        
        # Load audio
        logger.info("transcription.loading_audio", transcription_id=transcription_id)
        audio = manager.load_audio(audio_path)
        
        # Transcribe with WhisperX
        logger.info("transcription.whisperx_start", transcription_id=transcription_id)
        result = manager.transcribe(
            audio,
            language=kwargs.get("language"),
            batch_size=settings.batch_size,
        )
        
        # First-pass diarization
        logger.info("transcription.diarization_start", transcription_id=transcription_id)
        diarization = manager.diarize(
            audio_path,
            min_speakers=kwargs.get("min_speakers"),
            max_speakers=kwargs.get("max_speakers"),
        )
        
        # Assign speakers to segments
        logger.info("transcription.assigning_speakers", transcription_id=transcription_id)
        result = manager.assign_speakers(result, diarization)
        
        # Extract speaker embeddings
        logger.info("transcription.extracting_embeddings", transcription_id=transcription_id)
        embeddings = manager.extract_embeddings(audio, result)
        
        # Save results to S3
        logger.info("transcription.saving_results", transcription_id=transcription_id)
        silver_path = storage.save_silver_artifact(
            transcription_id=transcription_id,
            transcript=result,
            embeddings=embeddings,
        )
        
        # Update database
        logger.info("transcription.updating_database", transcription_id=transcription_id)
        # TODO: Update transcription status in database
        
        logger.info(
            "transcription.completed",
            transcription_id=transcription_id,
            duration=result.get("duration", 0),
            segments=len(result.get("segments", [])),
        )
        
        return {
            "transcription_id": transcription_id,
            "status": "completed",
            "silver_path": silver_path,
            "duration": result.get("duration", 0),
            "segments": len(result.get("segments", [])),
            "speakers": len(set(
                s.get("speaker") for s in result.get("segments", [])
                if s.get("speaker")
            )),
        }
        
    except Exception as exc:
        logger.error(
            "transcription.failed",
            transcription_id=transcription_id,
            error=str(exc),
        )
        # Retry with exponential backoff
        raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))


@celery_app.task
def process_chunk(chunk_id: str, chunk_path: str, **kwargs) -> dict:
    """Process a single audio chunk (for streaming).
    
    Args:
        chunk_id: UUID of the chunk
        chunk_path: Path to chunk file
        **kwargs: Additional parameters
    
    Returns:
        Chunk processing results
    """
    logger.info("chunk.processing_started", chunk_id=chunk_id)
    
    try:
        manager = get_model_manager()
        
        # Load and transcribe chunk
        audio = manager.load_audio(chunk_path)
        result = manager.transcribe(
            audio,
            language=kwargs.get("language"),
            batch_size=16,
        )
        
        # Quick diarization for chunk
        diarization = manager.diarize(
            chunk_path,
            min_speakers=1,
            max_speakers=kwargs.get("max_speakers", 4),
        )
        
        result = manager.assign_speakers(result, diarization)
        
        logger.info("chunk.processing_completed", chunk_id=chunk_id)
        
        return {
            "chunk_id": chunk_id,
            "status": "completed",
            "segments": result.get("segments", []),
        }
        
    except Exception as exc:
        logger.error("chunk.processing_failed", chunk_id=chunk_id, error=str(exc))
        raise


@celery_app.task
def warmup_models() -> dict:
    """Warm up models by loading them into memory.
    
    This should be called on worker startup to ensure
    models are loaded before processing tasks.
    """
    logger.info("models.warming_up")
    
    try:
        manager = get_model_manager()
        
        # Verify models are loaded
        if manager.whisper_model is None:
            raise RuntimeError("Whisper model not loaded")
        if manager.diarization_pipeline is None:
            raise RuntimeError("Diarization pipeline not loaded")
        
        logger.info("models.warmed_up")
        
        return {
            "status": "warmed_up",
            "device": str(manager.device),
            "whisper_model": manager.whisper_model_name,
        }
        
    except Exception as exc:
        logger.error("models.warmup_failed", error=str(exc))
        raise


if __name__ == "__main__":
    # Run Celery worker
    # celery -A transcription_worker.celery_app worker --loglevel=info --queues=transcription
    pass
