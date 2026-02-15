"""Configuration settings for Transcription Worker."""

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Worker settings."""
    
    # Application
    app_name: str = "Transcription Worker"
    environment: str = "development"
    
    # Celery
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/1"
    
    # Models
    whisper_model: str = "large-v3"
    device: str = "cuda"  # or "cpu"
    batch_size: int = 16
    compute_type: str = "float16"  # or "int8"
    
    # Diarization
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    min_speakers: int = 2
    max_speakers: int = 8
    
    # HuggingFace
    hf_token: str = ""
    
    # Storage (S3/MinIO)
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_region: str = "us-east-1"
    silver_bucket: str = "silver-artifacts"
    
    # Database
    database_url: str = "postgresql+asyncpg://transcription:transcription@localhost:5432/transcription_engine"
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
