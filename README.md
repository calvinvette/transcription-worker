# Transcription Worker

GPU-powered Celery worker for audio transcription and speaker diarization.

## Features

- WhisperX transcription (large-v3 model)
- First-pass diarization (pyannote 3.1)
- Speaker embedding extraction (Titanet)
- Model pinning in GPU memory
- Celery task queue integration

## Model Pinning

Models are loaded once and kept in memory:

```python
# Global model manager
_model_manager = None

def get_model_manager():
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager(settings)
        _model_manager.load_models()
    return _model_manager
```

## Tasks

### transcribe_audio
Main transcription task:
```python
transcribe_audio.delay(
    transcription_id="uuid",
    audio_path="/path/to/audio.wav",
    language="en",
    min_speakers=2,
    max_speakers=8,
)
```

### process_chunk
Stream chunk processing:
```python
process_chunk.delay(
    chunk_id="uuid",
    chunk_path="/path/to/chunk.wav",
)
```

## Running the Worker

```bash
# Install dependencies
uv sync

# Run Celery worker
celery -A transcription_worker.celery_app worker \
    --loglevel=info \
    --queues=transcription \
    --concurrency=1

# Warm up models first
celery -A transcription_worker.celery_app call transcription_worker.main.warmup_models
```

## Docker

```bash
# Build (requires nvidia-docker for GPU)
docker build -t transcription-worker .

# Run with GPU
docker run --gpus all transcription-worker
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `WHISPER_MODEL` | Whisper model | `large-v3` |
| `DEVICE` | Device (cuda/cpu) | `cuda` |
| `BATCH_SIZE` | Inference batch size | `16` |
| `HF_TOKEN` | HuggingFace token | - |
| `CELERY_BROKER_URL` | Celery broker | `redis://localhost:6379/1` |

## Performance

- Model load time: ~30s (one-time)
- Transcription: 7-15x real-time (H100)
- Diarization: ~2x real-time
- Memory usage: ~12GB VRAM
