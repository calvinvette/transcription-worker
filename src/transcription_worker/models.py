"""Model manager for loading and using WhisperX and diarization models."""

import hashlib
from pathlib import Path

import numpy as np
import structlog
import torch
import whisperx

logger = structlog.get_logger()


class ModelManager:
    """Manages ML model lifecycle (load, cache, inference)."""
    
    def __init__(self, settings):
        self.settings = settings
        self.device = torch.device(settings.device if torch.cuda.is_available() else "cpu")
        self.compute_type = settings.compute_type if torch.cuda.is_available() else "int8"
        self.whisper_model = None
        self.whisper_model_name = settings.whisper_model
        self.align_model = None
        self.diarization_pipeline = None
        self.embedding_model = None
    
    def load_models(self):
        """Load all models into memory."""
        logger.info(
            "models.loading",
            device=str(self.device),
            whisper_model=self.whisper_model_name,
            compute_type=self.compute_type,
        )
        
        # Load WhisperX model
        logger.info("models.loading_whisper", model=self.whisper_model_name)
        self.whisper_model = whisperx.load_model(
            self.whisper_model_name,
            self.device,
            compute_type=self.compute_type,
            language=None,  # Auto-detect
        )
        logger.info("models.whisper_loaded")
        
        # Load diarization pipeline
        logger.info("models.loading_diarization")
        self.diarization_pipeline = whisperx.DiarizationPipeline(
            model_name=self.settings.diarization_model,
            use_auth_token=self.settings.hf_token,
            device=self.device,
        )
        logger.info("models.diarization_loaded")
        
        logger.info("models.all_loaded")
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """Load audio file using WhisperX.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Audio array at 16kHz
        """
        logger.info("audio.loading", path=audio_path)
        audio = whisperx.load_audio(audio_path)
        logger.info("audio.loaded", samples=len(audio), duration=len(audio) / 16000)
        return audio
    
    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        batch_size: int = 16,
    ) -> dict:
        """Transcribe audio with WhisperX.
        
        Args:
            audio: Audio array at 16kHz
            language: Language code (e.g., 'en') or None for auto-detect
            batch_size: Batch size for inference
        
        Returns:
            Transcription result with segments
        """
        logger.info("transcription.starting", language=language, batch_size=batch_size)
        
        # Transcribe
        result = self.whisper_model.transcribe(
            audio,
            batch_size=batch_size,
            language=language,
        )
        
        detected_language = result.get("language", language or "unknown")
        logger.info(
            "transcription.completed",
            language=detected_language,
            segments=len(result.get("segments", [])),
        )
        
        # Load alignment model for word-level timestamps
        if detected_language and detected_language != "unknown":
            logger.info("alignment.loading", language=detected_language)
            align_model, align_metadata = whisperx.load_align_model(
                language_code=detected_language,
                device=self.device,
            )
            
            # Align
            result = whisperx.align(
                result["segments"],
                align_model,
                align_metadata,
                audio,
                self.device,
                return_char_alignments=False,
            )
            
            logger.info("alignment.completed")
        
        return result
    
    def diarize(
        self,
        audio_path: str,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ):
        """Perform speaker diarization.
        
        Args:
            audio_path: Path to audio file
            min_speakers: Minimum expected speakers
            max_speakers: Maximum expected speakers
        
        Returns:
            Diarization segments
        """
        logger.info(
            "diarization.starting",
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        
        # Run diarization
        diarize_segments = self.diarization_pipeline(
            audio_path,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        
        logger.info("diarization.completed", segments=len(diarize_segments))
        
        return diarize_segments
    
    def assign_speakers(
        self,
        transcript: dict,
        diarization_segments,
    ) -> dict:
        """Assign speakers to transcript segments.
        
        Args:
            transcript: WhisperX transcription result
            diarization_segments: Pyannote diarization output
        
        Returns:
            Transcript with speaker labels
        """
        logger.info("speaker_assignment.starting")
        
        result = whisperx.assign_word_speakers(
            diarization_segments,
            transcript,
        )
        
        # Count unique speakers
        speakers = set()
        for segment in result.get("segments", []):
            speaker = segment.get("speaker")
            if speaker:
                speakers.add(speaker)
        
        logger.info("speaker_assignment.completed", speakers=len(speakers))
        
        return result
    
    def extract_embeddings(
        self,
        audio: np.ndarray,
        transcript: dict,
    ) -> dict:
        """Extract speaker embeddings from segments.
        
        Args:
            audio: Audio array
            transcript: Transcription with speaker labels
        
        Returns:
            Dictionary mapping speaker IDs to embeddings
        """
        logger.info("embeddings.extracting")
        
        # TODO: Implement Titanet embedding extraction
        # For now, return empty dict
        embeddings = {}
        
        logger.info("embeddings.extracted", speakers=len(embeddings))
        
        return embeddings
