"""
Voice transcription via faster-whisper (local, no API key needed).
Accepts raw audio bytes (WAV/WebM/OGG) and returns transcribed text.
"""
from __future__ import annotations
import io
import logging
import tempfile
import os

logger = logging.getLogger(__name__)

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        from app.config import settings
        logger.info("Loading Whisper model: %s", settings.whisper_model)
        _model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    return _model


def transcribe(audio_bytes: bytes, mime_type: str = "audio/webm") -> str:
    """Transcribe audio bytes to text. Returns empty string on failure."""
    if not audio_bytes:
        return ""

    # Determine file extension from mime type
    ext_map = {
        "audio/webm": ".webm",
        "audio/ogg": ".ogg",
        "audio/wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/mp4": ".mp4",
    }
    ext = ext_map.get(mime_type.split(";")[0].strip(), ".webm")

    # Write to temp file (faster-whisper needs a file path)
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model = _get_model()
        segments, _ = model.transcribe(tmp_path, beam_size=5)
        text = " ".join(seg.text for seg in segments).strip()
        logger.debug("Transcribed: %s", text[:100])
        return text
    except Exception as e:
        logger.error("Transcription failed: %s", e)
        return ""
    finally:
        os.unlink(tmp_path)
