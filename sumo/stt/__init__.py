"""Speech-to-text backends."""

from __future__ import annotations

from ..config import settings
from .base import Transcriber, Utterance
from .local_whisper import LocalWhisper

_shared: Transcriber | None = None


def get_transcriber(shared: bool = True) -> Transcriber:
    """Return a transcriber. Shared by default so the model is loaded once."""
    global _shared
    if shared and _shared is not None:
        return _shared
    engine = LocalWhisper(
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute,
        language=settings.language,
    )
    if shared:
        _shared = engine
    return engine


__all__ = ["Transcriber", "Utterance", "LocalWhisper", "get_transcriber"]
