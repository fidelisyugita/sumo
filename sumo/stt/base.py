"""Transcriber interface.

The pipeline only ever sees this interface, so swapping local Whisper for a cloud
streaming API later is a new file, not a rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Utterance:
    start_s: float  # relative to the start of the chunk
    end_s: float
    text: str
    lang: str | None = None


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> list[Utterance]:
        """Transcribe 16 kHz mono float32 audio."""
        ...

    def warmup(self) -> None:
        ...
