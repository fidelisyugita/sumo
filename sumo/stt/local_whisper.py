"""Local transcription with faster-whisper. Audio never leaves the machine."""

from __future__ import annotations

import threading

import numpy as np

from .base import Utterance


def _pick_device(requested: str) -> tuple[str, str]:
    """Return (device, compute_type)."""
    if requested and requested != "auto":
        return requested, ""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


class LocalWhisper:
    """Thread-safe wrapper around a single loaded Whisper model.

    The model is loaded lazily on first use so that `sumo serve` starts instantly
    and only pays the load cost when a meeting actually begins.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.requested_compute = compute_type
        self.language = language
        self._model = None
        self._lock = threading.Lock()
        self.device = ""
        self.compute_type = ""

    @property
    def name(self) -> str:
        return f"whisper:{self.model_size}"

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            device, auto_compute = _pick_device(self.requested_device)
            compute = (
                self.requested_compute
                if self.requested_compute and self.requested_compute != "auto"
                else (auto_compute or ("float16" if device == "cuda" else "int8"))
            )
            try:
                model = WhisperModel(self.model_size, device=device, compute_type=compute)
            except Exception:
                # Typical causes: no CUDA runtime, or a compute type the CPU build
                # does not support. int8 on CPU always works.
                device, compute = "cpu", "int8"
                model = WhisperModel(self.model_size, device=device, compute_type=compute)
            self.device, self.compute_type = device, compute
            self._model = model
            return model

    def warmup(self) -> None:
        model = self._ensure()
        silence = np.zeros(16000, dtype=np.float32)
        segments, _ = model.transcribe(silence, beam_size=1)
        list(segments)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> list[Utterance]:
        model = self._ensure()
        lang = language or self.language
        with self._lock:
            segments, info = model.transcribe(
                audio.astype(np.float32),
                language=lang,
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                condition_on_previous_text=False,
            )
            detected = getattr(info, "language", None)
            out: list[Utterance] = []
            for seg in segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                out.append(
                    Utterance(
                        start_s=float(seg.start),
                        end_s=float(seg.end),
                        text=text,
                        lang=lang or detected,
                    )
                )
        return out
