"""System-audio + microphone capture.

Two independent tracks are recorded:

  * ``system``  - a loopback of your output device. This is everyone else in the
    meeting, regardless of which app they are in: Teams, Zoom, Meet, Webex,
    Discord, a browser tab, or a phone on speaker.
  * ``mic``     - your microphone. This is you.

Keeping them apart gives reliable two-way speaker attribution without a
diarization model, and lets the transcriber skip silent stretches cheaply.

Audio is converted to 16 kHz mono float32, which is what Whisper wants.
"""

from __future__ import annotations

import platform
import queue
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import soundcard as sc

    SOUNDCARD_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - import guard
    sc = None  # type: ignore[assignment]
    SOUNDCARD_ERROR = str(exc)

TARGET_RATE = 16000
BLOCK_S = 0.25


class AudioUnavailable(RuntimeError):
    """Raised when no capture device could be opened."""


@dataclass
class AudioChunk:
    source: str  # 'system' | 'mic'
    speaker: str
    start_s: float
    end_s: float
    samples: np.ndarray  # mono float32 @ TARGET_RATE


@dataclass
class DeviceInfo:
    name: str
    id: str
    kind: str  # 'loopback' | 'mic' | 'speaker'
    is_default: bool = False

    def as_dict(self) -> dict:
        return {"name": self.name, "id": self.id, "kind": self.kind, "default": self.is_default}


# --------------------------------------------------------------------------- devices


def _require_soundcard() -> None:
    if sc is None:
        raise AudioUnavailable(
            "The 'soundcard' package failed to load, so audio capture is unavailable: "
            f"{SOUNDCARD_ERROR}"
        )


def list_devices() -> dict[str, list[dict]]:
    """Enumerate what we can record from."""
    _require_soundcard()
    out: dict[str, list[dict]] = {"loopback": [], "mic": [], "speaker": []}

    try:
        default_speaker = sc.default_speaker()
        default_speaker_name = default_speaker.name
    except Exception:
        default_speaker_name = None
    try:
        default_mic_name = sc.default_microphone().name
    except Exception:
        default_mic_name = None

    for dev in sc.all_microphones(include_loopback=True):
        is_loop = bool(getattr(dev, "isloopback", False))
        kind = "loopback" if is_loop else "mic"
        default = dev.name == (default_speaker_name if is_loop else default_mic_name)
        out[kind].append(DeviceInfo(dev.name, str(dev.id), kind, default).as_dict())

    for spk in sc.all_speakers():
        out["speaker"].append(
            DeviceInfo(spk.name, str(spk.id), "speaker", spk.name == default_speaker_name).as_dict()
        )
    return out


def resolve_loopback(name: str | None = None):
    """The device that hears what your speakers play."""
    _require_soundcard()
    if name:
        return sc.get_microphone(id=name, include_loopback=True)

    system = platform.system()
    if system == "Windows":
        # Loopback of the default output device.
        return sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)

    candidates = [d for d in sc.all_microphones(include_loopback=True) if getattr(d, "isloopback", False)]
    if candidates:
        return candidates[0]

    if system == "Linux":
        # PulseAudio/PipeWire expose output monitors as regular sources.
        for dev in sc.all_microphones(include_loopback=True):
            if "monitor" in dev.name.lower():
                return dev
    if system == "Darwin":
        # macOS has no native loopback; a virtual device must be installed.
        for dev in sc.all_microphones(include_loopback=True):
            low = dev.name.lower()
            if any(k in low for k in ("blackhole", "soundflower", "loopback", "aggregate")):
                return dev
        raise AudioUnavailable(
            "macOS cannot capture system audio without a virtual audio device. "
            "Install BlackHole (brew install blackhole-2ch), route your output through it, "
            "then re-run. Microphone-only recording still works with --no-system."
        )
    raise AudioUnavailable(
        "No loopback device found. Run 'sumo devices' to see what is available and pass "
        "--system-device to choose one explicitly."
    )


def resolve_mic(name: str | None = None):
    _require_soundcard()
    if name:
        return sc.get_microphone(id=name, include_loopback=False)
    return sc.default_microphone()


# --------------------------------------------------------------------------- chunking


def _to_mono_float32(block: np.ndarray) -> np.ndarray:
    arr = np.asarray(block, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Good-enough linear resampling; avoids pulling in scipy for a rare fallback path."""
    if src_rate == dst_rate or audio.size == 0:
        return audio
    duration = audio.size / src_rate
    dst_len = int(round(duration * dst_rate))
    if dst_len <= 0:
        return np.zeros(0, dtype=np.float32)
    src_idx = np.linspace(0.0, audio.size - 1, dst_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(audio.size), audio).astype(np.float32)


class Chunker:
    """Accumulates audio and cuts it at natural pauses.

    Cutting on silence instead of on a fixed grid keeps words from being sliced in
    half, which is where Whisper makes most of its mistakes.
    """

    def __init__(
        self,
        min_chunk_s: float,
        max_chunk_s: float,
        silence_rms: float,
        rate: int = TARGET_RATE,
        silence_hold_s: float = 0.45,
    ) -> None:
        self.rate = rate
        self.min_samples = int(min_chunk_s * rate)
        self.max_samples = int(max_chunk_s * rate)
        self.silence_rms = silence_rms
        self.frame = int(0.02 * rate)  # 20 ms analysis frames
        # Measured in whole frames: a sample-count threshold is unreachable once
        # the tail is truncated to a frame boundary.
        self.silence_frames = max(1, int(round(silence_hold_s * rate / self.frame)))
        self._buf: list[np.ndarray] = []
        self._len = 0
        self._start_sample = 0
        self.last_rms = 0.0

    def push(self, audio: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Feed audio; return any completed chunks as (start_sample, samples)."""
        if audio.size:
            self._buf.append(audio)
            self._len += audio.size
            self.last_rms = float(np.sqrt(np.mean(np.square(audio))) or 0.0)

        done: list[tuple[int, np.ndarray]] = []
        while self._len >= self.min_samples:
            if self._len >= self.max_samples:
                done.append(self._cut(self.max_samples))
                continue
            merged = self._merged()
            if self._trailing_quiet_frames(merged) >= self.silence_frames:
                done.append(self._cut(self._len))
                continue
            break
        return done

    def flush(self) -> tuple[int, np.ndarray] | None:
        if self._len == 0:
            return None
        return self._cut(self._len)

    def has_voice(self, audio: np.ndarray) -> bool:
        if audio.size == 0:
            return False
        usable = audio[: audio.size - (audio.size % self.frame)] if audio.size >= self.frame else audio
        if usable.size == 0:
            return False
        frames = usable.reshape(-1, self.frame) if usable.size >= self.frame else usable[None, :]
        rms = np.sqrt(np.mean(np.square(frames), axis=1))
        # Require a bit of sustained energy, not just one loud click.
        return bool(np.count_nonzero(rms > self.silence_rms) >= 3)

    # -- internals

    def _merged(self) -> np.ndarray:
        if len(self._buf) > 1:
            self._buf = [np.concatenate(self._buf)]
        return self._buf[0]

    def _trailing_quiet_frames(self, audio: np.ndarray) -> int:
        """How many consecutive 20 ms frames at the end of the buffer are silent."""
        want = self.silence_frames * self.frame
        tail = audio[-want:] if audio.size >= want else audio
        usable = tail.size - (tail.size % self.frame)
        if usable < self.frame:
            return 0
        # Trim from the front: the most recent samples are the ones that matter.
        frames = tail[tail.size - usable :].reshape(-1, self.frame)
        rms = np.sqrt(np.mean(np.square(frames), axis=1))
        quiet = 0
        for value in rms[::-1]:
            if value <= self.silence_rms:
                quiet += 1
            else:
                break
        return quiet

    def _cut(self, n: int) -> tuple[int, np.ndarray]:
        merged = self._merged()
        head, tail = merged[:n], merged[n:]
        start = self._start_sample
        self._start_sample += head.size
        self._buf = [tail] if tail.size else []
        self._len = tail.size
        return start, head


# --------------------------------------------------------------------------- recorder


class TrackRecorder(threading.Thread):
    """Captures one device into chunks, in its own thread."""

    def __init__(
        self,
        device,
        source: str,
        speaker: str,
        on_chunk: Callable[[AudioChunk], None],
        min_chunk_s: float,
        max_chunk_s: float,
        silence_rms: float,
        wav_path: Path | None = None,
        session_t0: float | None = None,
    ) -> None:
        super().__init__(name=f"sumo-capture-{source}", daemon=True)
        self.device = device
        self.source = source
        self.speaker = speaker
        self.on_chunk = on_chunk
        self.wav_path = wav_path
        self.session_t0 = session_t0 if session_t0 is not None else time.monotonic()
        self.chunker = Chunker(min_chunk_s, max_chunk_s, silence_rms)
        self._stop_evt = threading.Event()
        self.offset_s = 0.0
        self.error: str | None = None
        self.started = threading.Event()
        self.level = 0.0
        self._wav: wave.Wave_write | None = None

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:  # noqa: C901 - device loop is naturally branchy
        rate = TARGET_RATE
        recorder_cm = None
        try:
            try:
                recorder_cm = self.device.recorder(samplerate=TARGET_RATE, blocksize=int(TARGET_RATE * BLOCK_S))
                recorder = recorder_cm.__enter__()
            except Exception:
                # Some drivers refuse 16 kHz; fall back to 48 kHz and resample.
                rate = 48000
                recorder_cm = self.device.recorder(samplerate=rate, blocksize=int(rate * BLOCK_S))
                recorder = recorder_cm.__enter__()

            if self.wav_path is not None:
                self.wav_path.parent.mkdir(parents=True, exist_ok=True)
                self._wav = wave.open(str(self.wav_path), "wb")
                self._wav.setnchannels(1)
                self._wav.setsampwidth(2)
                self._wav.setframerate(TARGET_RATE)

            first = True
            frames_per_read = int(rate * BLOCK_S)
            while not self._stop_evt.is_set():
                block = recorder.record(numframes=frames_per_read)
                if first:
                    self.offset_s = max(0.0, time.monotonic() - self.session_t0)
                    first = False
                    self.started.set()
                mono = _to_mono_float32(block)
                if rate != TARGET_RATE:
                    mono = _resample_linear(mono, rate, TARGET_RATE)
                self.level = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
                if self._wav is not None and mono.size:
                    self._wav.writeframes(np.clip(mono * 32767.0, -32768, 32767).astype(np.int16).tobytes())
                for start_sample, samples in self.chunker.push(mono):
                    self._emit(start_sample, samples)

            leftover = self.chunker.flush()
            if leftover is not None:
                self._emit(*leftover)
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[sumo] capture error on {self.source}: {self.error}", file=sys.stderr)
        finally:
            self.started.set()
            if self._wav is not None:
                try:
                    self._wav.close()
                except Exception:
                    pass
            if recorder_cm is not None:
                try:
                    recorder_cm.__exit__(None, None, None)
                except Exception:
                    pass

    def _emit(self, start_sample: int, samples: np.ndarray) -> None:
        if not self.chunker.has_voice(samples):
            return  # pure silence or room tone: nothing to transcribe
        start_s = self.offset_s + start_sample / TARGET_RATE
        end_s = start_s + samples.size / TARGET_RATE
        self.on_chunk(
            AudioChunk(
                source=self.source,
                speaker=self.speaker,
                start_s=start_s,
                end_s=end_s,
                samples=samples,
            )
        )


@dataclass
class CaptureRig:
    """Both tracks, started together on a shared clock."""

    tracks: list[TrackRecorder] = field(default_factory=list)
    t0: float = 0.0

    def start(self) -> None:
        for track in self.tracks:
            track.start()
        for track in self.tracks:
            track.started.wait(timeout=5.0)

    def stop(self) -> None:
        for track in self.tracks:
            track.stop()
        for track in self.tracks:
            track.join(timeout=15.0)

    @property
    def errors(self) -> list[str]:
        return [t.error for t in self.tracks if t.error]

    @property
    def levels(self) -> dict[str, float]:
        return {t.source: round(t.level, 5) for t in self.tracks}


def build_rig(
    on_chunk: Callable[[AudioChunk], None],
    *,
    them_label: str,
    me_label: str,
    min_chunk_s: float,
    max_chunk_s: float,
    silence_rms: float,
    capture_system: bool = True,
    capture_mic: bool = True,
    system_device: str | None = None,
    mic_device: str | None = None,
    audio_dir: Path | None = None,
) -> CaptureRig:
    """Open the devices and return a rig ready to start."""
    _require_soundcard()
    t0 = time.monotonic()
    rig = CaptureRig(t0=t0)
    problems: list[str] = []

    if capture_system:
        try:
            dev = resolve_loopback(system_device)
            rig.tracks.append(
                TrackRecorder(
                    dev,
                    "system",
                    them_label,
                    on_chunk,
                    min_chunk_s,
                    max_chunk_s,
                    silence_rms,
                    wav_path=(audio_dir / "system.wav") if audio_dir else None,
                    session_t0=t0,
                )
            )
        except Exception as exc:
            problems.append(f"system audio: {exc}")

    if capture_mic:
        try:
            dev = resolve_mic(mic_device)
            rig.tracks.append(
                TrackRecorder(
                    dev,
                    "mic",
                    me_label,
                    on_chunk,
                    min_chunk_s,
                    max_chunk_s,
                    silence_rms,
                    wav_path=(audio_dir / "mic.wav") if audio_dir else None,
                    session_t0=t0,
                )
            )
        except Exception as exc:
            problems.append(f"microphone: {exc}")

    if not rig.tracks:
        raise AudioUnavailable("Could not open any capture device. " + "; ".join(problems))
    return rig
