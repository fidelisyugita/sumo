"""Recording sessions and post-processing.

A session captures two audio tracks, transcribes them in the background while the
meeting is still running, and writes utterances to the database as they are
recognized - so a long meeting is nearly finished processing by the time it ends.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from . import db, llm, search
from .audio import AudioChunk, AudioUnavailable, build_rig
from .config import settings
from .detect import suggest_title
from .stt import get_transcriber

_STOP = object()


def make_uid(when: datetime | None = None) -> str:
    stamp = (when or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return stamp


class RecordingSession:
    """One meeting being recorded."""

    def __init__(
        self,
        title: str | None = None,
        app: str | None = None,
        capture_system: bool = True,
        capture_mic: bool = True,
        system_device: str | None = None,
        mic_device: str | None = None,
        auto_summarize: bool = True,
    ) -> None:
        settings.ensure_dirs()
        detected_title, detected_app = suggest_title()
        self.title = title or detected_title
        self.app = app or detected_app
        self.auto_summarize = auto_summarize

        self.uid = make_uid()
        self.meeting_id = db.create_meeting(self.uid, self.title, self.app)
        self.audio_dir = settings.audio_dir / self.uid if settings.keep_audio else None

        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._transcribe_loop, name="sumo-stt", daemon=True)
        self._transcriber = get_transcriber()
        self._started_at = time.monotonic()
        self._stopped_at: float | None = None
        self._stopping = threading.Event()
        self._finished = threading.Event()
        self.segments_written = 0
        self.last_error: str | None = None

        self.rig = build_rig(
            self._queue.put,
            them_label=settings.them_label,
            me_label=settings.me_label,
            min_chunk_s=settings.min_chunk_s,
            max_chunk_s=settings.max_chunk_s,
            silence_rms=settings.silence_rms,
            capture_system=capture_system,
            capture_mic=capture_mic,
            system_device=system_device,
            mic_device=mic_device,
            audio_dir=self.audio_dir,
        )

    # -- lifecycle

    def start(self) -> None:
        self._worker.start()
        self.rig.start()

    def stop(self, wait: bool = True) -> int:
        """Stop capture, then finalize.

        Finalization always runs on its own thread so that the transcription queue
        is fully drained before anything summarizes it - a non-blocking stop still
        gets a complete transcript, it just does not wait around for it.
        """
        if self._stopping.is_set():
            return self.meeting_id
        self._stopping.set()
        self._stopped_at = time.monotonic()

        self.rig.stop()  # flushes trailing audio into the queue
        self._queue.put(_STOP)

        finalizer = threading.Thread(target=self._finalize, name="sumo-finalize", daemon=True)
        finalizer.start()
        if wait:
            finalizer.join(timeout=3600)
        return self.meeting_id

    def _finalize(self) -> None:
        self._worker.join(timeout=3600)  # every queued chunk has now been written

        duration = (self._stopped_at or time.monotonic()) - self._started_at
        db.finish_meeting(self.meeting_id, duration, status="processing")
        lang = db.dominant_language(self.meeting_id)
        if lang:
            db.update_meeting(self.meeting_id, language=lang)

        try:
            post_process(self.meeting_id, summarize=self.auto_summarize)
        except Exception as exc:  # pragma: no cover - defensive
            db.set_status(self.meeting_id, "ready", f"Post-processing failed: {exc}")
        finally:
            self._finished.set()

    def wait_until_done(self, timeout: float | None = None) -> bool:
        return self._finished.wait(timeout)

    # -- workers

    def _transcribe_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                break
            chunk: AudioChunk = item
            try:
                utterances = self._transcriber.transcribe(chunk.samples, settings.language)
                rows = [
                    {
                        "start_s": chunk.start_s + u.start_s,
                        "end_s": chunk.start_s + u.end_s,
                        "source": chunk.source,
                        "speaker": chunk.speaker,
                        "text": u.text,
                        "lang": u.lang,
                    }
                    for u in utterances
                ]
                self.segments_written += db.add_segments(self.meeting_id, rows)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                self._queue.task_done()

    # -- status

    @property
    def elapsed_s(self) -> float:
        end = self._stopped_at if self._stopped_at is not None else time.monotonic()
        return end - self._started_at

    def status(self) -> dict[str, Any]:
        return {
            "recording": not self._stopping.is_set(),
            "meeting_id": self.meeting_id,
            "uid": self.uid,
            "title": self.title,
            "app": self.app,
            "elapsed_s": round(self.elapsed_s, 1),
            "segments": self.segments_written,
            "queued_chunks": self._queue.qsize(),
            "levels": self.rig.levels,
            "tracks": [t.source for t in self.rig.tracks],
            "capture_errors": self.rig.errors,
            "last_error": self.last_error,
        }


# --------------------------------------------------------------------------- post-processing


def post_process(meeting_id: int, summarize: bool = True) -> dict[str, Any]:
    """Index for search, then summarize. Safe to re-run."""
    result: dict[str, Any] = {"meeting_id": meeting_id, "indexed": 0, "summarized": False}
    try:
        result["indexed"] = search.index_meeting(meeting_id)
    except Exception as exc:
        result["index_error"] = f"{type(exc).__name__}: {exc}"

    if db.segment_count(meeting_id) == 0:
        db.set_status(
            meeting_id,
            "empty",
            "No speech was recognized. Check that the right capture devices were used "
            "('sumo devices') and that audio was actually playing.",
        )
        return result

    if not summarize:
        db.set_status(meeting_id, "ready")
        return result

    try:
        summarize_meeting(meeting_id)
        result["summarized"] = True
        db.set_status(meeting_id, "ready")
    except Exception as exc:
        # The transcript is the valuable part and it is already saved; a failed
        # summary must not lose it.
        db.set_status(meeting_id, "ready", f"Summary failed: {type(exc).__name__}: {exc}")
        result["summary_error"] = f"{type(exc).__name__}: {exc}"
    return result


def summarize_meeting(meeting_id: int, force: bool = False) -> dict[str, Any]:
    """Generate (or regenerate) the structured summary for a meeting."""
    existing = db.get_document(meeting_id, "summary", "source")
    if existing and not force:
        import json

        return json.loads(existing["data"]) if existing["data"] else {}

    meeting = db.get_meeting(meeting_id)
    if meeting is None:
        raise ValueError(f"No meeting {meeting_id}")

    transcript = search.meeting_transcript(meeting_id)
    if not transcript.strip():
        raise ValueError("Nothing to summarize: the transcript is empty")

    data = llm.summarize(
        transcript,
        meta={
            "date": meeting["started_at"],
            "app": meeting["app"],
            "duration": f"{(meeting['duration_s'] or 0) / 60:.0f} min",
            "recorded_title": meeting["title"],
        },
    )
    markdown = llm.summary_markdown(data)
    db.put_document(meeting_id, "summary", "source", markdown, data=data, model=llm.backend_name())
    db.replace_action_items(meeting_id, data.get("action_items") or [])

    updates: dict[str, Any] = {}
    # Only fill a language nothing has decided yet. Whisper tags every segment as
    # it transcribes and finalization takes the dominant one across all of them;
    # the model sees one condensed transcript and guesses from that, which on a
    # 694-segment English meeting came back "pt". The detector is the better source.
    if data.get("language") and not meeting["language"]:
        updates["language"] = data["language"]
    # Replace a placeholder title with the one Claude derived from the content.
    if data.get("title") and meeting["title"] in {"Meeting", "", None}:
        updates["title"] = data["title"]
    if updates:
        db.update_meeting(meeting_id, **updates)
    return data


def translate_meeting(meeting_id: int, target_lang: str, kind: str = "summary") -> str:
    """Translate the summary or the full transcript; cached per language."""
    cached = db.get_document(meeting_id, kind, target_lang)
    if cached and cached["content"]:
        return cached["content"]

    meeting = db.get_meeting(meeting_id)
    if meeting is None:
        raise ValueError(f"No meeting {meeting_id}")

    if kind == "summary":
        source = db.get_document(meeting_id, "summary", "source")
        if not source:
            summarize_meeting(meeting_id)
            source = db.get_document(meeting_id, "summary", "source")
        text = source["content"] if source else ""
    elif kind == "transcript":
        text = search.meeting_transcript(meeting_id)
    else:
        raise ValueError(f"Cannot translate '{kind}'; expected 'summary' or 'transcript'")

    if not text.strip():
        raise ValueError(f"Nothing to translate for {kind}")

    translated = llm.translate(text, target_lang, source_lang=meeting["language"])
    db.put_document(meeting_id, kind, target_lang, translated, model=llm.backend_name())
    return translated


def ask(question: str, meeting_id: int | None = None, limit: int = 12, history=None) -> dict[str, Any]:
    """Retrieve relevant transcript excerpts and answer from them."""
    hits = search.search(question, meeting_id=meeting_id, limit=limit)
    if not hits:
        scope = "this meeting" if meeting_id else "your meetings"
        return {
            "answer": f"I found nothing in {scope} matching that. "
            "Try different words, or check that the meeting finished processing.",
            "citations": [],
        }
    excerpts = search.excerpts_for(hits)
    answer = llm.ask(question, excerpts, history=history)
    return {"answer": answer, "citations": [h.as_dict() for h in hits]}


# --------------------------------------------------------------------------- import


def import_audio(path: Path, title: str | None = None, speaker: str | None = None) -> int:
    """Transcribe an existing audio file into a meeting (single track)."""
    import numpy as np
    import wave

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    settings.ensure_dirs()
    uid = make_uid()
    meeting_id = db.create_meeting(uid, title or path.stem, "import")

    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        if width != 2:
            raise ValueError(
                f"{path.name}: only 16-bit PCM WAV is supported directly. "
                "Convert it first, e.g. ffmpeg -i input.m4a -ar 16000 -ac 1 out.wav"
            )
        raw = wav.readframes(wav.getnframes())

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        from .audio import _resample_linear

        audio = _resample_linear(audio, rate, 16000)

    transcriber = get_transcriber()
    window = 16000 * 30
    rows = []
    for offset in range(0, audio.size, window):
        part = audio[offset : offset + window]
        base = offset / 16000.0
        for utt in transcriber.transcribe(part, settings.language):
            rows.append(
                {
                    "start_s": base + utt.start_s,
                    "end_s": base + utt.end_s,
                    "source": "import",
                    "speaker": speaker or "Speaker",
                    "text": utt.text,
                    "lang": utt.lang,
                }
            )
    db.add_segments(meeting_id, rows)
    db.finish_meeting(meeting_id, audio.size / 16000.0, status="processing")
    # Not gated on llm.available(): that probes without waking anything, and an
    # on-demand NPU is idle almost all the time, so the gate would skip the
    # summary on nearly every import. summarize_meeting() starts the runtime it
    # needs, and post_process already keeps the transcript if it fails.
    post_process(meeting_id)
    return meeting_id


# --------------------------------------------------------------------------- daemon state


class Recorder:
    """Process-wide holder for the one active session."""

    def __init__(self) -> None:
        self.session: RecordingSession | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.session is not None and not self.session._stopping.is_set()

    def start(self, **kwargs) -> dict[str, Any]:
        with self._lock:
            if self.active:
                raise RuntimeError("Already recording. Stop the current meeting first.")
            try:
                session = RecordingSession(**kwargs)
            except AudioUnavailable as exc:
                raise RuntimeError(str(exc)) from exc
            session.start()
            self.session = session
            return session.status()

    def stop(self, wait: bool = False) -> dict[str, Any]:
        """Stop the recording.

        ``wait`` blocks until the transcript is written. The HTTP handler leaves
        it False so the request returns at once, but anything that is about to
        end the process must pass True: finalization drains the transcription
        queue on a daemon thread, which the interpreter kills on its way out,
        taking an unwritten transcript with it.
        """
        with self._lock:
            session = self.session
            if session is None:
                raise RuntimeError("Not recording.")
            meeting_id = session.stop(wait=wait)
            self.session = None
        return {
            "meeting_id": meeting_id,
            "uid": session.uid,
            "status": "done" if wait else "processing",
        }

    def status(self) -> dict[str, Any]:
        session = self.session
        if session is None:
            return {"recording": False}
        return session.status()


recorder = Recorder()
