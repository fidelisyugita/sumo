"""Local HTTP API + web UI.

Binds to 127.0.0.1 by default: the daemon, your browser and the MCP server all
talk to each other on the loopback interface, and nothing is exposed to the
network.

Endpoints that can take a while (summarize, translate, ask) are defined as plain
`def` handlers so FastAPI runs them in its threadpool and the event loop stays
responsive while Whisper or Claude is working.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import audio, db, detect, llm, pipeline, search
from .config import settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# --------------------------------------------------------------------------- models


class StartBody(BaseModel):
    title: str | None = None
    app: str | None = None
    system: bool = True
    mic: bool = True
    system_device: str | None = None
    mic_device: str | None = None


class AskBody(BaseModel):
    question: str
    meeting: str | None = None
    limit: int = 12
    history: list[dict] | None = None


class TranslateBody(BaseModel):
    lang: str
    kind: str = "summary"


class SummarizeBody(BaseModel):
    force: bool = False


class PatchBody(BaseModel):
    title: str | None = None
    notes: str | None = None


class ActionBody(BaseModel):
    done: bool


# --------------------------------------------------------------------------- watcher


class AutoRecorder(threading.Thread):
    """Starts/stops recording as meeting windows come and go."""

    def __init__(self, poll_s: float = 6.0, grace_s: float = 45.0) -> None:
        super().__init__(name="sumo-autorecord", daemon=True)
        self.poll_s = poll_s
        self.grace_s = grace_s
        self._stop = threading.Event()
        self.last_signal: dict | None = None

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        gone_since: float | None = None
        while not self._stop.wait(self.poll_s):
            try:
                signal = detect.detect()
                self.last_signal = signal.as_dict() if signal else None
                if signal and not pipeline.recorder.active:
                    print(f"[sumo] meeting detected ({signal.app}): starting recording")
                    pipeline.recorder.start(title=signal.title, app=signal.app)
                    gone_since = None
                elif signal:
                    gone_since = None
                elif pipeline.recorder.active:
                    # Wait out the grace period: window titles flicker during
                    # screen shares and reconnects.
                    if gone_since is None:
                        gone_since = time.monotonic()
                    elif time.monotonic() - gone_since >= self.grace_s:
                        print("[sumo] meeting window gone: stopping recording")
                        pipeline.recorder.stop()
                        gone_since = None
            except Exception as exc:  # pragma: no cover - keep the watcher alive
                print(f"[sumo] auto-record error: {exc}")


watcher: AutoRecorder | None = None

# Set by serve(); /api/shutdown flips its should_exit to stop the daemon.
_server: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global watcher
    settings.ensure_dirs()
    db.connect()
    if settings.auto_record:
        watcher = AutoRecorder()
        watcher.start()
    yield
    if watcher:
        watcher.stop()
    if pipeline.recorder.active:
        # wait=True: finalization runs on a daemon thread, so returning early
        # here would let the interpreter exit mid-transcription.
        print("[sumo] finishing the recording in progress before shutting down...")
        pipeline.recorder.stop(wait=True)


app = FastAPI(title="sumo", version="0.1.0", lifespan=lifespan)


# --------------------------------------------------------------------------- helpers


def _meeting_or_404(ref: str):
    row = db.get_meeting(ref)
    if row is None:
        raise HTTPException(404, f"No meeting '{ref}'")
    return row


def _summary_payload(meeting_id: int, lang: str = "source") -> dict[str, Any]:
    doc = db.get_document(meeting_id, "summary", lang)
    if doc is None:
        return {}
    return {
        "lang": lang,
        "markdown": doc["content"],
        "data": json.loads(doc["data"]) if doc["data"] else None,
        "model": doc["model"],
        "created_at": doc["created_at"],
    }


# --------------------------------------------------------------------------- routes


@app.get("/api/ping")
def ping() -> dict[str, Any]:
    """Is the daemon alive? Nothing else.

    Liveness checks used to call /api/status, which probes every LLM backend
    and can take tens of seconds. A 1.5s check against it reported a busy
    daemon as a dead one, so `sumo stop` refused to stop a daemon that was
    running and `sumo app` would try to bind a port already in use. This
    route touches nothing slow and answers immediately. The recording flag
    rides along because it is an in-memory read, and `sumo stop` needs it to
    know whether shutting down would cut a recording short.
    """
    return {"ok": True, "recording": bool(pipeline.recorder.status().get("recording"))}


@app.get("/api/status")
def status() -> dict[str, Any]:
    if watcher is not None:
        detected = watcher.last_signal
    else:
        signal = detect.detect()
        detected = signal.as_dict() if signal else None
    # One cached sweep, not two live ones: describe_all() and available()
    # each re-probed every backend, and this route is polled every few seconds.
    backends = llm.status_snapshot()
    return {
        "recording": pipeline.recorder.status(),
        "detected": detected,
        "auto_record": settings.auto_record,
        "llm": backends,
        "claude": {"available": backends["available"], "model": backends["active"]},
        "whisper": {"model": settings.whisper_model, "device": settings.whisper_device},
        "home": str(settings.home),
    }


@app.post("/api/shutdown")
def shutdown() -> dict[str, Any]:
    """Ask the daemon to exit.

    There is no console to Ctrl+C when sumo is started from the Start Menu, so
    this is how `sumo stop` reaches it. Shutdown is graceful: uvicorn finishes
    in-flight requests and runs the lifespan teardown, which waits for any
    recording to finish transcribing.
    """
    if _server is None:
        raise HTTPException(501, "This daemon was not started by sumo serve.")
    recording = pipeline.recorder.active
    _server.should_exit = True
    return {"stopping": True, "finishing_recording": recording}


@app.get("/api/devices")
def devices() -> dict[str, Any]:
    try:
        return audio.list_devices()
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.post("/api/record/start")
def record_start(body: StartBody) -> dict[str, Any]:
    try:
        return pipeline.recorder.start(
            title=body.title,
            app=body.app,
            capture_system=body.system,
            capture_mic=body.mic,
            system_device=body.system_device,
            mic_device=body.mic_device,
        )
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/record/stop")
def record_stop() -> dict[str, Any]:
    try:
        return pipeline.recorder.stop()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/meetings")
def meetings(limit: int = 50, offset: int = 0, q: str | None = None) -> dict[str, Any]:
    rows = db.list_meetings(limit=limit, offset=offset, query=q)
    out = []
    for row in rows:
        item = dict(row)
        item["segments"] = db.segment_count(int(row["id"]))
        item["has_summary"] = db.get_document(int(row["id"]), "summary", "source") is not None
        out.append(item)
    return {"meetings": out}


@app.get("/api/meetings/{ref}")
def meeting_detail(ref: str, lang: str = "source") -> dict[str, Any]:
    row = _meeting_or_404(ref)
    mid = int(row["id"])
    return {
        "meeting": dict(row),
        "summary": _summary_payload(mid, lang),
        "available_languages": sorted(
            {d["lang"] for d in db.list_documents(mid) if d["kind"] == "summary"}
        ),
        "actions": [dict(a) for a in db.get_action_items(mid)],
        "segments": db.segment_count(mid),
        "documents": [dict(d) for d in db.list_documents(mid)],
    }


@app.get("/api/meetings/{ref}/transcript")
def transcript(ref: str, lang: str = "source", format: str = "json") -> Any:
    row = _meeting_or_404(ref)
    mid = int(row["id"])
    if lang != "source":
        doc = db.get_document(mid, "transcript", lang)
        if doc is None:
            raise HTTPException(
                404, f"No {lang} translation yet. POST /api/meetings/{ref}/translate first."
            )
        return PlainTextResponse(doc["content"])
    if format == "text":
        return PlainTextResponse(search.meeting_transcript(mid))
    return {
        "segments": [
            {
                "id": int(s["id"]),
                "start_s": s["start_s"],
                "end_s": s["end_s"],
                "timestamp": search.format_ts(s["start_s"]),
                "speaker": s["speaker"],
                "source": s["source"],
                "text": s["text"],
                "lang": s["lang"],
            }
            for s in db.get_segments(mid)
        ]
    }


@app.post("/api/meetings/{ref}/summarize")
def summarize(ref: str, body: SummarizeBody) -> dict[str, Any]:
    row = _meeting_or_404(ref)
    try:
        data = pipeline.summarize_meeting(int(row["id"]), force=body.force)
    except llm.LLMUnavailable as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")
    return {"summary": _summary_payload(int(row["id"])), "data": data}


@app.post("/api/meetings/{ref}/translate")
def translate(ref: str, body: TranslateBody) -> dict[str, Any]:
    row = _meeting_or_404(ref)
    try:
        content = pipeline.translate_meeting(int(row["id"]), body.lang, kind=body.kind)
    except llm.LLMUnavailable as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")
    return {"lang": body.lang, "kind": body.kind, "content": content}


@app.patch("/api/meetings/{ref}")
def patch_meeting(ref: str, body: PatchBody) -> dict[str, Any]:
    row = _meeting_or_404(ref)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    db.update_meeting(int(row["id"]), **fields)
    return dict(db.get_meeting(int(row["id"])))


@app.delete("/api/meetings/{ref}")
def delete_meeting(ref: str) -> dict[str, Any]:
    row = _meeting_or_404(ref)
    db.delete_meeting(int(row["id"]))
    folder = settings.audio_dir / row["uid"]
    if folder.exists():
        for file in folder.glob("*"):
            file.unlink(missing_ok=True)
        folder.rmdir()
    return {"deleted": row["uid"]}


@app.post("/api/meetings/{ref}/reindex")
def reindex(ref: str) -> dict[str, Any]:
    row = _meeting_or_404(ref)
    return {"indexed": search.index_meeting(int(row["id"]))}


@app.get("/api/search")
def search_api(q: str, meeting: str | None = None, limit: int = 20) -> dict[str, Any]:
    mid = None
    if meeting:
        mid = int(_meeting_or_404(meeting)["id"])
    return {"hits": [h.as_dict() for h in search.search(q, meeting_id=mid, limit=limit)]}


@app.post("/api/ask")
def ask(body: AskBody) -> dict[str, Any]:
    mid = None
    if body.meeting:
        mid = int(_meeting_or_404(body.meeting)["id"])
    try:
        return pipeline.ask(body.question, meeting_id=mid, limit=body.limit, history=body.history)
    except llm.LLMUnavailable as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@app.get("/api/actions")
def actions(open_only: bool = False) -> dict[str, Any]:
    return {"actions": [dict(a) for a in db.get_action_items(only_open=open_only)]}


@app.post("/api/actions/{item_id}")
def set_action(item_id: int, body: ActionBody) -> dict[str, Any]:
    db.set_action_done(item_id, body.done)
    return {"id": item_id, "done": body.done}


@app.get("/api/audio/{uid}/{track}")
def audio_file(uid: str, track: str) -> Any:
    if track not in {"system", "mic"}:
        raise HTTPException(404, "Unknown track")
    path = settings.audio_dir / uid / f"{track}.wav"
    if not path.exists():
        raise HTTPException(404, "No audio stored for this meeting")
    return FileResponse(path, media_type="audio/wav")


# --------------------------------------------------------------------------- static


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
else:  # pragma: no cover

    @app.get("/")
    def missing_ui() -> JSONResponse:
        return JSONResponse({"error": f"web assets not found at {WEB_DIR}"}, status_code=500)


def _redirect_output_if_headless() -> Path | None:
    """Give uvicorn somewhere to log when there is no console.

    Under pythonw.exe - which is how a Start Menu shortcut launches us, so that
    no console window appears - sys.stdout and sys.stderr are None. uvicorn's
    logging handler writes to stderr on startup, which then raises and kills the
    process with exit code 1 before it ever binds the port, invisibly. Pointing
    both at a log file keeps the windowless launch working and leaves something
    to read when it does not.
    """
    if sys.stderr is not None and sys.stdout is not None:
        return None
    settings.ensure_dirs()
    log_path = settings.home / "serve.log"
    stream = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
    sys.stdout = stream
    sys.stderr = stream
    return log_path


def serve(host: str | None = None, port: int | None = None, reload: bool = False) -> None:
    global _server
    import uvicorn

    _redirect_output_if_headless()

    if reload:
        # The reloader runs the app in a child process, which this one cannot
        # reach to shut down; `sumo stop` is not available in that mode.
        uvicorn.run(
            "sumo.server:app",
            host=host or settings.host,
            port=port or settings.port,
            reload=True,
            log_level="info",
        )
        return

    # Built by hand rather than via uvicorn.run() so /api/shutdown has a server
    # object to stop.
    config = uvicorn.Config(
        app,
        host=host or settings.host,
        port=port or settings.port,
        log_level="info",
    )
    _server = uvicorn.Server(config)
    _server.run()
