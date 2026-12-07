"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from . import db, llm, pipeline, search
from .config import settings


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds or 0)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def _resolve(ref: str):
    # 'last' and 'current' are resolved by db.get_meeting, so the CLI and the
    # MCP tools accept exactly the same references.
    row = db.get_meeting(ref)
    if row is None:
        print(f"No meeting matching '{ref}'. Run 'sumo list' to see what you have.", file=sys.stderr)
        raise SystemExit(1)
    return row


# --------------------------------------------------------------------------- commands


def cmd_devices(args) -> None:
    from . import audio

    try:
        devices = audio.list_devices()
    except Exception as exc:
        print(f"Could not enumerate audio devices: {exc}", file=sys.stderr)
        raise SystemExit(1)

    for kind, label in (
        ("loopback", "System audio (what the other participants sound like)"),
        ("mic", "Microphones (you)"),
        ("speaker", "Output devices"),
    ):
        print(f"\n{label}:")
        items = devices.get(kind, [])
        if not items:
            print("  (none found)")
        for dev in items:
            mark = " [default]" if dev["default"] else ""
            print(f"  - {dev['name']}{mark}")
    print("\nPass a name with --system-device / --mic-device to override the defaults.")


def cmd_record(args) -> None:
    settings.ensure_dirs()
    try:
        session = pipeline.RecordingSession(
            title=args.title,
            capture_system=not args.no_system,
            capture_mic=not args.no_mic,
            system_device=args.system_device,
            mic_device=args.mic_device,
            auto_summarize=not args.no_summary and llm.available(),
        )
    except Exception as exc:
        print(f"Could not start recording: {exc}", file=sys.stderr)
        raise SystemExit(1)

    session.start()
    tracks = ", ".join(t.source for t in session.rig.tracks)
    print(f"Recording '{session.title}' [{session.uid}] - tracks: {tracks}")
    for err in session.rig.errors:
        print(f"  warning: {err}", file=sys.stderr)
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            st = session.status()
            levels = " ".join(f"{k}:{'#' * min(20, int(v * 400)):<20}" for k, v in st["levels"].items())
            sys.stdout.write(
                f"\r  {_fmt_duration(st['elapsed_s'])}  lines:{st['segments']:<5} "
                f"queue:{st['queued_chunks']:<3} {levels}"
            )
            sys.stdout.flush()
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nStopping - finishing transcription...")

    session.stop(wait=True)
    row = db.get_meeting(session.meeting_id)
    print(f"Saved {db.segment_count(session.meeting_id)} lines to meeting {session.uid}")
    if row and row["error"]:
        print(f"Note: {row['error']}")
    doc = db.get_document(session.meeting_id, "summary", "source")
    if doc:
        print("\n" + doc["content"])
    else:
        print(f"\nRun 'sumo summarize {session.uid}' when you want notes.")


def _start_npu() -> None:
    """Bring up the NPU runtime before serving - only if asked to.

    By default sumo does not, because serving costs ~9 GB of RAM from the moment
    it starts until the moment it stops, and a daemon is up all day while the
    model is wanted for minutes of it. The first summary starts it instead, and
    the idle timer stops it again. Set SUMO_FLM_EAGER=1 to pay the RAM all day
    and never wait for the wake.

    Reported rather than enforced: sumo falls back to the next local server, so
    a missing NPU should cost you speed, not a working daemon.
    """
    from . import flm

    if not settings.flm_model:
        return
    if not settings.flm_eager:
        if sys.stdout is not None:
            print(
                f"NPU runtime on demand: {settings.flm_model} starts with the first "
                f"summary and stops after {settings.flm_idle_s:.0f}s idle."
            )
        return
    result = flm.autostart()
    if sys.stdout is None:
        return
    if result.get("started"):
        print(f"NPU runtime started: {settings.flm_model} on {settings.flm_base_url}")
    elif result.get("reason") != "already running":
        print(f"NPU runtime not started ({result.get('reason')}); using the next local backend.")


def _stop_npu() -> None:
    """Release the NPU runtime, but only the one sumo started itself."""
    from . import flm

    if flm.stop_if_ours():
        print(f"NPU runtime stopped ({settings.flm_model}).")


def cmd_serve(args) -> None:
    from .server import serve

    host = args.host or settings.host
    port = args.port or settings.port
    _start_npu()
    print(f"sumo is running at http://{host}:{port}")
    if settings.auto_record:
        print("Auto-record is ON: recording will start when a meeting window appears.")
    serve(host=host, port=port, reload=args.reload)


def _daemon_is_up(base_url: str, timeout: float = 1.5) -> bool:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base_url}/api/ping", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def cmd_app(args) -> None:
    """Open the web UI, starting the daemon first if it is not already up.

    This is what the Start Menu shortcut runs. It is deliberately idempotent:
    double-clicking it twice opens a second tab rather than failing on a port
    that is already bound.
    """
    import threading
    import webbrowser

    base_url = settings.base_url
    if _daemon_is_up(base_url):
        webbrowser.open(base_url)
        return

    from .server import serve

    # Open the browser once the port answers, then hand this thread to uvicorn.
    def _open_when_ready() -> None:
        for _ in range(60):
            if _daemon_is_up(base_url, timeout=0.5):
                webbrowser.open(base_url)
                return
            time.sleep(0.5)

    threading.Thread(target=_open_when_ready, daemon=True).start()
    _start_npu()
    if sys.stdout is not None:
        print(f"sumo is running at {base_url}")
    serve()


def cmd_stop(args) -> None:
    """Shut the background daemon down.

    The web UI's Quit button is the usual way; this is the same thing from a
    terminal, and the way out if the browser is closed.
    """
    import urllib.error
    import urllib.request

    base_url = settings.base_url
    if not _daemon_is_up(base_url):
        print(f"sumo is not running (nothing is listening at {base_url}).")
        # The daemon can be gone while the NPU runtime it started is still
        # holding a model in memory; stopping sumo should still release it.
        _stop_npu()
        return

    # /api/ping, not /api/status: the latter probes every LLM backend and can
    # outlast any sane timeout, which would drop us to recording=False and
    # shut down a live recording without the warning below.
    try:
        with urllib.request.urlopen(f"{base_url}/api/ping", timeout=5) as resp:
            recording = json.loads(resp.read().decode()).get("recording")
    except (urllib.error.URLError, OSError, ValueError):
        recording = False

    if recording and not args.force:
        print(
            "A recording is in progress, so sumo was left running.\n"
            "Stop it first (the Record button, or 'sumo record-stop'), or use\n"
            "'sumo stop --force' to end the recording and shut down.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    req = urllib.request.Request(f"{base_url}/api/shutdown", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode() or "{}")
    except urllib.error.URLError as exc:
        print(f"Could not reach the sumo daemon: {exc}", file=sys.stderr)
        raise SystemExit(1)

    if body.get("finishing_recording"):
        print("Finishing the recording and writing its transcript...")

    for _ in range(120):
        if not _daemon_is_up(base_url, timeout=0.5):
            _stop_npu()
            print("sumo stopped.")
            return
        time.sleep(0.5)
    print(
        "sumo is taking a long time to stop - it may still be transcribing.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def cmd_record_stop(args) -> None:
    """Stop the recording the daemon is making, leaving it running."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(f"{settings.base_url}/api/record/stop", data=b"{}",
                                 method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        print(exc.read().decode() or str(exc), file=sys.stderr)
        raise SystemExit(1)
    except urllib.error.URLError as exc:
        print(f"The sumo daemon is not reachable at {settings.base_url} ({exc}).", file=sys.stderr)
        raise SystemExit(1)
    print(f"Stopped {body.get('uid')} - transcribing in the background.")


def cmd_install(args) -> None:
    """Put sumo in the Start Menu.

    The shortcut targets pythonw.exe, which is signed by the Python Software
    Foundation. pip's generated sumo.exe is unsigned and unique per machine, so
    Windows Smart App Control blocks it on sight - a shortcut to the signed
    interpreter is the way to get a double-clickable sumo without code signing.
    """
    if platform.system() != "Windows":
        print(
            "sumo install currently only creates Windows Start Menu entries.\n"
            f"On this platform, run: {sys.executable} -m sumo app",
            file=sys.stderr,
        )
        raise SystemExit(1)

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    target = pythonw if pythonw.exists() else Path(sys.executable)

    programs = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    # One entry only. Quitting is the web UI's Quit button, or `sumo stop`.
    entries = [
        (programs / "sumo.lnk", "-m sumo app", "Record and review meetings with sumo"),
    ]
    if args.desktop:
        entries.append((Path.home() / "Desktop" / "sumo.lnk", "-m sumo app", "Record and review meetings with sumo"))

    ps = []
    for lnk, arguments, description in entries:
        ps.append(
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
            "$s.TargetPath = '{target}';"
            "$s.Arguments = '{arguments}';"
            "$s.WorkingDirectory = '{cwd}';"
            "$s.Description = '{description}';"
            "$s.IconLocation = '{icon}';"
            "$s.Save()".format(
                lnk=lnk,
                target=target,
                arguments=arguments,
                description=description,
                cwd=Path(__file__).resolve().parent.parent,
                icon=f"{Path(sys.executable).parent / 'python.exe'},0",
            )
        )
    locations = [lnk for lnk, _, _ in entries]

    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", "; ".join(ps)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"Could not create the shortcut: {proc.stderr.strip()}", file=sys.stderr)
        raise SystemExit(1)

    for lnk in locations:
        print(f"created {lnk}")

    shim, on_path = _install_path_shim()
    print(f"created {shim}")
    if not on_path:
        print(f"added {shim.parent} to your PATH - open a new terminal to pick it up")

    print("\nSearch the Start Menu for 'sumo', or run 'sumo app'.")
    if target.name != "pythonw.exe":
        print("Note: pythonw.exe was not found, so a console window will appear.", file=sys.stderr)


def _install_path_shim() -> tuple[Path, bool]:
    """Put a `sumo` command on PATH.

    A .cmd rather than pip's sumo.exe, for the same reason the shortcut targets
    pythonw.exe: cmd.exe is signed, so Smart App Control runs it.
    """
    bin_dir = Path.home() / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "sumo.cmd"
    python = Path(sys.executable)
    shim.write_text(
        "@echo off\r\n"
        "rem Generated by `sumo install`. A .cmd, not an .exe: Windows Smart App\r\n"
        "rem Control blocks pip's generated sumo.exe, but cmd.exe itself is signed.\r\n"
        f'"{python}" -m sumo %*\r\n',
        encoding="utf-8",
    )

    on_path = any(
        Path(part.strip('"')) == bin_dir for part in os.environ.get("PATH", "").split(os.pathsep) if part
    )
    if not on_path:
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "$p = [Environment]::GetEnvironmentVariable('Path','User');"
                f"if (($p -split ';') -notcontains '{bin_dir}') {{"
                f"[Environment]::SetEnvironmentVariable('Path', $p + ';{bin_dir}', 'User') }}",
            ],
            capture_output=True,
            text=True,
        )
    return shim, on_path


def cmd_mcp(args) -> None:
    from .mcp_server import main as mcp_main

    mcp_main()


def cmd_list(args) -> None:
    rows = db.list_meetings(limit=args.limit, query=args.query)
    if not rows:
        print("No meetings recorded yet. Start one with: sumo record")
        return
    print(f"{'UID':<17} {'DATE':<11} {'DUR':>7}  {'LANG':<5} {'STATUS':<10} TITLE")
    for row in rows:
        print(
            f"{row['uid']:<17} {row['started_at'][:10]:<11} "
            f"{_fmt_duration(row['duration_s']):>7}  {(row['language'] or '-'):<5} "
            f"{row['status']:<10} {row['title']}"
        )


def cmd_show(args) -> None:
    row = _resolve(args.meeting)
    mid = int(row["id"])
    print(f"{row['title']}  [{row['uid']}]")
    print(
        f"{row['started_at'][:16].replace('T', ' ')}  "
        f"{_fmt_duration(row['duration_s'])}  {row['app'] or 'unknown app'}  "
        f"{db.segment_count(mid)} lines"
    )
    if row["error"]:
        print(f"note: {row['error']}")
    print()
    doc = db.get_document(mid, "summary", args.lang)
    if doc:
        print(doc["content"])
    elif args.lang != "source":
        print(f"No {args.lang} version yet. Run: sumo translate {row['uid']} --to {args.lang}")
    else:
        print(f"No summary yet. Run: sumo summarize {row['uid']}")


def cmd_transcript(args) -> None:
    row = _resolve(args.meeting)
    mid = int(row["id"])
    if args.lang != "source":
        doc = db.get_document(mid, "transcript", args.lang)
        if doc is None:
            print(
                f"No {args.lang} transcript. Run: "
                f"sumo translate {row['uid']} --to {args.lang} --kind transcript",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(doc["content"])
        return
    print(search.meeting_transcript(mid, with_timestamps=not args.no_timestamps))


def cmd_summarize(args) -> None:
    row = _resolve(args.meeting)
    print("Summarizing...", file=sys.stderr)
    try:
        pipeline.summarize_meeting(int(row["id"]), force=args.force)
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    doc = db.get_document(int(row["id"]), "summary", "source")
    print(doc["content"] if doc else "(no summary produced)")


def cmd_translate(args) -> None:
    row = _resolve(args.meeting)
    print(f"Translating {args.kind} to {args.to}...", file=sys.stderr)
    try:
        content = pipeline.translate_meeting(int(row["id"]), args.to, kind=args.kind)
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(content)


def cmd_ask(args) -> None:
    mid = int(_resolve(args.meeting)["id"]) if args.meeting else None
    result = pipeline.ask(args.question, meeting_id=mid, limit=args.limit)
    print(result["answer"])
    if args.sources and result.get("citations"):
        print("\nSources:")
        seen = set()
        for cite in result["citations"]:
            key = (cite["meeting_uid"], cite["timestamp"])
            if key in seen:
                continue
            seen.add(key)
            print(f"  [M{cite['meeting_id']} @ {cite['timestamp']}] {cite['meeting_title']}")


def cmd_search(args) -> None:
    mid = int(_resolve(args.meeting)["id"]) if args.meeting else None
    hits = search.search(args.query, meeting_id=mid, limit=args.limit)
    if not hits:
        print("No matches.")
        return
    for hit in hits:
        print(f"[{hit.meeting_uid} @ {search.format_ts(hit.start_s)}] {hit.meeting_title}")
        print(f"   {hit.speaker}: {hit.text}\n")


def cmd_actions(args) -> None:
    items = db.get_action_items(only_open=args.open)
    if not items:
        print("No action items.")
        return
    for item in items:
        box = "[ ]" if not item["done"] else "[x]"
        extra = " — ".join(x for x in (item["owner"], item["due"]) if x)
        print(f"{box} {item['text']}" + (f"  ({extra})" if extra else ""))
        print(f"      {item['started_at'][:10]}  {item['title']}  [{item['uid']}]")


def cmd_import(args) -> None:
    print(f"Transcribing {args.file}...", file=sys.stderr)
    meeting_id = pipeline.import_audio(Path(args.file), title=args.title, speaker=args.speaker)
    row = db.get_meeting(meeting_id)
    print(f"Imported as {row['uid']} ({db.segment_count(meeting_id)} lines)")
    doc = db.get_document(meeting_id, "summary", "source")
    if doc:
        print("\n" + doc["content"])


def cmd_index(args) -> None:
    count = search.index_all()
    print(f"Indexed {count} new segments with {search.embedder_name() or 'no embedding model'}")


def cmd_doctor(args) -> None:
    from . import audio, detect

    print(f"home            {settings.home}")
    print(f"database        {settings.db_path} ({'exists' if settings.db_path.exists() else 'will be created'})")
    print(f"whisper         {settings.whisper_model} (device={settings.whisper_device})")

    backends = llm.describe_all()
    remote = backends["anthropic"]
    print(f"llm provider    {backends['provider_setting']} -> active: {backends['active']}")
    # Several local servers can be configured in preference order; show each,
    # so a silent fallback to the second one is visible rather than puzzling.
    candidates = backends.get("local_candidates") or [backends["local"]]
    for i, local in enumerate(candidates):
        label = "  local" if i == 0 else "  fallback"
        mark = " *" if local["ready"] and backends["active"].endswith(str(local["model"])) else ""
        if local["ready"]:
            print(f"{label:15}{local['model']}  ({local['context_tokens']} token window){mark}")
            print(f"                at {local['base_url']}")
        else:
            print(f"{label:15}not available — {local['error']}")
            print(f"                expected an OpenAI-compatible server at {local['base_url']}")
    print(
        f"  anthropic     {remote['model']} — "
        + ("configured" if remote["ready"] else f"unavailable ({remote['error']})")
    )
    from . import flm

    npu = flm.status()
    if npu.get("configured"):
        where = "running" if npu["running"] else "stopped"
        if npu["running"] and not npu["ours"]:
            where += " (yours, sumo will not stop it)"
        print(f"npu runtime     {npu['model']} — {where}, {npu['mode']}")
        if npu["mode"] == "on demand" and npu["idle_timeout_s"] > 0:
            print(f"                stops after {npu['idle_timeout_s']:.0f}s idle; ~9 GB while up")
    # A stopped on-demand runtime is not a missing backend: the first summary
    # starts it. Saying "off" there would send you looking for a fault that is
    # the design.
    if not llm.available():
        if npu.get("configured") and not npu["running"]:
            print("  summaries, translation and Q&A will start the NPU runtime on first use")
        else:
            print("  ! summaries, translation and Q&A are off until one of these works")

    try:
        devices = audio.list_devices()
        loop = [d['name'] for d in devices['loopback'] if d['default']] or [d['name'] for d in devices['loopback'][:1]]
        mic = [d['name'] for d in devices['mic'] if d['default']] or [d['name'] for d in devices['mic'][:1]]
        print(f"system audio    {loop[0] if loop else 'NONE FOUND'}")
        print(f"microphone      {mic[0] if mic else 'NONE FOUND'}")
    except Exception as exc:
        print(f"audio           UNAVAILABLE: {exc}")

    name = search.embedder_name()
    print(f"embeddings      {name or 'unavailable (keyword search only)'}")

    signal = detect.detect()
    print(f"meeting now     {signal.app + ': ' + signal.title if signal else 'none detected'}")

    rows = db.list_meetings(limit=1)
    print(f"meetings        {len(db.list_meetings(limit=10000))} recorded")
    if rows:
        print(f"most recent     {rows[0]['uid']} — {rows[0]['title']}")


def cmd_status(args) -> None:
    print(json.dumps(pipeline.recorder.status(), indent=2))


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sumo",
        description="Record, transcribe, summarize, translate and query your meetings - locally.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("record", help="record the meeting happening now (Ctrl+C to stop)")
    p.add_argument("--title", help="name for this meeting (default: detected from the window)")
    p.add_argument("--no-system", action="store_true", help="do not capture system audio")
    p.add_argument("--no-mic", action="store_true", help="do not capture the microphone")
    p.add_argument("--system-device", help="capture system audio from this device")
    p.add_argument("--mic-device", help="capture the microphone from this device")
    p.add_argument("--no-summary", action="store_true", help="transcribe only, skip the summary")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("serve", help="run the web UI and HTTP API")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("app", help="open the web UI, starting the daemon if needed")
    p.set_defaults(func=cmd_app)

    p = sub.add_parser("stop", help="shut down the background daemon")
    p.add_argument("--force", action="store_true", help="stop even if a recording is in progress")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("record-stop", help="stop the recording, leaving the daemon running")
    p.set_defaults(func=cmd_record_stop)

    p = sub.add_parser("install", help="add sumo to the Windows Start Menu")
    p.add_argument("--desktop", action="store_true", help="also put a shortcut on the desktop")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("mcp", help="run the MCP server on stdio (for Claude Code / Desktop)")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("devices", help="list audio capture devices")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("list", help="list recorded meetings")
    p.add_argument("-n", "--limit", type=int, default=25)
    p.add_argument("-q", "--query")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="show a meeting summary")
    p.add_argument("meeting", help="uid, id, or 'last'")
    p.add_argument("--lang", default="source")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("transcript", help="print a full transcript")
    p.add_argument("meeting")
    p.add_argument("--lang", default="source")
    p.add_argument("--no-timestamps", action="store_true")
    p.set_defaults(func=cmd_transcript)

    p = sub.add_parser("summarize", help="summarize a meeting")
    p.add_argument("meeting")
    p.add_argument("--force", action="store_true", help="regenerate an existing summary")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("translate", help="translate a summary or transcript")
    p.add_argument("meeting")
    p.add_argument("--to", required=True, help="target language, e.g. Indonesian, Japanese, fr")
    p.add_argument("--kind", default="summary", choices=["summary", "transcript"])
    p.set_defaults(func=cmd_translate)

    p = sub.add_parser("ask", help="ask a question about your meetings")
    p.add_argument("question")
    p.add_argument("-m", "--meeting", help="restrict to one meeting")
    p.add_argument("-n", "--limit", type=int, default=12)
    p.add_argument("--sources", action="store_true", help="list the passages used")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("search", help="search transcripts")
    p.add_argument("query")
    p.add_argument("-m", "--meeting")
    p.add_argument("-n", "--limit", type=int, default=10)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("actions", help="list action items")
    p.add_argument("--open", action="store_true", help="only unfinished items")
    p.set_defaults(func=cmd_actions)

    p = sub.add_parser("import", help="transcribe an existing 16-bit PCM WAV file")
    p.add_argument("file")
    p.add_argument("--title")
    p.add_argument("--speaker", help="label for the voice in the file")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("index", help="(re)build the semantic search index")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("doctor", help="check configuration, devices and models")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("status", help="show recorder status in this process")
    p.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings.ensure_dirs()
    try:
        args.func(args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
