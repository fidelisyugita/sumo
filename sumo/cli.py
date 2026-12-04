"""Command line interface."""

from __future__ import annotations

import argparse
import json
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
    row = db.get_meeting(ref)
    if row is None:
        # Convenience: 'last' means the most recent meeting.
        if ref in {"last", "latest"}:
            rows = db.list_meetings(limit=1)
            if rows:
                return rows[0]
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


def cmd_serve(args) -> None:
    from .server import serve

    host = args.host or settings.host
    port = args.port or settings.port
    print(f"sumo is running at http://{host}:{port}")
    if settings.auto_record:
        print("Auto-record is ON: recording will start when a meeting window appears.")
    serve(host=host, port=port, reload=args.reload)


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
    local, remote = backends["local"], backends["anthropic"]
    print(f"llm provider    {backends['provider_setting']} -> active: {backends['active']}")
    if local["ready"]:
        print(f"  local         {local['model']}  ({local['context_tokens']} token window)")
        print(f"                at {local['base_url']}")
    else:
        print(f"  local         not available — {local['error']}")
        print(f"                expected an OpenAI-compatible server at {local['base_url']}")
    print(
        f"  anthropic     {remote['model']} — "
        + ("configured" if remote["ready"] else f"unavailable ({remote['error']})")
    )
    if not llm.available():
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
