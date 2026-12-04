# sumo

Records any meeting on your machine, transcribes it privately, summarizes it,
translates it into any language, and answers questions about it afterwards.

It captures **system audio**, not a specific app, so it works with Microsoft
Teams, Zoom, Google Meet, Webex, Discord, a browser tab, or a phone on speaker —
desktop apps included. Nothing needs to be installed into the meeting app, and
nobody gets a "recording bot has joined" notification.

Audio and transcription stay on your machine. The only thing that leaves is the
text you explicitly ask Claude to summarize, translate or answer questions about.

```
┌─ system audio (them) ─┐
│                       ├─→ silence-aware chunking ─→ local Whisper ─→ SQLite ─┐
└─ microphone  (you)  ──┘                                                      │
                                                                               ↓
                                    keyword (FTS5) + semantic (local ONNX) search
                                                                               ↓
                                   Claude: summary · translation · cited answers
                                                                               ↓
                                              web UI  ·  CLI  ·  MCP server
```

## Install

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
copy .env.example .env      # then put your ANTHROPIC_API_KEY in it
```

Check everything is wired up:

```powershell
.venv\Scripts\python -m sumo doctor
```

> Run commands as `python -m sumo ...`. A `sumo` shortcut is also installed, but
> on Windows machines with Smart App Control enabled the generated `.exe` shim
> can be blocked, while `python -m sumo` always works.

## Use it

### The app

```powershell
python -m sumo serve
```

Open <http://127.0.0.1:8808>. Hit **Record** when your meeting starts, hit it
again when it ends. A minute later you have a summary, action items, a
searchable transcript, and a chat box over everything you have ever recorded.

### The command line

```powershell
python -m sumo record                      # Ctrl+C to stop
python -m sumo list
python -m sumo show last
python -m sumo transcript last
python -m sumo translate last --to Indonesian
python -m sumo ask "what did we decide about the launch date?" --sources
python -m sumo search "billing migration"
python -m sumo actions --open
python -m sumo import recording.wav        # 16-bit PCM WAV
```

`last` works anywhere a meeting is expected.

### From Claude

Register the MCP server once, and your meetings become something you can just
ask about in Claude Code or Claude Desktop:

```powershell
claude mcp add sumo -- <full-path-to>\.venv\Scripts\python.exe -m sumo mcp
```

For Claude Desktop, add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "sumo": {
      "command": "C:\\path\\to\\sumo\\.venv\\Scripts\\python.exe",
      "args": ["-m", "sumo", "mcp"],
      "env": { "SUMO_HOME": "C:\\Users\\you\\.sumo" }
    }
  }
}
```

Tools exposed: `list_meetings`, `get_meeting`, `search_meetings`,
`get_transcript`, `summarize_meeting`, `translate_meeting`, `ask_meetings`,
`open_action_items`, `recording_status`, `start_recording`, `stop_recording`.

Reads hit the database directly. The two recording controls talk to the
`sumo serve` daemon over loopback, so they need it running.

## How it works

**Capture.** Two tracks are recorded separately: a loopback of your output
device (everyone else) and your microphone (you). Keeping them apart gives
reliable two-way speaker attribution without a diarization model.

**Chunking.** Audio is cut at natural pauses rather than on a fixed clock, so
words are not sliced in half — which is where speech recognition makes most of
its mistakes. Silent chunks are dropped before they reach the transcriber.

**Transcription.** `faster-whisper` runs locally, in a worker thread, while the
meeting is still going. A long meeting is nearly finished processing by the time
you stop recording. Language is auto-detected per chunk, so bilingual meetings
transcribe correctly.

**Search.** Keyword search (SQLite FTS5) and semantic search (a small
multilingual ONNX embedding model, also local) are combined with reciprocal rank
fusion. Semantic search is what lets "when are we shipping?" find "let's move
the launch from Friday to Tuesday".

**Answers.** Retrieved passages are handed to Claude with their timestamps, and
every claim is cited as `[M12 @ 00:14:22]`. In the web UI those citations are
clickable and jump to the exact line in the transcript. Claude is instructed to
answer only from the passages and to say so when they do not contain the answer.

**Translation.** Summaries and transcripts translate into any language on
demand, preserving structure and timestamps, and are cached so asking again is
instant. You can ask questions in one language about a meeting held in another.

## Configuration

Everything lives in `.env` (see `.env.example`). The ones that matter:

| Setting | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Needed for summaries, translation and Q&A only |
| `SUMO_MODEL` | `claude-opus-5` | |
| `SUMO_WHISPER_MODEL` | `small` | `base` is faster, `medium`/`large-v3` more accurate |
| `SUMO_WHISPER_DEVICE` | `auto` | Uses CUDA when available, else CPU |
| `SUMO_LANGUAGE` | auto-detect | Pin it (`en`, `id`) if detection wobbles |
| `SUMO_HOME` | `~/.sumo` | Database, audio and settings |
| `SUMO_KEEP_AUDIO` | `true` | Keeps WAVs so you can re-transcribe later |
| `SUMO_AUTO_RECORD` | `false` | Start/stop when a meeting window appears |
| `SUMO_MIN_CHUNK_S` / `SUMO_MAX_CHUNK_S` | 12 / 40 | Lower = more responsive, slightly worse accuracy |

Whisper and the embedding model download themselves on first use (a few hundred
MB) and are cached afterwards. The first recording is slower than the rest.

### Auto-record

Off by default, and best-effort: it watches window titles, which differ between
app versions and UI languages. Teams in particular appends `| Microsoft Teams`
to every window, so sumo rules out the chat, calendar and activity views
explicitly. Tune the rules without touching code by writing your own
`~/.sumo/meeting_patterns.json` — same shape as `DEFAULT_PATTERNS` in
`sumo/detect.py`, with an optional `exclude` regex per entry.

Recording itself never depends on detection; it records whatever your speakers
play.

## Platform notes

**Windows** — works out of the box; WASAPI loopback needs no extra software.

**Linux** — PulseAudio/PipeWire expose output monitors as capture sources, which
sumo finds automatically.

**macOS** — there is no system-wide loopback. Install a virtual device
(`brew install blackhole-2ch`), route your output through it, and sumo will pick
it up. Microphone-only recording works without it (`--no-mic` / `--no-system`
select tracks). Window detection is Windows-only; recording is not.

**Smart App Control** (Windows 11) blocks unsigned native extensions. Two
packages trip over this: `mcp` 2.x, which is why this project pins `mcp<2`, and
`fastembed`, which is why sumo ships its own ONNX embedder. If semantic search
is ever unavailable, search silently falls back to keyword-only and everything
else keeps working — `python -m sumo doctor` will tell you.

## Privacy

Recording people has legal and ethical weight that varies by jurisdiction and by
room. Many places require consent from everyone present. sumo makes recording
silent and easy, which is exactly why it is worth telling people you are doing
it.

What stays local: audio files, transcripts, the search index, embeddings.
What is sent to Anthropic, only when you ask for it: the transcript text for a
summary or translation, and retrieved passages when you ask a question.
`SUMO_KEEP_AUDIO=false` stops WAVs being written at all; `sumo` never uploads
audio in any case.

## Development

```powershell
.venv\Scripts\python -m pytest tests/ -q
```

```
sumo/
  audio.py        capture, silence-aware chunking, device discovery
  stt/            transcriber interface + local faster-whisper backend
  pipeline.py     recording sessions, post-processing, import
  db.py           SQLite schema and queries
  search.py       FTS5 + vector retrieval, rank fusion, excerpt rendering
  embed.py        local embeddings (fastembed, else built-in ONNX)
  llm.py          Claude: summaries, translation, cited answers
  server.py       HTTP API + daemon + auto-record watcher
  mcp_server.py   MCP tools over the same data
  detect.py       meeting-window detection
  cli.py          command line
web/              single-page UI, no build step
```

The transcriber is behind an interface (`sumo/stt/base.py`), so adding a cloud
streaming backend later is a new file rather than a rewrite.
