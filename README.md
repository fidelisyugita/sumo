# sumo

Records any meeting on your machine, transcribes it privately, summarizes it,
translates it into any language, and answers questions about it afterwards.

It captures **system audio**, not a specific app, so it works with Microsoft
Teams, Zoom, Google Meet, Webex, Discord, a browser tab, or a phone on speaker —
desktop apps included. Nothing needs to be installed into the meeting app, and
nobody gets a "recording bot has joined" notification.

It can run **entirely offline**. Recording, transcription and search are always
local; summaries, translation and Q&A go to whichever model you point it at —
a local one via LM Studio/Ollama, or the Claude API. With a local model nothing
leaves the machine at all.

```
┌─ system audio (them) ─┐
│                       ├─→ silence-aware chunking ─→ local Whisper ─→ SQLite ─┐
└─ microphone  (you)  ──┘                                                      │
                                                                               ↓
                                    keyword (FTS5) + semantic (local ONNX) search
                                                                               ↓
              local model (LM Studio/Ollama) or Claude, your choice:
                        summary · translation · cited answers
                                                                               ↓
                                              web UI  ·  CLI  ·  MCP server
```

## Install

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
copy .env.example .env
```

Then give it a model for the summarizing and translating. Either works; you need
only one.

**Local (free, private, offline).** Install [LM Studio](https://lmstudio.ai),
download a model, and start its server — Developer tab → *Start Server*, or:

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load <model> --context-length 16384
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
```

sumo finds it on `http://127.0.0.1:1234/v1`, uses whatever model is loaded, and
reads the context window off the server. Any OpenAI-compatible server works —
point `SUMO_LOCAL_BASE_URL` at it:

| Server | URL |
|---|---|
| LM Studio | `http://127.0.0.1:1234/v1` |
| Ollama | `http://127.0.0.1:11434/v1` |
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` |
| AMD Lemonade (Ryzen AI NPU) | `http://127.0.0.1:8000/api/v1` |

**Claude (better, faster, costs money).** Put `ANTHROPIC_API_KEY` in `.env`. The
API bills prepaid credits and needs a card; it is separate from a Claude.ai
subscription.

`SUMO_LLM_PROVIDER` picks between them: `auto` (default — local if it is running,
else Claude), `local`, or `anthropic`.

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

**Answers.** Retrieved passages are handed to the model with their timestamps, and
every claim is cited as `[M12 @ 00:14:22]`. In the web UI those citations are
clickable and jump to the exact line in the transcript. The model is instructed
to answer only from the passages and to say so when they do not contain the
answer.

**Fitting a small window.** Claude can take a whole day of transcripts at once;
a local model usually has 8–32k tokens. Each backend reports how much text it can
accept, and long meetings are summarized part by part and then merged, rather
than being silently truncated — which on a local model shows up as a summary
that quietly ignores the first half of the meeting.

**Translation.** Summaries and transcripts translate into any language on
demand, preserving structure and timestamps, and are cached so asking again is
instant. You can ask questions in one language about a meeting held in another.

## Configuration

Everything lives in `.env` (see `.env.example`). The ones that matter:

| Setting | Default | Notes |
|---|---|---|
| `SUMO_LLM_PROVIDER` | `auto` | `auto`, `local`, or `anthropic` |
| `SUMO_LOCAL_BASE_URL` | `http://127.0.0.1:1234/v1` | LM Studio; Ollama is `:11434/v1` |
| `SUMO_LOCAL_MODEL` | whatever is loaded | |
| `SUMO_LOCAL_CONTEXT_CAP` | `32768` | Ceiling on the window sumo will fill |
| `ANTHROPIC_API_KEY` | — | Only needed for the `anthropic` provider |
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

## Choosing a local model

Summarizing is a long-input, short-output job, which is the kind local models are
good at. Translation they handle well too. What suffers most at small sizes is
Q&A over many meetings, where the answer depends on holding several excerpts in
mind at once.

Rough guide, assuming 4-bit quants:

| RAM | Model size | Expect |
|---|---|---|
| 8–16 GB | 3–4B | Fast, fine for summaries, weaker at translation nuance |
| 16–32 GB | 7–14B | The sweet spot — good summaries and translation |
| 32 GB+ | 24–32B | Noticeably better reasoning over multiple meetings |

**Speed matters more than quality here.** A one-hour meeting is roughly 9,000
words, and sumo may make several passes over it. On GPU that is minutes; on CPU
it can be the better part of an hour.

**On NPUs.** llama.cpp — and so LM Studio and Ollama — has no NPU backend, so a
Ryzen AI / Core Ultra NPU sits idle no matter what you load there. Reaching it
needs a different runtime: AMD's Lemonade serves an OpenAI-compatible API backed
by ONNX Runtime GenAI, so sumo talks to it with no code change, just a different
`SUMO_LOCAL_BASE_URL`. The catch is that only models pre-converted to that
runtime's format will run, which is a much shorter list than GGUF. Whisper is
unaffected either way: CTranslate2 targets CPU and CUDA only, so transcription
stays on the CPU regardless of what accelerator you have.

Check what you are actually getting:

```powershell
python -m sumo doctor
```

If the model is running on CPU when you have a usable GPU, that is a runtime
problem in LM Studio, not in sumo — look at its hardware settings first.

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
