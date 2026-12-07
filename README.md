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
.venv\Scripts\python -m sumo install
```

That last line adds **sumo** to the Start Menu and puts a `sumo` command on your
PATH, so day to day you never open this folder again: hit Start, type `sumo`,
and the web UI comes up. Settings are read from this checkout's `.env` wherever
you launch from, so nothing needs copying.

It is also the answer to a Windows 11 puzzle. pip installs a `sumo.exe`
alongside, and **Smart App Control blocks it** — *"An Application Control policy
has blocked this file"*. That shim is generated on your machine, unsigned and
unique, so it has neither a signature nor any cloud reputation, and SAC refuses
it by default. The Start Menu entry sidesteps this by pointing at `pythonw.exe`,
which is signed by the Python Software Foundation, and the PATH shim is a `.cmd`,
which runs under the signed `cmd.exe`. Don't disable SAC to "fix" this: turning
it off is a one-way door that needs a Windows reinstall to undo.

The rest of this README writes commands as `python -m sumo ...`, which is what
you need when working *in* the checkout. **Activate the venv in each new
terminal** for those:

```powershell
.venv\Scripts\Activate.ps1          # the prompt gains a (.venv) prefix
```

Skip that and `python` means your *system* Python, which has none of sumo's
dependencies. The failure is misleading: from inside the project folder Python
finds the `sumo\` directory sitting there and imports it happily, then dies on
the first dependency — so the error names `fastapi` when the real problem is the
interpreter. If you would rather not activate, call it directly instead;
`.venv\Scripts\python -m sumo ...` works from any directory.

Then give it a model for the summarizing and translating. Either works; you need
only one.

**Local (free, private, offline).** Install [LM Studio](https://lmstudio.ai),
download a model, and start its server — Developer tab → *Start Server*, or:

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load <model>
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
```

sumo finds it on `http://127.0.0.1:1234/v1`. Any OpenAI-compatible server works —
point `SUMO_LOCAL_BASE_URL` at it:

| Server | URL |
|---|---|
| LM Studio | `http://127.0.0.1:1234/v1` |
| Ollama | `http://127.0.0.1:11434/v1` |
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` |
| AMD Lemonade (Ryzen AI NPU) | `http://127.0.0.1:8000/api/v1` |

By default sumo uses whatever the server has loaded and asks it how big the
context window is. That is convenient but not deterministic — **pin both in
`.env` once you have settled on a model**:

```ini
SUMO_LOCAL_MODEL=lmstudio-community/your-model
SUMO_LOCAL_CONTEXT=32768
```

Left blank, `SUMO_LOCAL_MODEL` falls through to the first chat model the server
lists, so a second downloaded model can silently take over — and a much larger
one turns a two-minute job into twenty. `SUMO_LOCAL_CONTEXT=0` has a subtler
edge: an *unloaded* model reports a far smaller window than it actually loads
with, so if the server unloads between sessions, long meetings get chunked much
harder than they need to be.

**Claude (better, faster, costs money).** Put `ANTHROPIC_API_KEY` in `.env`. The
API bills prepaid credits and needs a card; it is separate from a Claude.ai
subscription.

`SUMO_LLM_PROVIDER` picks between them: `auto` (default — local if it is running,
else Claude), `local`, or `anthropic`.

Check everything is wired up:

```powershell
python -m sumo doctor
```

It prints the devices, models and backend it has actually resolved — the fastest
way to confirm a change landed.

> Always invoke it as `python -m sumo ...`. A `sumo.exe` shortcut is installed
> too, but Windows 11's Smart App Control can block pip's generated `.exe`
> shims, while the module form always works.

## Use it

### The app

Start Menu → **sumo**, or from anywhere:

```powershell
sumo app          # starts the daemon if needed, then opens the browser
```

Running it twice is harmless — it notices the daemon is already up and just
opens a tab. `python -m sumo serve` still runs the daemon in the foreground when
you want to watch its log.

Closing the browser leaves the daemon running, which is usually what you want —
it is what the MCP recording controls talk to. To actually shut it down, use
**Quit sumo** at the bottom of the sidebar. It asks for a second click, and says
so when a recording is in progress, because quitting ends the meeting.

The same from a terminal:

```powershell
sumo stop            # refuses if a recording is in progress
sumo stop --force    # stops the recording first, then exits
sumo record-stop     # just end the recording, leave sumo running
```

Either way the transcript is written before the process exits, so a meeting is
never lost to a shutdown.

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

### Asking about a meeting while it is still happening

Transcription runs *during* the recording — each chunk is written to the
database as it is transcribed, and an FTS trigger indexes it on insert — so the
MCP tools can see a meeting in progress, not just finished ones. Anywhere a
meeting is expected, `current` means the one being recorded right now and `last`
the most recent; the CLI takes them too (`sumo transcript current`).

That makes a useful live pattern: with the meeting recording, ask Claude for a
question worth putting to the room. It calls `get_transcript` with `start_s` set
to the last few minutes and reasons over the raw material itself.

Use `get_transcript` rather than `ask_meetings` for this. `ask_meetings` routes
through *sumo's* configured model, so on a local setup a 4B model answers
instead of Claude — right for a cited answer from the archive, wrong when you
want the better model's judgement.

One limit: semantic search only covers finished meetings, because embeddings are
built when a recording is finalized. Mid-meeting retrieval is keyword-only, so
`search_meetings` will miss paraphrases in the live portion. Reading the
transcript tail directly avoids the problem entirely.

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
| `SUMO_LOCAL_BASE_URL` | `http://127.0.0.1:1234/v1` | LM Studio; Ollama is `:11434/v1`. Comma-separate several to set a preference order |
| `SUMO_LOCAL_MODEL` | whatever is loaded | Pin it — blank picks the first model the server lists. One per URL, positionally |
| `SUMO_FLM_MODEL` | — | Start FastFlowLM on the NPU with the daemon, e.g. `gemma4-it:e4b`. Blank = never start it |
| `SUMO_FLM_PORT` | `11435` | Port sumo serves FLM on |
| `SUMO_FLM_EXE` | found on PATH | Full path to `flm.exe` if it is not on PATH |
| `SUMO_FLM_IDLE_S` | `600` | Stop the NPU runtime after this long with nothing using it (`0` = never) |
| `SUMO_FLM_EAGER` | `0` | Start the NPU runtime with the daemon rather than on first use |
| `SUMO_LOCAL_CONTEXT` | `0` (ask the server) | Pin it too; an unloaded model under-reports its window |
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

Loopback is a digital tap on whatever your current output device is being sent,
not a microphone listening to your speakers, so **headphones work exactly like
speakers** — as do docks, HDMI monitors and USB headsets. Headphones are in fact
the better setup: nothing the other party says can bleed acoustically into your
mic, which keeps the two tracks cleanly separated.

The device is resolved once, when recording starts. **Changing output device
mid-meeting** — unplugging headphones, a Bluetooth link dropping — leaves capture
bound to the endpoint that went away, and that track falls silent rather than
following you. Bluetooth has a further wrinkle: when an app opens the headset's
microphone, Windows switches the device from A2DP ("Headphones") to hands-free
("Headset"), which is a *different endpoint* at 8–16 kHz. Pick your device
before you hit Record, and `python -m sumo status` will show live input levels
if you want to confirm audio is arriving.

**Linux** — PulseAudio/PipeWire expose output monitors as capture sources, which
sumo finds automatically.

**macOS** — there is no system-wide loopback. Install a virtual device
(`brew install blackhole-2ch`), route your output through it, and sumo will pick
it up. Microphone-only recording works without it (`--no-mic` / `--no-system`
select tracks). Window detection is Windows-only; recording is not.

**Windowless launch.** The Start Menu shortcut runs under `pythonw.exe` so no
console window appears, and `pythonw` has no `sys.stderr` — uvicorn's startup
logging writes to it, raises, and the process dies with exit code 1 before it
ever binds the port, with nothing printed anywhere. `serve()` therefore points
both streams at `~/.sumo/serve.log` when it finds itself headless. That log is
the first place to look if the Start Menu entry seems to do nothing.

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

Rough guide, assuming 4-bit quants, a **dense** model and a **discrete** GPU:

| RAM | Model size | Expect |
|---|---|---|
| 8–16 GB | 3–4B | Fast, fine for summaries, weaker at translation nuance |
| 16–32 GB | 7–14B | Good summaries and translation |
| 32 GB+ | 24–32B | Noticeably better reasoning over multiple meetings |

**Speed matters more than quality here.** A one-hour meeting is roughly 9,000
words, and sumo may make several passes over it. On GPU that is minutes; on CPU
it can be the better part of an hour. Err smaller than that table suggests — a
model that is better but takes twenty minutes is a model you stop using.

**Parameter count stops predicting cost once a model is sparse.** A
mixture-of-experts model activates a fraction of its weights per token, so it
buys the knowledge of a large model at the compute of a small one — the table
above simply does not apply to it. Measured on the iGPU machine below, same
meeting, same three jobs, same 32k context:

| Model | Weights | Three jobs | Free RAM after load |
|---|---|---|---|
| Gemma 4 E4B, 4-bit dense (7.5B) | 5.0 GB | **311.8s** | ~17 GB |
| Qwen4-35B-A3B, 1-bit MoE (3B active) | 19.8 GB | **328.8s** | **2.5 GB** |

Within 5% on time, and the 35B was clearly better: it recovered names the
transcript had mangled, separated claims from facts, flagged an excerpt that was
cut off mid-sentence, and said outright that the passages contained no
recommendation instead of inventing one. The small model stated the same
material flatly and passed the transcription errors through as fact.

The cost is RAM, and it is the whole story: 2.5 GB free means nothing else runs,
recording included. Pick the sparse model when you want quality on a transcript
you already have, and the small dense one when sumo has to share the machine.

**Reasoning models are a poor fit** regardless of size. They spend their token
budget thinking before answering — one trivial question measured 1002 tokens and
149s to produce two sentences — and sumo makes several passes over a meeting.
If one exhausts its budget mid-thought, sumo says so rather than storing a blank
summary ("spent its whole budget on reasoning").

> ### Integrated GPUs: halve your expectations
>
> On an iGPU, "GPU memory" *is* system RAM, so a model competes with everything
> else on the machine. Measured on a Ryzen AI 7 350 / Radeon 860M with 27.8 GB,
> summarize + translate + ask over a 5-minute meeting, through LM Studio:
>
> | Model | On disk | RAM resident | Three jobs |
> |---|---|---|---|
> | Gemma 4 E4B (7.5B) | 6.33 GB | **9.9 GB** | **134s** |
> | Gemma 4 12B QAT | 7.15 GB | **17.5 GB** | **929s** |
>
> The 12B is the "sweet spot" size for 27.8 GB by the table above, and in
> practice it filled RAM until Windows paged to disk, and took 15 minutes on a
> *five-minute* meeting. Neither model invented anything and both cited
> timestamps correctly; the larger one was simply more complete. Speed decided
> it long before quality got a vote.
>
> **Roughly a third of that is KV cache you are not using.** LM Studio loads a
> model at its advertised context — 131072 tokens for Gemma 4 E4B — and ignores
> both `-c` and `--context-length` on `lms load`, where it does honour
> `--parallel`. sumo never asks for more than 32k. Driving the same weights
> through llama.cpp's own `llama-server` at the context sumo actually uses costs
> **6.8 GB against LM Studio's 10.1 GB**, for a file of 5.0 GB:
>
> | How the same model is served | RAM (system committed) |
> |---|---|
> | `llama-server -c 4096` | **+6.27 GB** |
> | `llama-server -c 32768` | **+6.79 GB** |
> | LM Studio, its defaults (131072) | **+10.06 GB** |
>
> Note how little 4k → 32k costs: 0.5 GB. It is the jump to 128k that hurts.
>
> So the weights are loaded *once*, and there is no host-plus-device copy to
> switch off: `--load-mode none`/`dio`, `--no-host` and
> `GGML_VK_PREFER_HOST_MEMORY` all land within ±0.25 GB of each other. The lever
> is the context, not the copy. Set it in LM Studio's per-model load settings —
> the saved config is what overrides the CLI — or serve the model with
> `llama-server` directly and point `SUMO_LOCAL_BASE_URL` at it.
>
> Keep the model unloaded between sessions — LM Studio's just-in-time loading
> brings it back on the next request for a few seconds' penalty, which is a good
> trade for ~10 GB.

**Your launcher's engine version is a ceiling on what will load.** LM Studio
bundles its own llama.cpp, and a model newer than that build fails hard rather
than gracefully: `llama-server` crashes at ~96% of loading — the point where it
starts reading tensor data — with `exitCode=3221226505`, and LM Studio reports
only that the runtime "exited before becoming healthy". Two models hit this on
runtime 2.86.0, for different reasons:

| Model | Why 2.86.0 refused it |
|---|---|
| Bonsai-27B `Q1_0` | ggml tensor type 41, added upstream after that build |
| Qwen4-35B-A3B | architecture `qwen4exp`, likewise newer |

Both load fine on an upstream llama.cpp release (b13002), which also honours
`-c` and lets you skip a vision projector you are not using — `--no-mmproj`
saved 1.66 GB on Qwen4, which LM Studio loads unconditionally. So the fix is a
newer engine, not a different model. Diagnose it by reading the GGUF's
`general.file_type` and `general.architecture` rather than blaming drivers or
VRAM; the tell is that it reproduces at *every* context size, so it is not a
memory problem. `lms runtime get "llama.cpp:vulkan" --list` shows whether LM
Studio has anything newer, `--channel beta` included.

> **Windows 11 caveat:** llama.cpp ships its release binaries **unsigned**, so
> with Smart App Control enforced they will not execute at all — the same block
> that stops pip's `.exe` shims. LM Studio's runtime is signed, which makes it
> the only option on such a machine, engine ceiling and all. Smart App Control
> can only be turned *off*, never back on without reinstalling Windows, so that
> is a deliberate decision rather than a workaround.

**On NPUs.** llama.cpp — and so LM Studio and Ollama — has no NPU backend, so a
Ryzen AI / Core Ultra NPU sits idle no matter what you load there. Reaching it
needs a different runtime. AMD's Lemonade serves an OpenAI-compatible API backed
by ONNX Runtime GenAI, and FastFlowLM (`flm serve <model> --port 11435`) targets
XDNA/XDNA2 directly — `flm validate` reports the NPU and driver it found. Either
way sumo talks to them with no code change, just a different
`SUMO_LOCAL_BASE_URL`. The catch is that only models pre-converted to that
runtime's format will run, which is a much shorter list than GGUF, and FLM ships
unsigned (see the Smart App Control note above).

**It is worth the trouble.** The *same model* — Gemma 4 E4B — ran the same three
jobs in **162.8s on an XDNA2 NPU against 311.8s on the iGPU**, and left the GPU
idle, which is the only configuration where recording and summarizing can
comfortably overlap. Three things to know before relying on it:

- **Pin `SUMO_LOCAL_MODEL`.** FLM's `/v1/models` advertises its whole catalogue,
  not what you have downloaded, so a blank setting will pick a model that is not
  installed.
- **FLM ignores `response_format`.** It accepts the request, returns HTTP 200,
  and then answers in whatever JSON shape it likes. That is worse than refusing,
  because nothing raises: sumo used to render only the fields it recognised, so
  a summary with four topics and fifteen details arrived as a title and one
  paragraph. `LocalBackend` now checks the reply for the keys it asked for and
  re-asks in words when they are missing, then remembers that the server does
  this and skips straight to the worded form. Correct output costs one extra
  round trip on the first call only.
- **Small models are inconsistent at structured output**, even so. The 4B
  produced a full summary on one run and a stub on the next, and occasionally
  returns JSON that fails to parse. Prefer the largest model that fits.

**Serving costs RAM the whole time, not just while answering.** Measured here
with `gemma4-it:e4b`:

| | |
|---|---|
| RAM while serving, idle or busy | **9.6 GB** |
| ...at `-c 4096` instead of `-c 32768` | 9.0 GB - the weights, not the KV cache |
| CPU while idle | 0.03 CPU-seconds per 30s, about 0.1% of one core |
| Cold start to first answer | ~22s |

So there is nothing to tune: context length moves it by 6%, and idle CPU is
already nil. The only lever that exists is whether the process runs at all.

Which is why **`SUMO_FLM_MODEL` makes FLM on-demand rather than always-on**: the
first summary, translation or question starts it, and `SUMO_FLM_IDLE_S` seconds
after the last one finishes (default 600) sumo stops it again and the 9 GB comes
back. A burst of work pays the ~22s wake once, not once per request, and a
daemon left up all day holds nothing while you are not using it. Requests in
flight hold the runtime open however long they run, so a long summary is never
reaped mid-answer.

`sumo stop` also stops it - but only ever a server sumo started itself, never
one you launched. Nothing starts it just to *look* at sumo: `sumo doctor`, the
status page and the web UI report a stopped runtime as stopped rather than
waking it.

| Setting | Default | |
|---|---|---|
| `SUMO_FLM_IDLE_S` | `600` | Stop the runtime after this many idle seconds. `0` keeps it up until the daemon stops. |
| `SUMO_FLM_EAGER` | `0` | `1` starts it with the daemon instead: 9 GB held all day, no wake to wait for. |

Without any of this the NPU is simply idle after a reboot, because a local
server that is not running looks exactly like one that does not exist, and sumo
falls through to the next backend without comment.

Three FLM quirks cost an hour here:

- **`FLM_MODEL_PATH` decides where it looks for models**, and a wrong value —
  a stale one pointing at `C:\WINDOWS\system32\config\systemprofile\.flm` — makes
  it exit 1 with "Access is denied" before serving anything. sumo sets it
  explicitly rather than inheriting it. Note it is the **parent** of `models\`,
  because `model_path` in FLM's own `model_list.json` is the relative string
  `models`.
- **Tags are `name:size`** (`qwen3.5:4b`), not the directory names under
  `models\`.
- **A truncated download fails silently** and generates pure punctuation —
  `model.q4nx` was 38 MB of an expected 4 GB and the NPU dutifully ran it.
  `flm pull <tag> --force` re-downloads and verifies the hash.

Transcription is unaffected by any of this: CTranslate2 targets CPU and CUDA
only, so `faster-whisper` stays on the CPU regardless of what accelerator you
have. FLM does ship `whisper-v3:turbo` for the NPU, which would be a second
backend behind `sumo/stt/base.py` rather than a change to the pipeline — the
interface exists for exactly that.

Check what you are actually getting:

```powershell
python -m sumo doctor
```

If the model is running on CPU when you have a usable GPU, that is a runtime
problem in LM Studio, not in sumo — look at its hardware settings first. Vulkan
failing to create a device is often cleared by a reboot, so try that before
reinstalling drivers.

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
python -m pytest tests/ -q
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
