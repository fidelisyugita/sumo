"""Configuration: everything is env-driven with sane defaults.

Reads .env from the current directory and from SUMO_HOME so the daemon, the CLI
and the MCP server all see the same settings no matter where they are started.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _default_home() -> Path:
    env = os.environ.get("SUMO_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".sumo"


# Settings are looked for in three places, first match wins per key:
#   1. the current directory  - a project checkout you are working in
#   2. the installed package  - so a Start Menu shortcut or a global `sumo`
#      finds the same .env without anything being copied to SUMO_HOME
#   3. SUMO_HOME              - machine-wide settings
load_dotenv()
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
load_dotenv(_default_home() / ".env", override=False)


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


@dataclass
class Settings:
    home: Path = field(default_factory=_default_home)

    # Which brain does the summarizing, translating and answering.
    # auto = use a local server when one is answering, else Claude.
    llm_provider: str = (os.environ.get("SUMO_LLM_PROVIDER") or "auto").lower()

    # Claude
    model: str = os.environ.get("SUMO_MODEL") or "claude-opus-5"
    effort: str = os.environ.get("SUMO_EFFORT") or "high"
    api_key: str | None = os.environ.get("ANTHROPIC_API_KEY") or None

    # Local, OpenAI-compatible server (LM Studio, Ollama, llama.cpp, vLLM)
    local_base_url: str = os.environ.get("SUMO_LOCAL_BASE_URL") or "http://127.0.0.1:1234/v1"
    local_model: str = os.environ.get("SUMO_LOCAL_MODEL") or ""  # blank = whatever is loaded
    local_api_key: str = os.environ.get("SUMO_LOCAL_API_KEY") or "local"
    # 0 = ask the server what window the model has loaded.
    local_context: int = _int("SUMO_LOCAL_CONTEXT", 0)
    # Servers report windows the hardware cannot process at a usable speed;
    # prompt time grows with context and the KV cache must fit in RAM.
    local_context_cap: int = _int("SUMO_LOCAL_CONTEXT_CAP", 32768)
    local_timeout: float = _float("SUMO_LOCAL_TIMEOUT", 600.0)

    # FastFlowLM, the NPU runtime. Set SUMO_FLM_MODEL and sumo starts it the
    # first time something actually needs a model; leave it blank and sumo only
    # ever talks to servers you start.
    flm_model: str = os.environ.get("SUMO_FLM_MODEL") or ""
    flm_exe: str = os.environ.get("SUMO_FLM_EXE") or ""  # blank = find it on PATH
    flm_port: int = _int("SUMO_FLM_PORT", 11435)
    flm_home: str = os.environ.get("SUMO_FLM_HOME") or str(Path.home() / ".flm")
    # Serving costs ~9 GB of RAM whether or not a request is in flight, because
    # that is the weights and not the KV cache - context length barely moves it.
    # So stop it again once nothing has needed it for this long. 0 disables the
    # timer and leaves it up until the daemon stops.
    flm_idle_s: float = _float("SUMO_FLM_IDLE_S", 600.0)
    # Start it with the daemon instead of on first use: trades ~9 GB held all
    # day for never waiting ~20s at the start of a summary.
    flm_eager: bool = _bool("SUMO_FLM_EAGER", False)

    # Whisper
    whisper_model: str = os.environ.get("SUMO_WHISPER_MODEL") or "small"
    whisper_device: str = os.environ.get("SUMO_WHISPER_DEVICE") or "auto"
    whisper_compute: str = os.environ.get("SUMO_WHISPER_COMPUTE") or "auto"
    language: str | None = (os.environ.get("SUMO_LANGUAGE") or "").strip() or None

    # Capture
    sample_rate: int = 16000
    them_label: str = os.environ.get("SUMO_THEM_LABEL") or "Participants"
    me_label: str = os.environ.get("SUMO_ME_LABEL") or "Me"
    min_chunk_s: float = _float("SUMO_MIN_CHUNK_S", 12.0)
    max_chunk_s: float = _float("SUMO_MAX_CHUNK_S", 40.0)
    silence_rms: float = _float("SUMO_SILENCE_RMS", 0.004)
    keep_audio: bool = _bool("SUMO_KEEP_AUDIO", True)
    auto_record: bool = _bool("SUMO_AUTO_RECORD", False)

    # Server
    host: str = os.environ.get("SUMO_HOST") or "127.0.0.1"
    port: int = _int("SUMO_PORT", 8808)

    # Embeddings (optional; search degrades to keyword-only without it)
    embed_model: str = os.environ.get("SUMO_EMBED_MODEL") or ""

    @property
    def flm_base_url(self) -> str:
        return f"http://127.0.0.1:{self.flm_port}/v1"

    @property
    def local_base_urls(self) -> list[str]:
        """Local servers to try, in order of preference.

        Comma-separated, so an NPU runtime can be preferred over a GPU one
        without having to edit .env whenever the first is not running.
        """
        return [u.strip().rstrip("/") for u in self.local_base_url.split(",") if u.strip()]

    @property
    def local_models(self) -> list[str]:
        """Model pinned per server, positionally. Blank means 'whatever is loaded'.

        The same model has different names on different runtimes
        (``gemma4-it:e4b`` on FastFlowLM, ``google/gemma-4-e4b`` on LM Studio),
        so one name cannot serve both.
        """
        return [m.strip() for m in self.local_model.split(",")]

    @property
    def db_path(self) -> Path:
        return self.home / "sumo.db"

    @property
    def audio_dir(self) -> Path:
        return self.home / "audio"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
