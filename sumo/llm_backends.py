"""Pluggable LLM backends.

Two of them, same interface:

* ``LocalBackend``     - any OpenAI-compatible server: LM Studio, Ollama,
  llama.cpp's server, vLLM. Nothing leaves the machine.
* ``AnthropicBackend`` - the Claude API, for when quality matters more than
  privacy or you have no local model loaded.

The important difference is context size. Claude has room for a whole day of
transcripts; an 8B model running locally usually has 8-32k tokens. Each backend
reports ``max_input_chars`` so the caller can split work to fit instead of
silently overflowing the window - which, on a local model, shows up as a summary
that quietly ignores the first half of the meeting.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from .config import settings


class LLMUnavailable(RuntimeError):
    """No usable model: no credentials, or no local server listening."""


class Backend(Protocol):
    name: str
    max_input_chars: int

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int = 8000,
        json_schema: dict | None = None,
        cache: bool = True,
    ) -> str: ...

    def ready(self) -> bool: ...

    def describe(self) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- local


class LocalBackend:
    """Talks to an OpenAI-compatible chat endpoint over loopback.

    Uses urllib rather than an HTTP library so that running fully offline adds no
    dependency at all.
    """

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        context_tokens: int = 0,
        timeout: float = 0,
    ) -> None:
        self.base_url = (base_url or settings.local_base_url).rstrip("/")
        self.configured_model = model or settings.local_model
        self._model: str | None = self.configured_model or None
        self.context_tokens = context_tokens or settings.local_context or 8192
        self.timeout = timeout or settings.local_timeout
        self._probe_error = ""
        # Set when a server accepts response_format and then ignores it.
        self._ignores_schema = False

    @property
    def name(self) -> str:
        return f"local:{self._model or self.configured_model or 'auto'}"

    @property
    def max_input_chars(self) -> int:
        """Leave a third of the window for the reply, then convert to characters.

        ~3 characters per token is deliberately pessimistic; non-English text
        tokenizes worse than English and overflowing is worse than splitting.
        """
        usable = max(1024, int(self.context_tokens * 0.6))
        return usable * 3

    # -- discovery

    def _get(self, path: str, timeout: float = 5.0) -> Any:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")

    def list_models(self) -> list[dict]:
        """Prefer LM Studio's richer endpoint; fall back to the OpenAI one.

        `/v1/models` returns only ids. LM Studio also serves `/api/v0/models`,
        which reports the loaded context window and whether a model is actually
        in memory - worth having, and harmless when the server is something else.
        """
        for path, root in (("/../api/v0/models", "v0"), ("/models", "v1")):
            try:
                url = (
                    self.base_url.rsplit("/v1", 1)[0] + "/api/v0/models"
                    if root == "v0"
                    else self.base_url + "/models"
                )
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode() or "{}")
                entries = data.get("data") if isinstance(data, dict) else None
                if isinstance(entries, list) and entries:
                    return entries
            except Exception as exc:
                self._probe_error = f"{type(exc).__name__}: {exc}"
        return []

    @staticmethod
    def _is_chat_model(entry: dict) -> bool:
        kind = str(entry.get("type", "")).lower()
        if kind in {"embeddings", "embedding"}:
            return False
        if kind and kind not in {"llm", "vlm"}:
            return False
        return "embed" not in str(entry.get("id", "")).lower()

    def resolve_model(self) -> str | None:
        """Use the configured model, else whatever the server has loaded."""
        if self._model:
            return self._model
        entries = self.list_models()
        # A model already in memory beats one that would have to be loaded.
        ordered = sorted(
            (e for e in entries if self._is_chat_model(e)),
            key=lambda e: 0 if str(e.get("state", "")).lower() == "loaded" else 1,
        )
        for entry in ordered:
            model_id = entry.get("id")
            if not model_id:
                continue
            self._model = model_id
            if not settings.local_context:  # 0 means "ask the server"
                for key in ("loaded_context_length", "max_context_length", "context_length"):
                    value = entry.get(key)
                    if isinstance(value, int) and value > 0:
                        # Servers happily report windows far larger than the
                        # machine can process quickly - prompt time grows with
                        # context, and the KV cache has to fit in RAM.
                        self.context_tokens = min(value, settings.local_context_cap)
                        break
            return self._model
        return None

    def ready(self) -> bool:
        """Whether this server can actually answer right now.

        A pinned SUMO_LOCAL_MODEL short-circuits resolve_model(), which never
        touches the network - so without a probe a stopped server looks healthy
        and nothing ever falls back to the next one.
        """
        if self.resolve_model() is None:
            return False
        if not self.configured_model:
            return True  # resolve_model() reached the server to find that name
        if not self.list_models():
            self._probe_error = self._probe_error or "server not answering"
            return False
        return True

    def describe(self) -> dict[str, Any]:
        # ready() probes the server; resolve_model() alone would report a pinned
        # model as present even when nothing is listening.
        ok = self.ready()
        return {
            "provider": "local",
            "base_url": self.base_url,
            "model": self.resolve_model(),
            "context_tokens": self.context_tokens,
            "ready": ok,
            "error": "" if ok else (self._probe_error or "no model loaded"),
        }

    # -- completion

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int = 8000,
        json_schema: dict | None = None,
        cache: bool = True,
    ) -> str:
        model = self.resolve_model()
        if model is None:
            raise LLMUnavailable(
                f"No local model is answering at {self.base_url}. "
                "In LM Studio: Developer tab -> Start Server, and load a model. "
                "Then re-run. (Ollama: 'ollama serve' and set SUMO_LOCAL_BASE_URL"
                "=http://localhost:11434/v1)"
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": min(max_tokens, max(512, int(self.context_tokens * 0.35))),
            "temperature": 0.2,
            "stream": False,
        }
        # Once a server has shown it ignores response_format, stop paying for the
        # round trip that proves it again: ask for the shape in words up front.
        if json_schema is not None and self._ignores_schema:
            payload["messages"] = _nudge_json(payload["messages"], json_schema)
        elif json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": json_schema},
            }

        try:
            text = self._post_chat(payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:400]
            # Plenty of local servers reject response_format, or the loaded model
            # has no grammar support. Ask for JSON in words instead.
            if json_schema is not None:
                payload.pop("response_format", None)
                payload["messages"] = _nudge_json(payload["messages"], json_schema)
                return self._post_chat(payload)
            raise LLMUnavailable(f"Local model returned HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMUnavailable(
                f"Could not reach the local model at {self.base_url} ({exc.reason}). "
                "Is the LM Studio server running?"
            ) from exc

        # A server can also accept response_format and then ignore it - FastFlowLM
        # does. That is worse than rejecting it, because the reply is valid JSON
        # of the model's own invention, so nothing raises and the caller quietly
        # renders whichever fields it recognises: a summary stripped to its title.
        # Check the shape we asked for, and if it is wrong, ask again in words.
        if json_schema is not None and _missing_schema_keys(text, json_schema):
            if "response_format" in payload:
                self._ignores_schema = True
            payload.pop("response_format", None)
            payload["messages"] = _nudge_json(payload["messages"], json_schema)
            try:
                retry = self._post_chat(payload)
            except urllib.error.URLError:
                return text
            # Keep whichever attempt actually carried the required keys.
            return text if _missing_schema_keys(retry, json_schema) else retry
        return text

    def _post_chat(self, payload: dict) -> str:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                # LM Studio ignores this; vLLM and others may require it.
                "Authorization": f"Bearer {settings.local_api_key or 'local'}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        choices = data.get("choices") or []
        if not choices:
            raise LLMUnavailable(f"Local model returned no choices: {str(data)[:200]}")
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        if not text and message.get("reasoning_content"):
            # Some reasoning models put everything in reasoning_content when they
            # run out of room before writing an answer.
            raise LLMUnavailable(
                "The local model spent its whole budget on reasoning and produced no "
                "answer. Try a larger max context, or a non-reasoning model."
            )
        return text.strip()


def _missing_schema_keys(text: str, schema: dict) -> list[str]:
    """Which required top-level keys the reply failed to provide.

    Unparseable text counts as missing everything: the retry costs one call and
    a wrong shape costs the user their summary.
    """
    required = schema.get("required") or []
    if not required:
        return []
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
        body = re.sub(r"```\s*$", "", body).strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", body, re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        return list(required)
    return [k for k in required if k not in data]


def _nudge_json(messages: list[dict], schema: dict) -> list[dict]:
    """Fallback for servers without structured-output support."""
    out = list(messages)
    out[-1] = {
        **out[-1],
        "content": (
            f"{out[-1]['content']}\n\n"
            "Reply with a single JSON object and nothing else - no prose, no code "
            "fences. It must match this JSON schema exactly:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        ),
    }
    return out


# --------------------------------------------------------------------------- anthropic


class AnthropicBackend:
    """The Claude API."""

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str = "") -> None:
        self.model = model or settings.model
        self._client = None

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    @property
    def max_input_chars(self) -> int:
        return 400_000  # a fraction of the 1M-token window; plenty for any meeting

    def client(self):
        if self._client is None:
            import anthropic

            self._client = (
                anthropic.Anthropic(api_key=settings.api_key)
                if settings.api_key
                else anthropic.Anthropic()
            )
        return self._client

    def ready(self) -> bool:
        """Credentials must actually resolve.

        The SDK builds a client happily with none and only fails at request time,
        so constructing one proves nothing.
        """
        try:
            c = self.client()
        except Exception:
            return False
        if getattr(c, "api_key", None) or getattr(c, "auth_token", None):
            return True
        if getattr(c, "credentials", None):
            return True
        from pathlib import Path

        profiles = Path.home() / ".config" / "anthropic"
        return profiles.exists() and any(profiles.iterdir())

    def describe(self) -> dict[str, Any]:
        ok = self.ready()
        return {
            "provider": "anthropic",
            "model": self.model,
            "ready": ok,
            "error": "" if ok else "no API key or stored profile",
        }

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int = 16000,
        json_schema: dict | None = None,
        cache: bool = True,
    ) -> str:
        import anthropic

        if not self.ready():
            raise LLMUnavailable(NO_CREDENTIALS)

        c = self.client()
        output_config: dict[str, Any] = {"effort": settings.effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "output_config": output_config,
        }
        if cache:
            kwargs["cache_control"] = {"type": "ephemeral"}

        last_exc: Exception | None = None
        message = None
        for mode in ("beta", "plain"):
            try:
                if mode == "beta":
                    with c.beta.messages.stream(
                        betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs
                    ) as stream:
                        message = stream.get_final_message()
                else:
                    with c.messages.stream(**kwargs) as stream:
                        message = stream.get_final_message()
                break
            except TypeError as exc:
                # Only "unexpected keyword argument" means this SDK predates the
                # fallbacks parameter. Anything else is a real error.
                if mode == "beta" and "unexpected keyword" in str(exc):
                    last_exc = exc
                    continue
                raise
            except (anthropic.BadRequestError, anthropic.NotFoundError) as exc:
                last_exc = exc
                if mode == "beta":
                    continue
                raise
        if message is None:  # pragma: no cover - defensive
            raise last_exc or RuntimeError("Claude request failed")

        if getattr(message, "stop_reason", None) == "refusal":
            details = getattr(message, "stop_details", None)
            reason = getattr(details, "explanation", None) or "the request was declined"
            raise LLMUnavailable(f"Claude declined this request: {reason}")

        return "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        ).strip()


NO_CREDENTIALS = (
    "No Anthropic credentials found. Either set ANTHROPIC_API_KEY in .env, or "
    "switch to a local model: set SUMO_LLM_PROVIDER=local and start the LM Studio "
    "server (Developer tab -> Start Server)."
)


# --------------------------------------------------------------------------- selection

_backend: Backend | None = None


def get_backend(refresh: bool = False) -> Backend:
    """Pick a backend according to SUMO_LLM_PROVIDER.

    'auto' prefers a local server when one is actually answering, so the common
    case - LM Studio running, no API key - needs no configuration at all.
    """
    global _backend
    if _backend is not None and not refresh:
        return _backend

    provider = (settings.llm_provider or "auto").lower()
    if provider == "local":
        _backend = _pick_local()
    elif provider == "anthropic":
        _backend = AnthropicBackend()
    else:
        local = _pick_local()
        if local.ready():
            _backend = local
        else:
            remote = AnthropicBackend()
            _backend = remote if remote.ready() else local
    return _backend


def _local_candidates() -> list[LocalBackend]:
    urls = settings.local_base_urls or [""]
    models = settings.local_models
    return [
        LocalBackend(base_url=url, model=models[i] if i < len(models) else "")
        for i, url in enumerate(urls)
    ]


def _pick_local() -> LocalBackend:
    """First configured local server that is actually answering.

    Falling back matters when the preferred runtime is an NPU server that is not
    always running: the GPU one takes over instead of the whole thing failing.
    """
    candidates = _local_candidates()
    for backend in candidates:
        if backend.ready():
            return backend
    # None ready: return the preferred one so its error message is the one shown.
    return candidates[0]


def describe_all() -> dict[str, Any]:
    candidates = [b.describe() for b in _local_candidates()]
    remote = AnthropicBackend().describe()
    active = get_backend(refresh=True)
    return {
        "active": active.name,
        "provider_setting": settings.llm_provider or "auto",
        # The first entry is the preferred server; the rest are fallbacks.
        "local": candidates[0],
        "local_candidates": candidates,
        "anthropic": remote,
    }


_snapshot: tuple[float, dict[str, Any]] | None = None
_refreshing = threading.Lock()


def status_snapshot(max_age: float = 30.0) -> dict[str, Any]:
    """describe_all() for pollers, with a short memory.

    The web UI polls /api/status every few seconds, and every call used to
    re-probe every configured backend from scratch. A refused loopback
    connection costs ~2s on Windows and the sweep makes four of them, so the
    endpoint took ~20s - long enough that callers with ordinary timeouts gave
    up and concluded the daemon was dead, which left the page unable to tell
    whether a recording was running.

    Backends do not come and go second by second, so a few seconds of
    staleness costs nothing. Work that actually needs a model still goes
    through get_backend() and probes for real.
    """
    cached = _snapshot
    if cached is not None and time.monotonic() - cached[0] < max_age:
        return cached[1]
    if cached is not None:
        # Expired, but a 20s wait is worse than a 20s-old answer. Hand back
        # what we have and let one background sweep catch it up, so only the
        # very first caller of all ever blocks.
        _refresh_in_background()
        return cached[1]
    return _sweep()


def _sweep() -> dict[str, Any]:
    global _snapshot
    data = describe_all()
    data["available"] = bool(
        data["anthropic"].get("ready")
        or any(c.get("ready") for c in data["local_candidates"])
    )
    # Stamped on completion, not on entry: the sweep itself can take ~20s, so
    # a start-time stamp would leave every snapshot born older than its own
    # TTL and the cache would never once be read.
    _snapshot = (time.monotonic(), data)
    return data


def _refresh_in_background() -> None:
    """One sweep at a time; extra pollers just keep reading the stale value."""
    if not _refreshing.acquire(blocking=False):
        return

    def run() -> None:
        try:
            _sweep()
        except Exception:
            pass
        finally:
            _refreshing.release()

    threading.Thread(target=run, name="llm-probe", daemon=True).start()


def invalidate_snapshot() -> None:
    """Drop the cached sweep, so a backend that just came up shows at once."""
    global _snapshot
    _snapshot = None
