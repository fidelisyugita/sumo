"""Start FastFlowLM when the NPU is wanted, and stop it when it is not.

sumo talks to FLM as an ordinary OpenAI-compatible server; nothing here is
required for that. What this module does is spare you starting it by hand,
because a local server that is not running is indistinguishable from one that
does not exist - sumo would quietly fall back to the next backend and the NPU
would sit idle.

The reason it is lazy rather than always-on: serving costs ~9 GB of RAM for the
whole time, idle or not. That is the weights, not the KV cache, so there is
nothing to tune - measured here, `-c 4096` saved 600 MB against `-c 32768` and
nothing else moved. Idle CPU, by contrast, is already nil: 0.03 CPU-seconds
over 30 idle seconds. So the only lever that exists is whether the process is
running at all, and `ensure_up` + the idle reaper make that follow demand
instead of uptime. Waking it costs ~22s, paid once per idle period rather than
once per request.

Only ever starts a server sumo is configured to use, and only stops one it
started itself.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

from .config import settings

PID_FILE = "flm.pid"

# Guards starting and stopping, so two concurrent requests wake one server
# between them rather than racing to launch two.
_lock = threading.RLock()
_last_use = 0.0
_in_flight = 0
_reaper: threading.Thread | None = None


def _exe() -> Path | None:
    if settings.flm_exe:
        path = Path(settings.flm_exe).expanduser()
        return path if path.exists() else None
    found = shutil.which("flm")
    if found:
        return Path(found)
    default = Path(r"C:\Program Files\flm\flm.exe")
    return default if default.exists() else None


def _env(exe: Path) -> dict[str, str]:
    """Set FLM's paths explicitly rather than inheriting them.

    FLM_MODEL_PATH decides where it looks for models, and an inherited value can
    be wrong - a stale one pointing at C:\\WINDOWS\\system32\\config\\systemprofile
    makes it exit 1 with "Access is denied" before it serves anything. Assign,
    never setdefault. The path is the *parent* of models/, because the
    model_path in FLM's own config is relative to it.
    """
    env = dict(os.environ)
    env["FLM_MODEL_PATH"] = str(Path(settings.flm_home).expanduser())
    for var, name in (("FLM_MODELINFO_PATH", "model_info.json"), ("FLM_CONFIG_PATH", "model_list.json")):
        shipped = exe.parent / name
        if shipped.exists():
            env[var] = str(shipped)
    return env


def is_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{settings.flm_base_url}/models", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def autostart(wait_s: float = 90.0) -> dict:
    """Start FLM if it is configured, wanted, and not already running."""
    if not settings.flm_model:
        return {"started": False, "reason": "SUMO_FLM_MODEL not set"}
    if is_up():
        return {"started": False, "reason": "already running"}

    exe = _exe()
    if exe is None:
        return {"started": False, "reason": "flm.exe not found (set SUMO_FLM_EXE)"}

    creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(
            [str(exe), "serve", settings.flm_model, "--port", str(settings.flm_port)],
            env=_env(exe),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creation,
        )
    except OSError as exc:
        return {"started": False, "reason": f"could not launch {exe}: {exc}"}

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {"started": False, "reason": f"flm exited with code {proc.returncode}"}
        if is_up(timeout=1.0):
            _write_pid(proc.pid)
            return {"started": True, "pid": proc.pid, "model": settings.flm_model}
        time.sleep(1.0)
    return {"started": False, "reason": f"no response at {settings.flm_base_url} after {wait_s:.0f}s"}


def _write_pid(pid: int) -> None:
    settings.ensure_dirs()
    (settings.home / PID_FILE).write_text(json.dumps({"pid": pid, "port": settings.flm_port}))


def stop_if_ours() -> bool:
    """Stop FLM only if this is the process sumo started."""
    path = settings.home / PID_FILE
    try:
        pid = int(json.loads(path.read_text())["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return False

    stopped = False
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                check=False, capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            os.kill(pid, 15)
        stopped = True
    except OSError:
        stopped = False
    path.unlink(missing_ok=True)
    return stopped


# --------------------------------------------------------------------------- on demand


def note_use() -> None:
    """Record that something wanted the NPU just now."""
    global _last_use
    _last_use = time.monotonic()


@contextlib.contextmanager
def active() -> Iterator[None]:
    """Hold the runtime open for the length of one request.

    The idle timer alone is not enough: a single long summary can run past it
    with no new call to refresh the clock, and being killed mid-answer is a
    worse failure than holding the RAM a few minutes longer.
    """
    global _in_flight
    with _lock:
        _in_flight += 1
        note_use()
    try:
        yield
    finally:
        with _lock:
            _in_flight -= 1
            note_use()


def ensure_up(wait_s: float = 90.0) -> dict:
    """Start FLM because something needs a model now, and arm the idle timer.

    Idempotent and serialized: concurrent callers wait for one start rather than
    launching a second server onto the same port.
    """
    with _lock:
        note_use()
        if not settings.flm_model:
            return {"started": False, "reason": "SUMO_FLM_MODEL not set"}
        result = autostart(wait_s=wait_s)
        if result.get("started"):
            _arm_reaper()
        return result


def _arm_reaper() -> None:
    """Run one idle timer at a time, and only while there is something to stop."""
    global _reaper
    if settings.flm_idle_s <= 0:
        return
    if _reaper is not None and _reaper.is_alive():
        return
    _reaper = threading.Thread(target=_reap_when_idle, name="flm-idle", daemon=True)
    _reaper.start()


def _reap_when_idle() -> None:
    idle = settings.flm_idle_s
    tick = min(30.0, max(1.0, idle / 4))
    while True:
        time.sleep(tick)
        with _lock:
            if _in_flight:
                continue
            if time.monotonic() - _last_use < idle:
                continue
            stop_if_ours()
            return


def status() -> dict:
    """What the NPU runtime is doing, for `sumo status` and the web UI."""
    if not settings.flm_model:
        return {"configured": False}
    up = is_up(timeout=1.0)
    idle_for = time.monotonic() - _last_use if _last_use else None
    return {
        "configured": True,
        "model": settings.flm_model,
        "base_url": settings.flm_base_url,
        "running": up,
        "ours": (settings.home / PID_FILE).exists(),
        "mode": "eager" if settings.flm_eager else "on demand",
        "idle_timeout_s": settings.flm_idle_s,
        "idle_for_s": round(idle_for, 1) if idle_for is not None else None,
        "in_flight": _in_flight,
    }
