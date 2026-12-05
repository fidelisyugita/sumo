"""Start FastFlowLM alongside the daemon, so the NPU is there by default.

sumo talks to FLM as an ordinary OpenAI-compatible server; nothing here is
required for that. What this module does is spare you starting it by hand,
because a local server that is not running is indistinguishable from one that
does not exist - sumo would quietly fall back to the next backend and the NPU
would sit idle.

Only ever starts a server sumo is configured to use, and only stops one it
started itself.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import settings

PID_FILE = "flm.pid"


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
