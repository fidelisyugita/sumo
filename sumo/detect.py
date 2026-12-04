"""Best-effort detection of an in-progress meeting from open windows.

Used for two things: naming a recording something better than "Meeting", and
optionally auto-starting/stopping capture. Detection is heuristic by nature -
window titles differ by app version and UI language - so the pattern table is
user-editable at ``~/.sumo/meeting_patterns.json``.

Capture itself never depends on this: it records whatever the speakers play.
"""

from __future__ import annotations

import ctypes
import json
import platform
import re
from dataclasses import dataclass
from typing import Iterable

from .config import settings

# (app name, process-name hints, title regex that implies an *active* call)
DEFAULT_PATTERNS: list[dict] = [
    {
        "app": "Microsoft Teams",
        "process": ["teams.exe", "ms-teams.exe"],
        "title": r"\|\s*Microsoft Teams\s*$|Microsoft Teams\s*\|",
        # Teams tacks "| Microsoft Teams" onto every window, so the title alone
        # cannot tell a call from the chat list. Rule out the known sections.
        "exclude": r"^\s*(Chat|Activity|Calendar|Files|Teams|Calls|Apps|Store|Help|Search|Settings)\s*\|",
    },
    {"app": "Zoom", "process": ["zoom.exe"], "title": r"^Zoom (Meeting|Webinar)|Zoom Workplace.*Meeting"},
    {"app": "Google Meet", "process": [], "title": r"Meet\s*[-–—]\s*[a-z]{3}-[a-z]{4}-[a-z]{3}|^Meet\b.*Google Chrome"},
    {"app": "Webex", "process": ["webex.exe", "ciscocollabhost.exe"], "title": r"Cisco Webex (Meetings|Meeting)|Webex\s*\|"},
    {"app": "Slack", "process": ["slack.exe"], "title": r"Huddle\b"},
    {"app": "Discord", "process": ["discord.exe"], "title": r"^#.*\|\s*Discord"},
    {"app": "Google Meet (web)", "process": [], "title": r"\bmeet\.google\.com\b"},
    {"app": "Zoom (web)", "process": [], "title": r"\bzoom\.us/(j|wc)/"},
    {"app": "Teams (web)", "process": [], "title": r"Microsoft Teams.*(Edge|Chrome|Firefox)"},
    {"app": "Whereby / Jitsi", "process": [], "title": r"\b(whereby|jitsi|meet\.jit\.si)\b"},
]

# Noise that shows up in titles and should not become a meeting name.
_TITLE_STRIP = re.compile(
    r"\s*[\|–—-]\s*(Microsoft Teams|Google Chrome|Microsoft​? Edge|Mozilla Firefox|Zoom|Webex|Slack|Discord|Brave)\s*$",
    re.IGNORECASE,
)
_NOTIFY_PREFIX = re.compile(r"^\s*\(\d+\)\s*")


@dataclass
class Window:
    title: str
    process: str


@dataclass
class MeetingSignal:
    app: str
    title: str
    raw_title: str

    def as_dict(self) -> dict:
        return {"app": self.app, "title": self.title, "raw_title": self.raw_title}


def load_patterns() -> list[dict]:
    custom = settings.home / "meeting_patterns.json"
    if custom.exists():
        try:
            data = json.loads(custom.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return DEFAULT_PATTERNS


# --------------------------------------------------------------------------- windows


def _windows_list() -> list[Window]:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]

    results: list[Window] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = ""
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # QUERY_LIMITED_INFORMATION
        if handle:
            try:
                size = wintypes.DWORD(512)
                name = ctypes.create_unicode_buffer(size.value)
                if kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)):
                    proc = name.value.rsplit("\\", 1)[-1].lower()
            finally:
                kernel32.CloseHandle(handle)
        results.append(Window(title=title, process=proc))
        return True

    user32.EnumWindows(enum_proc(callback), 0)
    return results


def list_windows() -> list[Window]:
    """Visible top-level windows. Returns [] on platforms we cannot inspect."""
    if platform.system() == "Windows":
        try:
            return _windows_list()
        except Exception:
            return []
    # macOS needs Accessibility/Screen-Recording permissions and Linux depends on
    # the window manager, so we simply do not guess there.
    return []


# --------------------------------------------------------------------------- matching


def clean_title(raw: str) -> str:
    title = _NOTIFY_PREFIX.sub("", raw).strip()
    for _ in range(2):
        title = _TITLE_STRIP.sub("", title).strip()
    return title or raw.strip()


def detect(windows: Iterable[Window] | None = None) -> MeetingSignal | None:
    """Return the first window that looks like a live meeting, if any."""
    wins = list(windows) if windows is not None else list_windows()
    if not wins:
        return None
    patterns = load_patterns()
    for pattern in patterns:
        title_re = pattern.get("title")
        procs = [p.lower() for p in pattern.get("process", [])]
        compiled = re.compile(title_re, re.IGNORECASE) if title_re else None
        excluded = re.compile(pattern["exclude"], re.IGNORECASE) if pattern.get("exclude") else None
        for win in wins:
            if procs and win.process not in procs:
                continue
            if compiled and not compiled.search(win.title):
                continue
            if excluded and excluded.search(win.title):
                continue
            if not compiled and not procs:
                continue
            return MeetingSignal(
                app=pattern.get("app", "Meeting"),
                title=clean_title(win.title),
                raw_title=win.title,
            )
    return None


def suggest_title(fallback: str = "Meeting") -> tuple[str, str | None]:
    """(title, app) for a recording about to start."""
    signal = detect()
    if signal:
        return signal.title or fallback, signal.app
    return fallback, None
