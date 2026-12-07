"""The NPU runtime should follow demand, not uptime.

Serving costs ~9 GB of RAM whether or not a request is in flight, so the whole
point of these tests is that nothing starts it until a job needs a model, and
that it is stopped again once no job does.
"""

from __future__ import annotations

import time

import pytest

from sumo import flm, llm
from sumo.config import settings


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def npu(monkeypatch):
    """A configured runtime whose start/stop are recorded instead of performed."""
    # A reaper left running by an earlier test would otherwise fire into this
    # one and stop a runtime it knows nothing about.
    _wait_for(lambda: flm._reaper is None or not flm._reaper.is_alive(), timeout=5.0)

    monkeypatch.setattr(settings, "flm_model", "test:4b")
    monkeypatch.setattr(settings, "flm_idle_s", 0.2)
    calls = {"started": 0, "stopped": 0}

    monkeypatch.setattr(
        flm, "autostart",
        lambda wait_s=90.0: (calls.__setitem__("started", calls["started"] + 1)
                             or {"started": True, "pid": 1234, "model": settings.flm_model}),
    )
    monkeypatch.setattr(
        flm, "stop_if_ours",
        lambda: (calls.__setitem__("stopped", calls["stopped"] + 1) or True),
    )
    # The backend re-probe after a start would otherwise reach for real sockets.
    monkeypatch.setattr(llm, "get_backend", lambda refresh=False: None)
    monkeypatch.setattr(flm, "_reaper", None)
    monkeypatch.setattr(flm, "_in_flight", 0)
    yield calls
    _wait_for(lambda: flm._reaper is None or not flm._reaper.is_alive(), timeout=5.0)


def test_unconfigured_runtime_is_never_started(monkeypatch):
    monkeypatch.setattr(settings, "flm_model", "")
    started = []
    monkeypatch.setattr(flm, "autostart", lambda **kw: started.append(1) or {})
    assert flm.ensure_up()["started"] is False
    assert started == []
    # llm.wake() must still be usable as a context manager with no NPU at all.
    with llm.wake():
        pass
    assert started == []


def test_wake_starts_it_and_the_idle_timer_stops_it(npu):
    with llm.wake():
        assert npu["started"] == 1
        # Held for the whole job, however far past the idle timeout it runs.
        time.sleep(0.6)
        assert npu["stopped"] == 0, "runtime was reaped while a job was using it"
    assert _wait_for(lambda: npu["stopped"] == 1), "idle runtime was never released"


def test_one_reaper_while_the_job_runs(npu):
    with llm.wake():
        first = flm._reaper
        with llm.wake():
            assert flm._reaper is first, "a nested wake armed another idle timer"
        assert npu["stopped"] == 0, "the inner wake released a runtime still in use"


def test_idle_timer_is_optional(npu, monkeypatch):
    """SUMO_FLM_IDLE_S=0 keeps it up: the eager trade, made explicit."""
    monkeypatch.setattr(settings, "flm_idle_s", 0)
    with llm.wake():
        assert flm._reaper is None
    time.sleep(0.4)
    assert npu["stopped"] == 0


def test_status_page_does_not_wake_the_npu(npu, monkeypatch):
    """Looking at sumo must not cost 9 GB and twenty seconds."""
    monkeypatch.undo()  # restore the real get_backend for describe_all
    monkeypatch.setattr(settings, "flm_model", "test:4b")
    started = []
    monkeypatch.setattr(flm, "autostart", lambda **kw: started.append(1) or {})
    llm.describe_all()
    llm.available()
    llm.backend_name()
    assert started == []
