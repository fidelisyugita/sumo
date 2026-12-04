"""Core tests: storage, chunking, search, rendering. No audio hardware, no network calls."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("SUMO_HOME", tempfile.mkdtemp(prefix="sumo-test-"))

from sumo import db, llm, search  # noqa: E402
from sumo.audio import Chunker, _resample_linear, _to_mono_float32  # noqa: E402
from sumo.config import settings  # noqa: E402
from sumo.detect import Window, clean_title, detect  # noqa: E402


@pytest.fixture(scope="module")
def meeting() -> int:
    settings.ensure_dirs()
    mid = db.create_meeting("test-0001", "Launch planning", "Microsoft Teams")
    db.add_segments(
        mid,
        [
            {"start_s": 0.0, "end_s": 4.0, "source": "mic", "speaker": "Me",
             "text": "Can we still hit the Friday launch date?", "lang": "en"},
            {"start_s": 4.5, "end_s": 9.0, "source": "system", "speaker": "Participants",
             "text": "The backend is ready but the billing migration is not.", "lang": "en"},
            {"start_s": 9.5, "end_s": 14.0, "source": "system", "speaker": "Participants",
             "text": "I suggest we move the launch to Tuesday instead.", "lang": "en"},
            {"start_s": 14.5, "end_s": 18.0, "source": "mic", "speaker": "Me",
             "text": "Agreed, Tuesday it is. I will tell the support team.", "lang": "en"},
            {"start_s": 20.0, "end_s": 24.0, "source": "system", "speaker": "Participants",
             "text": "Completely unrelated chatter about the office coffee machine.", "lang": "en"},
        ],
    )
    db.finish_meeting(mid, 24.0, status="ready")
    return mid


# --------------------------------------------------------------------------- storage


def test_meeting_roundtrip(meeting):
    row = db.get_meeting("test-0001")
    assert row is not None
    assert row["title"] == "Launch planning"
    assert db.get_meeting(meeting)["id"] == meeting
    assert db.segment_count(meeting) == 5
    assert db.dominant_language(meeting) == "en"


def test_blank_segments_are_dropped(meeting):
    added = db.add_segments(meeting, [{"start_s": 1, "end_s": 2, "source": "mic",
                                       "speaker": "Me", "text": "   "}])
    assert added == 0


def test_documents_upsert(meeting):
    db.put_document(meeting, "summary", "source", "# First", data={"tldr": "a"})
    db.put_document(meeting, "summary", "source", "# Second", data={"tldr": "b"})
    doc = db.get_document(meeting, "summary", "source")
    assert doc["content"] == "# Second"
    assert len(db.list_documents(meeting)) == 1


def test_action_items(meeting):
    db.replace_action_items(meeting, [
        {"text": "Tell the support team", "owner": "Me", "due": ""},
        {"text": "", "owner": "ignored", "due": ""},  # blank is skipped
    ])
    items = db.get_action_items(meeting)
    assert len(items) == 1
    db.set_action_done(int(items[0]["id"]), True)
    assert db.get_action_items(meeting, only_open=True) == []


# --------------------------------------------------------------------------- search


def test_keyword_search_finds_the_decision(meeting):
    hits = search.search("launch date Tuesday", meeting_id=meeting, limit=3)
    assert hits, "expected keyword matches"
    assert any("Tuesday" in h.text for h in hits)


def test_search_survives_punctuation(meeting):
    # FTS5 MATCH would raise on raw punctuation if the query were not sanitized.
    assert search.search('what about "billing" -- migration?', meeting_id=meeting) is not None


def test_search_empty_query_is_safe(meeting):
    assert search.search("!!!", meeting_id=meeting) == []


def test_vectors_from_another_model_are_ignored(meeting):
    # Two embedding models can share a dimension while having unrelated vector
    # spaces, so stale rows must be excluded by model name, not just by size.
    import numpy as np

    seg = db.get_segments(meeting)[0]
    bogus = np.ones(384, dtype=np.float32)
    with db.tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (segment_id, model, dim, vec) VALUES (?,?,?,?)",
            (int(seg["id"]), "some-other-model", 384, bogus.tobytes()),
        )
    hits = search._vector_hits("anything at all", meeting, 10)
    assert all(h[0] != int(seg["id"]) for h in hits)


def test_excerpts_carry_citation_tags(meeting):
    hits = search.search("billing migration", meeting_id=meeting, limit=2)
    text = search.excerpts_for(hits)
    assert f"[M{meeting} @ " in text
    assert "Participants:" in text


def test_transcript_rendering(meeting):
    full = search.meeting_transcript(meeting)
    assert full.startswith("[00:00:00] Me:")
    sliced = search.meeting_transcript(meeting, start_s=9.0, end_s=15.0)
    assert "Tuesday" in sliced and "coffee machine" not in sliced
    assert "[" not in search.meeting_transcript(meeting, with_timestamps=False)


def test_format_ts():
    assert search.format_ts(0) == "00:00:00"
    assert search.format_ts(3725) == "01:02:05"
    assert search.format_ts(-5) == "00:00:00"


# --------------------------------------------------------------------------- audio


def test_mono_conversion_and_resampling():
    stereo = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert np.allclose(_to_mono_float32(stereo), [0.5, 0.5])

    tone = np.sin(np.linspace(0, 20 * np.pi, 48000)).astype(np.float32)
    out = _resample_linear(tone, 48000, 16000)
    assert abs(out.size - 16000) <= 1
    assert out.dtype == np.float32
    assert _resample_linear(tone, 16000, 16000) is tone


def test_chunker_cuts_on_silence():
    rate = 16000
    chunker = Chunker(min_chunk_s=1.0, max_chunk_s=5.0, silence_rms=0.01, rate=rate)
    speech = (np.random.default_rng(0).normal(0, 0.2, rate * 2)).astype(np.float32)
    silence = np.zeros(int(rate * 0.6), dtype=np.float32)

    assert chunker.push(speech) == []          # 2s of speech, no pause yet
    chunks = chunker.push(silence)             # the pause closes the chunk
    assert len(chunks) == 1
    start, samples = chunks[0]
    assert start == 0
    assert samples.size == speech.size + silence.size


def test_chunker_force_cuts_at_max():
    rate = 16000
    chunker = Chunker(min_chunk_s=1.0, max_chunk_s=2.0, silence_rms=0.0001, rate=rate)
    loud = (np.random.default_rng(1).normal(0, 0.3, rate * 5)).astype(np.float32)
    chunks = chunker.push(loud)
    assert len(chunks) == 2                    # 5s of unbroken speech -> two 2s cuts
    assert all(c[1].size == rate * 2 for c in chunks)
    assert chunker.flush() is not None         # 1s remainder


def test_chunker_rejects_silence():
    chunker = Chunker(1.0, 5.0, 0.01)
    assert not chunker.has_voice(np.zeros(16000, dtype=np.float32))
    assert chunker.has_voice(np.full(16000, 0.3, dtype=np.float32))
    assert not chunker.has_voice(np.zeros(0, dtype=np.float32))


def test_chunk_timestamps_are_continuous():
    rate = 16000
    chunker = Chunker(min_chunk_s=1.0, max_chunk_s=1.0, silence_rms=0.0001, rate=rate)
    audio = (np.random.default_rng(2).normal(0, 0.3, rate * 4)).astype(np.float32)
    chunks = chunker.push(audio)
    starts = [c[0] for c in chunks]
    assert starts == [0, rate, rate * 2, rate * 3]


# --------------------------------------------------------------------------- detection


def test_detects_teams_call():
    signal = detect([Window("Weekly sync | Microsoft Teams", "ms-teams.exe")])
    assert signal is not None
    assert signal.app == "Microsoft Teams"
    assert signal.title == "Weekly sync"


def test_detects_google_meet_tab():
    signal = detect([Window("Meet - abc-defg-hij - Google Chrome", "chrome.exe")])
    assert signal is not None
    assert "Meet" in signal.app


def test_teams_chat_window_is_not_a_meeting():
    # Teams appends "| Microsoft Teams" to every window, including the chat list.
    assert detect([Window("Chat | Muh Iqbal | Hubexo | Microsoft Teams", "ms-teams.exe")]) is None
    assert detect([Window("Calendar | Microsoft Teams", "ms-teams.exe")]) is None


def test_ignores_ordinary_windows():
    assert detect([Window("Inbox - Outlook", "outlook.exe"),
                   Window("README.md - VS Code", "code.exe")]) is None


def test_title_cleaning():
    assert clean_title("(3) Weekly sync | Microsoft Teams") == "Weekly sync"
    assert clean_title("Budget review — Google Chrome") == "Budget review"
    assert clean_title("Standalone") == "Standalone"


# --------------------------------------------------------------------------- rendering


def test_summary_markdown_rendering():
    out = llm.summary_markdown({
        "title": "Launch planning",
        "tldr": "Launch moved to Tuesday.",
        "key_points": ["Backend ready", "Billing migration incomplete"],
        "decisions": ["Ship Tuesday"],
        "action_items": [{"text": "Tell support", "owner": "Me", "due": "Monday"}],
        "open_questions": [],
        "topics": ["launch", "billing"],
    })
    assert "# Launch planning" in out
    assert "- [ ] Tell support" in out
    assert "_(Me — Monday)_" in out
    assert "Open questions" not in out      # empty sections are omitted
    assert "launch, billing" in out


def test_empty_action_items_do_not_render_a_heading():
    # Local models often emit placeholder entries to satisfy a strict schema.
    out = llm.summary_markdown({
        "title": "T", "tldr": "x", "key_points": [], "decisions": [],
        "action_items": [{"text": "  ", "owner": "", "due": ""}, {}],
        "open_questions": [], "topics": [],
    })
    assert "Action items" not in out
    assert "- [ ]" not in out


def test_translation_chunking_splits_on_paragraphs():
    text = "\n\n".join(f"Paragraph {i} " + "x" * 400 for i in range(60))
    parts = llm._split_for_translation(text, limit=2000)
    assert len(parts) > 1
    assert all(len(p) <= 2600 for p in parts)
    # No content is lost in the split.
    assert sum(p.count("Paragraph") for p in parts) == 60


def test_context_splitter_keeps_everything():
    text = "".join(f"line {i}\n" for i in range(5000))
    parts = llm._split_for_context(text, limit=1000)
    assert len(parts) > 1
    assert "".join(parts) == text
