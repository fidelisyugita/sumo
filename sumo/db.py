"""SQLite storage: meetings, transcript segments, derived documents, embeddings.

One file, no server, WAL mode so the recorder daemon and the MCP server can read
and write concurrently.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
    id          INTEGER PRIMARY KEY,
    uid         TEXT UNIQUE NOT NULL,
    title       TEXT NOT NULL,
    app         TEXT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    duration_s  REAL DEFAULT 0,
    language    TEXT,
    status      TEXT NOT NULL DEFAULT 'recording',
    error       TEXT,
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id          INTEGER PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    start_s     REAL NOT NULL,
    end_s       REAL NOT NULL,
    source      TEXT NOT NULL,
    speaker     TEXT NOT NULL,
    text        TEXT NOT NULL,
    lang        TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segments_meeting ON segments(meeting_id, start_s);

CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text,
    content='segments',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, text) VALUES('delete', old.id, old.text);
    INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS embeddings (
    segment_id  INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vec         BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,
    lang        TEXT NOT NULL,
    model       TEXT,
    content     TEXT,
    data        TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE(meeting_id, kind, lang)
);

CREATE TABLE IF NOT EXISTS action_items (
    id          INTEGER PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    owner       TEXT,
    due         TEXT,
    done        INTEGER NOT NULL DEFAULT 0
);
"""

_local = threading.local()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Per-thread connection. sqlite3 objects are not safe to share across threads."""
    db_path = Path(path) if path else settings.db_path
    existing = getattr(_local, "conn", None)
    if existing is not None and getattr(_local, "path", None) == str(db_path):
        return existing

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    conn.commit()
    _local.conn = conn
    _local.path = str(db_path)
    return conn


@contextmanager
def tx() -> Iterator[sqlite3.Connection]:
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# --------------------------------------------------------------------------- meetings


def create_meeting(uid: str, title: str, app: str | None, started_at: str | None = None) -> int:
    with tx() as conn:
        cur = conn.execute(
            "INSERT INTO meetings (uid, title, app, started_at, status) VALUES (?,?,?,?,'recording')",
            (uid, title, app, started_at or utcnow()),
        )
        return int(cur.lastrowid)


def finish_meeting(meeting_id: int, duration_s: float, status: str = "processing") -> None:
    with tx() as conn:
        conn.execute(
            "UPDATE meetings SET ended_at=?, duration_s=?, status=? WHERE id=?",
            (utcnow(), duration_s, status, meeting_id),
        )


def set_status(meeting_id: int, status: str, error: str | None = None) -> None:
    with tx() as conn:
        conn.execute("UPDATE meetings SET status=?, error=? WHERE id=?", (status, error, meeting_id))


def update_meeting(meeting_id: int, **fields: Any) -> None:
    allowed = {"title", "app", "language", "notes", "status", "duration_s"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    clause = ", ".join(f"{k}=?" for k in sets)
    with tx() as conn:
        conn.execute(f"UPDATE meetings SET {clause} WHERE id=?", (*sets.values(), meeting_id))


def get_meeting(ref: str | int) -> sqlite3.Row | None:
    """Look a meeting up by id, uid, or the aliases 'last' and 'current'.

    'current' is the meeting being recorded right now, which is simply the most
    recent one that has not finished. Resolving the aliases here rather than in
    the CLI means the MCP tools get them too - asking about a meeting in
    progress is a single call, which matters when it is happening live.
    """
    conn = connect()
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        row = conn.execute("SELECT * FROM meetings WHERE id=?", (int(ref),)).fetchone()
        if row:
            return row

    # id DESC breaks ties: two meetings can share a started_at to the second,
    # and without it SQLite is free to return either.
    alias = str(ref).strip().lower()
    if alias in {"last", "latest"}:
        return conn.execute(
            "SELECT * FROM meetings ORDER BY started_at DESC, id DESC LIMIT 1"
        ).fetchone()
    if alias in {"current", "live", "now"}:
        return conn.execute(
            "SELECT * FROM meetings WHERE ended_at IS NULL "
            "ORDER BY started_at DESC, id DESC LIMIT 1"
        ).fetchone()

    return conn.execute("SELECT * FROM meetings WHERE uid=?", (str(ref),)).fetchone()


def list_meetings(limit: int = 50, offset: int = 0, query: str | None = None) -> list[sqlite3.Row]:
    conn = connect()
    if query:
        like = f"%{query}%"
        return conn.execute(
            "SELECT * FROM meetings WHERE title LIKE ? OR app LIKE ? "
            "ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?",
            (like, like, limit, offset),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM meetings ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?", (limit, offset)
    ).fetchall()


def delete_meeting(meeting_id: int) -> None:
    with tx() as conn:
        conn.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))


# --------------------------------------------------------------------------- segments


def add_segments(meeting_id: int, rows: Iterable[dict[str, Any]]) -> int:
    payload = [
        (
            meeting_id,
            float(r["start_s"]),
            float(r["end_s"]),
            r["source"],
            r["speaker"],
            r["text"].strip(),
            r.get("lang"),
            utcnow(),
        )
        for r in rows
        if r.get("text", "").strip()
    ]
    if not payload:
        return 0
    with tx() as conn:
        conn.executemany(
            "INSERT INTO segments (meeting_id, start_s, end_s, source, speaker, text, lang, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            payload,
        )
    return len(payload)


def get_segments(
    meeting_id: int, start_s: float | None = None, end_s: float | None = None
) -> list[sqlite3.Row]:
    conn = connect()
    sql = "SELECT * FROM segments WHERE meeting_id=?"
    args: list[Any] = [meeting_id]
    if start_s is not None:
        sql += " AND end_s >= ?"
        args.append(start_s)
    if end_s is not None:
        sql += " AND start_s <= ?"
        args.append(end_s)
    sql += " ORDER BY start_s, id"
    return conn.execute(sql, args).fetchall()


def segment_count(meeting_id: int) -> int:
    conn = connect()
    row = conn.execute(
        "SELECT COUNT(*) c FROM segments WHERE meeting_id=?", (meeting_id,)
    ).fetchone()
    return int(row["c"]) if row else 0


def dominant_language(meeting_id: int) -> str | None:
    conn = connect()
    row = conn.execute(
        "SELECT lang, COUNT(*) c FROM segments WHERE meeting_id=? AND lang IS NOT NULL "
        "GROUP BY lang ORDER BY c DESC LIMIT 1",
        (meeting_id,),
    ).fetchone()
    return row["lang"] if row else None


# --------------------------------------------------------------------------- documents


def put_document(
    meeting_id: int,
    kind: str,
    lang: str,
    content: str | None,
    data: Any = None,
    model: str | None = None,
) -> None:
    with tx() as conn:
        conn.execute(
            "INSERT INTO documents (meeting_id, kind, lang, model, content, data, created_at)"
            " VALUES (?,?,?,?,?,?,?)"
            " ON CONFLICT(meeting_id, kind, lang) DO UPDATE SET"
            " content=excluded.content, data=excluded.data, model=excluded.model,"
            " created_at=excluded.created_at",
            (
                meeting_id,
                kind,
                lang,
                model,
                content,
                json.dumps(data, ensure_ascii=False) if data is not None else None,
                utcnow(),
            ),
        )


def get_document(meeting_id: int, kind: str, lang: str) -> sqlite3.Row | None:
    conn = connect()
    return conn.execute(
        "SELECT * FROM documents WHERE meeting_id=? AND kind=? AND lang=?",
        (meeting_id, kind, lang),
    ).fetchone()


def list_documents(meeting_id: int) -> list[sqlite3.Row]:
    conn = connect()
    return conn.execute(
        "SELECT kind, lang, model, created_at FROM documents WHERE meeting_id=? ORDER BY kind, lang",
        (meeting_id,),
    ).fetchall()


# --------------------------------------------------------------------------- action items


def replace_action_items(meeting_id: int, items: Iterable[dict[str, Any]]) -> None:
    with tx() as conn:
        conn.execute("DELETE FROM action_items WHERE meeting_id=?", (meeting_id,))
        conn.executemany(
            "INSERT INTO action_items (meeting_id, text, owner, due) VALUES (?,?,?,?)",
            [
                (meeting_id, i.get("text", ""), i.get("owner"), i.get("due"))
                for i in items
                if i.get("text")
            ],
        )


def get_action_items(meeting_id: int | None = None, only_open: bool = False) -> list[sqlite3.Row]:
    conn = connect()
    sql = (
        "SELECT a.*, m.uid, m.title, m.started_at FROM action_items a "
        "JOIN meetings m ON m.id = a.meeting_id"
    )
    args: list[Any] = []
    where = []
    if meeting_id is not None:
        where.append("a.meeting_id=?")
        args.append(meeting_id)
    if only_open:
        where.append("a.done=0")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY m.started_at DESC, a.id"
    return conn.execute(sql, args).fetchall()


def set_action_done(item_id: int, done: bool) -> None:
    with tx() as conn:
        conn.execute("UPDATE action_items SET done=? WHERE id=?", (1 if done else 0, item_id))


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None
