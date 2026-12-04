"""Retrieval over transcripts: keyword (FTS5) + semantic (local embeddings).

Both run locally. If the embedding model is unavailable the search quietly
degrades to keyword-only rather than failing, so the app still works on a machine
where the optional dependency did not install.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import db, embed
from .config import settings

def format_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def get_embedder():
    return embed.get_embedder(settings.embed_model)


def embedder_name() -> str:
    get_embedder()
    return embed.embedder_name()


def embed_texts(texts: Sequence[str], kind: str = "passage") -> np.ndarray | None:
    get_embedder()
    return embed.encode(texts, kind=kind)


def index_meeting(meeting_id: int, batch: int = 128) -> int:
    """Embed any segments of this meeting that are not indexed yet."""
    conn = db.connect()
    if get_embedder() is None:
        return 0
    model_name = embed.embedder_name()
    # Re-embed anything indexed by a different model: two models can share a
    # dimension while having completely unrelated vector spaces, so a stale row
    # is not merely useless, it is misleading.
    rows = conn.execute(
        "SELECT s.id, s.text FROM segments s "
        "LEFT JOIN embeddings e ON e.segment_id = s.id "
        "WHERE s.meeting_id = ? AND (e.segment_id IS NULL OR e.model != ?) ORDER BY s.id",
        (meeting_id, model_name),
    ).fetchall()
    if not rows:
        return 0

    done = 0
    for i in range(0, len(rows), batch):
        part = rows[i : i + batch]
        vecs = embed_texts([r["text"] for r in part], kind="passage")
        if vecs is None:
            return done
        model_name = embed.embedder_name()
        payload = [
            (int(r["id"]), model_name, int(vecs.shape[1]), vecs[j].tobytes())
            for j, r in enumerate(part)
        ]
        with db.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO embeddings (segment_id, model, dim, vec) VALUES (?,?,?,?)",
                payload,
            )
        done += len(payload)
    return done


def index_all() -> int:
    conn = db.connect()
    ids = [r["id"] for r in conn.execute("SELECT id FROM meetings ORDER BY id").fetchall()]
    return sum(index_meeting(i) for i in ids)


# --------------------------------------------------------------------------- search

_FTS_TOKEN = re.compile(r"[^\w\s]+", re.UNICODE)


def _fts_query(text: str) -> str:
    cleaned = _FTS_TOKEN.sub(" ", text)
    words = [w for w in cleaned.split() if len(w) > 1]
    if not words:
        return ""
    return " OR ".join(f'"{w}"' for w in words[:32])


@dataclass
class Hit:
    segment_id: int
    meeting_id: int
    meeting_uid: str
    meeting_title: str
    started_at: str
    start_s: float
    end_s: float
    speaker: str
    text: str
    score: float
    lang: str | None = None

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["timestamp"] = format_ts(self.start_s)
        return d


def _keyword_hits(query: str, meeting_id: int | None, limit: int) -> list[tuple[int, int]]:
    match = _fts_query(query)
    if not match:
        return []
    conn = db.connect()
    sql = (
        "SELECT s.id AS sid FROM segments_fts f "
        "JOIN segments s ON s.id = f.rowid "
        "WHERE segments_fts MATCH ?"
    )
    args: list[Any] = [match]
    if meeting_id is not None:
        sql += " AND s.meeting_id = ?"
        args.append(meeting_id)
    sql += " ORDER BY bm25(segments_fts) LIMIT ?"
    args.append(limit)
    try:
        rows = conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(int(r["sid"]), rank) for rank, r in enumerate(rows)]


def _vector_hits(query: str, meeting_id: int | None, limit: int) -> list[tuple[int, int]]:
    qvec = embed_texts([query], kind="query")
    if qvec is None:
        return []
    conn = db.connect()
    # Restrict to the current model: vectors from another model are not
    # comparable even when the dimension happens to match.
    sql = (
        "SELECT e.segment_id sid, e.vec vec FROM embeddings e "
        "JOIN segments s ON s.id = e.segment_id WHERE e.model = ?"
    )
    args: list[Any] = [embed.embedder_name()]
    if meeting_id is not None:
        sql += " AND s.meeting_id = ?"
        args.append(meeting_id)
    rows = conn.execute(sql, args).fetchall()
    if not rows:
        return []
    dim = qvec.shape[1]
    ids, mats = [], []
    for r in rows:
        buf = np.frombuffer(r["vec"], dtype=np.float32)
        if buf.size != dim:
            continue  # defensive: a model that changed dimension under the same name
        ids.append(int(r["sid"]))
        mats.append(buf)
    if not mats:
        return []
    matrix = np.vstack(mats)
    scores = matrix @ qvec[0]
    order = np.argsort(-scores)[:limit]
    return [(ids[i], rank) for rank, i in enumerate(order)]


def _hydrate(segment_ids: Sequence[int]) -> dict[int, sqlite3.Row]:
    if not segment_ids:
        return {}
    conn = db.connect()
    marks = ",".join("?" * len(segment_ids))
    rows = conn.execute(
        f"SELECT s.*, m.uid, m.title, m.started_at FROM segments s "
        f"JOIN meetings m ON m.id = s.meeting_id WHERE s.id IN ({marks})",
        list(segment_ids),
    ).fetchall()
    return {int(r["id"]): r for r in rows}


def search(query: str, meeting_id: int | None = None, limit: int = 12) -> list[Hit]:
    """Reciprocal-rank fusion of keyword and semantic results."""
    pool = max(limit * 4, 40)
    keyword = _keyword_hits(query, meeting_id, pool)
    vector = _vector_hits(query, meeting_id, pool)

    k = 60.0
    fused: dict[int, float] = {}
    for sid, rank in keyword:
        fused[sid] = fused.get(sid, 0.0) + 1.0 / (k + rank)
    for sid, rank in vector:
        fused[sid] = fused.get(sid, 0.0) + 1.0 / (k + rank)
    if not fused:
        return []

    top = sorted(fused.items(), key=lambda kv: -kv[1])[:limit]
    rows = _hydrate([sid for sid, _ in top])
    hits: list[Hit] = []
    for sid, score in top:
        row = rows.get(sid)
        if row is None:
            continue
        hits.append(
            Hit(
                segment_id=sid,
                meeting_id=int(row["meeting_id"]),
                meeting_uid=row["uid"],
                meeting_title=row["title"],
                started_at=row["started_at"],
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
                speaker=row["speaker"],
                text=row["text"],
                lang=row["lang"],
                score=round(score, 6),
            )
        )
    return hits


def excerpts_for(hits: Sequence[Hit], context: int = 2, max_chars: int = 120_000) -> str:
    """Render hits (with neighbouring lines) as tagged excerpts for the model."""
    conn = db.connect()
    blocks: list[str] = []
    seen: set[tuple[int, float]] = set()
    total = 0

    for hit in hits:
        rows = conn.execute(
            "SELECT * FROM ("
            "  SELECT * FROM segments WHERE meeting_id=? AND start_s <= ? ORDER BY start_s DESC LIMIT ?"
            ") UNION ALL SELECT * FROM ("
            "  SELECT * FROM segments WHERE meeting_id=? AND start_s > ? ORDER BY start_s ASC LIMIT ?"
            ")",
            (hit.meeting_id, hit.start_s, context + 1, hit.meeting_id, hit.start_s, context),
        ).fetchall()
        rows = sorted(rows, key=lambda r: float(r["start_s"]))
        key = (hit.meeting_id, round(rows[0]["start_s"], 1) if rows else hit.start_s)
        if key in seen:
            continue
        seen.add(key)

        lines = [f"[M{hit.meeting_id} @ {format_ts(hit.start_s)}] {hit.meeting_title} ({hit.started_at[:10]})"]
        for row in rows:
            lines.append(f"  {format_ts(row['start_s'])} {row['speaker']}: {row['text']}")
        block = "\n".join(lines)
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


def meeting_transcript(
    meeting_id: int, with_timestamps: bool = True, start_s: float | None = None, end_s: float | None = None
) -> str:
    """Plain-text transcript, one line per utterance."""
    rows = db.get_segments(meeting_id, start_s, end_s)
    out = []
    for row in rows:
        stamp = f"[{format_ts(row['start_s'])}] " if with_timestamps else ""
        out.append(f"{stamp}{row['speaker']}: {row['text']}")
    return "\n".join(out)
