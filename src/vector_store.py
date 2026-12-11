"""FAISS local vector index tied directly to SQLite frame records."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .db import query
from .embeddings import LocalEmbedder, frame_embedding_text


def _vector_id(session_id: str, frame_id: str) -> int:
    """Deterministic positive 63-bit integer ID mapping (session_id, frame_id) -> FAISS ID."""
    raw = f"{session_id}::{frame_id}".encode("utf-8")
    # Combine crc32 + adler32 into a positive 62-bit int safe for FAISS int64 IDs
    hi = zlib.crc32(raw) & 0x3FFFFFFF
    lo = zlib.adler32(raw) & 0xFFFFFFFF
    return (hi << 32) | lo


class FaissFrameStore:
    """Manages per-session FAISS IndexFlatIP indexes backed by SQLite metadata."""

    def __init__(
        self,
        index_dir: str | Path,
        embedder: LocalEmbedder | None = None,
    ):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or LocalEmbedder()

    def index_path(self, session_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session_id)
        return self.index_dir / f"{safe}.faiss"

    def _new_index(self, dim: int) -> faiss.IndexIDMap2:
        base = faiss.IndexFlatIP(dim)
        return faiss.IndexIDMap2(base)

    def load_index(self, session_id: str) -> faiss.IndexIDMap2 | None:
        path = self.index_path(session_id)
        if not path.is_file():
            return None
        return faiss.read_index(str(path))

    def save_index(self, session_id: str, index: faiss.IndexIDMap2) -> None:
        faiss.write_index(index, str(self.index_path(session_id)))

    def rebuild_session_index(self, conn: sqlite3.Connection, session_id: str) -> int:
        """Rebuild a session's FAISS index from persisted SQLite frames, detections, and events."""
        frames = query(
            conn,
            """SELECT f.*,
                      COALESCE((SELECT group_concat(TRIM(COALESCE(d.color, '') || ' ' || d.object_type)
                                                    || ' (' || printf('%.2f', d.confidence) || ')', ', ')
                                FROM detections d
                                WHERE d.session_id = f.session_id AND d.frame_id = f.frame_id), '') AS objects
               FROM frames f WHERE f.session_id = ? ORDER BY f.ts, f.frame_id""",
            (session_id,),
        )
        path = self.index_path(session_id)
        if not frames:
            if path.exists():
                path.unlink()
            return 0

        event_links = query(
            conn,
            """SELECT ef.frame_id, e.summary FROM event_frames ef
               JOIN events e USING (session_id, event_id)
               WHERE ef.session_id = ?""",
            (session_id,),
        )
        summaries_by_frame: dict[str, list[str]] = {}
        for row in event_links:
            summaries_by_frame.setdefault(row["frame_id"], []).append(row["summary"])

        docs: list[str] = []
        ids: list[int] = []
        for f in frames:
            activities = json.loads(f.get("activities_json") or "[]")
            risks = json.loads(f.get("potential_risks_json") or "[]")
            enriched = {
                **f,
                "activities": activities,
                "potential_risks": risks,
            }
            docs.append(frame_embedding_text(enriched, summaries_by_frame.get(f["frame_id"])))
            ids.append(_vector_id(session_id, f["frame_id"]))

        self.embedder.conn = conn
        vectors = self.embedder.embed_texts(docs)
        dim = int(vectors.shape[1])
        index = self._new_index(dim)
        id_arr = np.asarray(ids, dtype=np.int64)
        index.add_with_ids(vectors, id_arr)
        self.save_index(session_id, index)

        with conn:
            for f, vid in zip(frames, ids):
                conn.execute(
                    "UPDATE frames SET embedding_id = ? WHERE session_id = ? AND frame_id = ?",
                    (int(vid), session_id, f["frame_id"]),
                )
        return len(frames)

    def search(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Semantic search returning matching SQLite frame rows with similarity scores."""
        index = self.load_index(session_id)
        if index is None or index.ntotal == 0:
            rebuilt = self.rebuild_session_index(conn, session_id)
            if rebuilt == 0:
                return []
            index = self.load_index(session_id)
            if index is None or index.ntotal == 0:
                return []

        self.embedder.conn = conn
        q_vec = self.embedder.embed_query(query_text)
        if q_vec.shape[1] != index.d:
            # Embedding model changed; rebuild automatically
            self.rebuild_session_index(conn, session_id)
            index = self.load_index(session_id)
            if index is None or index.ntotal == 0:
                return []

        k = min(max(top_k, 1), int(index.ntotal))
        scores, vec_ids = index.search(q_vec, k)
        score_map: dict[int, float] = {}
        ordered_ids: list[int] = []
        for score, vid in zip(scores[0], vec_ids[0]):
            if int(vid) == -1:
                continue
            score_map[int(vid)] = float(score)
            ordered_ids.append(int(vid))

        if not ordered_ids:
            return []

        marks = ", ".join("?" * len(ordered_ids))
        rows = query(
            conn,
            f"""SELECT f.*,
                       COALESCE((SELECT group_concat(TRIM(COALESCE(d.color, '') || ' ' || d.object_type)
                                                     || ' (' || printf('%.2f', d.confidence) || ')', ', ')
                                 FROM detections d
                                 WHERE d.session_id = f.session_id AND d.frame_id = f.frame_id), '') AS objects
                FROM frames f
                WHERE f.session_id = ? AND f.embedding_id IN ({marks})""",
            [session_id, *ordered_ids],
        )
        by_eid = {int(r["embedding_id"]): r for r in rows if r["embedding_id"] is not None}
        results: list[dict[str, Any]] = []
        for vid in ordered_ids:
            row = by_eid.get(vid)
            if row:
                row["semantic_score"] = round(score_map[vid], 4)
                results.append(row)
        return results
