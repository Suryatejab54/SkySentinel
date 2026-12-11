"""Retrieval and persistence tools used by the Security Analyst Agent, backend, and UI.

All SQL queries are read-only or explicitly scoped transactional mutations with parameter binding.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import VEHICLE_TYPES
from .db import query


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _types(object_type: str) -> tuple[str, ...]:
    return VEHICLE_TYPES if object_type == "vehicle" else (object_type,)


def _marks(values) -> str:
    return ", ".join("?" * len(values))


def _time_filter(column: str, start: str | None, end: str | None) -> tuple[str, list]:
    """Time-of-day filter on HH:MM. A start later than end wraps past midnight."""
    clock = f"substr({column}, 12, 5)"
    if start and end:
        joiner = "AND" if start <= end else "OR"
        return f" AND ({clock} >= ? {joiner} {clock} <= ?)", [start, end]
    if start:
        return f" AND {clock} >= ?", [start]
    if end:
        return f" AND {clock} <= ?", [end]
    return "", []


def _with_frames(conn, session_id: str, rows: list[dict], table: str, key: str) -> list[dict]:
    links = query(
        conn,
        f"SELECT {key}, frame_id FROM {table} WHERE session_id = ? ORDER BY frame_id",
        (session_id,),
    )
    for row in rows:
        row["frame_ids"] = [x["frame_id"] for x in links if x[key] == row[key]]
    return rows


def list_videos(conn: sqlite3.Connection) -> list[dict]:
    """Return uploaded videos joined with session and latest processing job info."""
    return query(
        conn,
        """SELECT v.*,
                  s.session_id,
                  s.zone,
                  s.label,
                  (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id) AS frames_count,
                  (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id
                                                 AND f.source LIKE 'model:%') AS analyzed_count,
                  (SELECT COUNT(*) FROM events e WHERE e.session_id = s.session_id) AS events_count,
                  (SELECT COUNT(*) FROM alerts a WHERE a.session_id = s.session_id
                                                 AND a.kind = 'alert') AS alerts_count,
                  (SELECT j.job_id FROM processing_jobs j WHERE j.video_id = v.video_id
                   ORDER BY j.started_at DESC LIMIT 1) AS latest_job_id,
                  (SELECT j.status FROM processing_jobs j WHERE j.video_id = v.video_id
                   ORDER BY j.started_at DESC LIMIT 1) AS latest_job_status
           FROM videos v
           LEFT JOIN sessions s ON s.video_id = v.video_id
           ORDER BY v.created_at DESC""",
    )


def list_jobs(conn: sqlite3.Connection, video_id: str | None = None) -> list[dict]:
    sql = """SELECT j.*, v.filename FROM processing_jobs j
             JOIN videos v ON v.video_id = j.video_id"""
    params: list = []
    if video_id:
        sql += " WHERE j.video_id = ?"
        params.append(video_id)
    sql += " ORDER BY j.started_at DESC"
    return query(conn, sql, params)


def resolve_session_id(conn: sqlite3.Connection, id_or_session: str) -> str | None:
    """Resolve either a session_id or a video_id to the corresponding session_id."""
    row = conn.execute(
        "SELECT session_id FROM sessions WHERE session_id = ? OR video_id = ? LIMIT 1",
        (id_or_session, id_or_session),
    ).fetchone()
    return row["session_id"] if row else None


def search_frames(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    object_type: str | None = None,
    zone: str | None = None,
    event_type: str | None = None,
    severity: str | None = None,
    start: str | None = None,
    end: str | None = None,
    text: str | None = None,
    frame_ids: list[str] | None = None,
) -> list[dict]:
    sql = """
        SELECT f.frame_id, f.video_id, f.frame_index, f.offset_s, f.ts, f.zone,
               f.description, f.activities_json, f.spatial_relationships,
               f.environmental_conditions, f.potential_risks_json, f.uncertainties_json,
               f.raw_model_response, f.source, f.image_path, f.embedding_id, f.analyzed_at,
               COALESCE((SELECT group_concat(TRIM(COALESCE(d.color, '') || ' ' || d.object_type)
                                             || ' (' || printf('%.2f', d.confidence) || ')', ', ')
                         FROM detections d
                         WHERE d.session_id = f.session_id AND d.frame_id = f.frame_id), '') AS objects
        FROM frames f WHERE f.session_id = ?"""
    params: list = [session_id]
    if object_type:
        types = _types(object_type)
        sql += (
            " AND EXISTS (SELECT 1 FROM detections d WHERE d.session_id = f.session_id "
            f"AND d.frame_id = f.frame_id AND d.object_type IN ({_marks(types)}))"
        )
        params += list(types)
    if zone:
        sql += " AND f.zone = ?"
        params.append(zone)
    if event_type:
        sql += (
            " AND EXISTS (SELECT 1 FROM event_frames ef JOIN events e "
            "USING (session_id, event_id) WHERE ef.session_id = f.session_id "
            "AND ef.frame_id = f.frame_id AND e.event_type = ?)"
        )
        params.append(event_type)
    if severity:
        sql += (
            " AND EXISTS (SELECT 1 FROM alert_frames af JOIN alerts a "
            "USING (session_id, alert_id) WHERE af.session_id = f.session_id "
            "AND af.frame_id = f.frame_id AND a.kind = 'alert' AND a.severity = ?)"
        )
        params.append(severity)
    if text:
        escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql += " AND (f.description LIKE ? ESCAPE '\\' OR f.activities_json LIKE ? ESCAPE '\\')"
        params.extend([f"%{escaped}%", f"%{escaped}%"])
    if frame_ids is not None:
        sql += f" AND f.frame_id IN ({_marks(frame_ids) or 'NULL'})"
        params += list(frame_ids)
    clause, extra = _time_filter("f.ts", start, end)
    rows = query(conn, sql + clause + " ORDER BY f.ts, f.frame_id", params + extra)
    for row in rows:
        row["activities"] = json.loads(row.get("activities_json") or "[]")
        row["spatial_relationships_list"] = json.loads(row.get("spatial_relationships") or "[]")
        row["potential_risks"] = json.loads(row.get("potential_risks_json") or "[]")
        row["uncertainties"] = json.loads(row.get("uncertainties_json") or "[]")
    return rows


def get_frame_details(conn: sqlite3.Connection, session_id: str, frame_id: str) -> dict | None:
    """Return full details, detections, events, and alerts for a single frame."""
    frames = search_frames(conn, session_id, frame_ids=[frame_id])
    if not frames:
        return None
    frame = frames[0]
    detections = query(
        conn,
        "SELECT object_type, confidence, color, action, track_id, attributes "
        "FROM detections WHERE session_id = ? AND frame_id = ?",
        (session_id, frame_id),
    )
    for det in detections:
        det["attributes"] = json.loads(det["attributes"] or "{}")
    events = query(
        conn,
        """SELECT e.* FROM events e
           JOIN event_frames ef USING (session_id, event_id)
           WHERE ef.session_id = ? AND ef.frame_id = ?""",
        (session_id, frame_id),
    )
    alerts = query(
        conn,
        """SELECT a.* FROM alerts a
           JOIN alert_frames af USING (session_id, alert_id)
           WHERE af.session_id = ? AND af.frame_id = ?""",
        (session_id, frame_id),
    )
    return {"frame": frame, "detections": detections, "events": events, "alerts": alerts}


def search_events(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    object_type: str | None = None,
    zone: str | None = None,
    event_type: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[dict]:
    sql, params = "SELECT * FROM events WHERE session_id = ?", [session_id]
    if object_type:
        types = _types(object_type)
        sql += f" AND object_type IN ({_marks(types)})"
        params += list(types)
    if zone:
        sql += " AND zone = ?"
        params.append(zone)
    if event_type:
        sql += " AND event_type = ?"
        params.append(event_type)
    clause, extra = _time_filter("start_ts", start, end)
    rows = query(conn, sql + clause + " ORDER BY start_ts, event_id", params + extra)
    return _with_frames(conn, session_id, rows, "event_frames", "event_id")


def get_object_observations(
    conn: sqlite3.Connection,
    session_id: str,
    object_type: str | None = None,
) -> list[dict]:
    sql = """
        SELECT d.frame_id, f.ts, f.offset_s, f.zone, d.object_type, d.confidence,
               d.color, d.action, d.attributes, f.description
        FROM detections d
        JOIN frames f USING (session_id, frame_id)
        WHERE d.session_id = ?"""
    params: list = [session_id]
    if object_type:
        types = _types(object_type)
        sql += f" AND d.object_type IN ({_marks(types)})"
        params += list(types)
    rows = query(conn, sql + " ORDER BY f.ts, d.frame_id", params)
    for row in rows:
        row["attributes"] = json.loads(row["attributes"] or "{}")
    return rows


def get_activity_timeline(
    conn: sqlite3.Connection,
    session_id: str,
    zone: str | None = None,
) -> list[dict]:
    sql = """
        SELECT f.frame_id, f.ts, f.offset_s, f.zone, f.description, f.activities_json,
               f.potential_risks_json, f.uncertainties_json,
               COALESCE((SELECT group_concat(TRIM(COALESCE(d.color, '') || ' ' || d.object_type), ', ')
                         FROM detections d
                         WHERE d.session_id = f.session_id AND d.frame_id = f.frame_id), '') AS objects
        FROM frames f WHERE f.session_id = ?"""
    params: list = [session_id]
    if zone:
        sql += " AND f.zone = ?"
        params.append(zone)
    rows = query(conn, sql + " ORDER BY f.ts, f.frame_id", params)
    for row in rows:
        row["activities"] = json.loads(row.pop("activities_json") or "[]")
        row["potential_risks"] = json.loads(row.pop("potential_risks_json") or "[]")
        row["uncertainties"] = json.loads(row.pop("uncertainties_json") or "[]")
    return rows


def get_alerts(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    kind: str | None = "alert",
    severity: str | None = None,
    zone: str | None = None,
    rule: str | None = None,
) -> list[dict]:
    sql, params = "SELECT * FROM alerts WHERE session_id = ?", [session_id]
    for column, value in (("kind", kind), ("severity", severity), ("zone", zone), ("rule", rule)):
        if value:
            sql += f" AND {column} = ?"
            params.append(value)
    rows = query(conn, sql + " ORDER BY ts, alert_id", params)
    return _with_frames(conn, session_id, rows, "alert_frames", "alert_id")


def get_event_evidence(conn: sqlite3.Connection, session_id: str, event_id: str) -> dict | None:
    match = [e for e in search_events(conn, session_id) if e["event_id"] == event_id]
    if not match:
        return None
    return {
        "event": match[0],
        "frames": search_frames(conn, session_id, frame_ids=match[0]["frame_ids"]),
    }


def explain_alert(conn: sqlite3.Connection, session_id: str, alert_id: str) -> dict | None:
    match = [a for a in get_alerts(conn, session_id, kind=None) if a["alert_id"] == alert_id]
    if not match:
        return None
    return {
        "alert": match[0],
        "frames": search_frames(conn, session_id, frame_ids=match[0]["frame_ids"]),
    }


def summarize_video_session(
    conn: sqlite3.Connection,
    session_id: str,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """Grounded summary built exclusively from stored frames, events, and alerts."""
    frames = search_frames(conn, session_id, start=start, end=end)
    if not frames:
        return {
            "sentence": "No analysed video frames exist for this session yet.",
            "frame_ids": [],
            "alerts": [],
        }
    events = search_events(conn, session_id, start=start, end=end)
    ids = {f["frame_id"] for f in frames}
    alerts = [a for a in get_alerts(conn, session_id) if ids & set(a["frame_ids"])]
    people = sum(e["object_type"] == "person" for e in events)
    visits = len({(e["label"], e["visit_no"]) for e in events if e["event_type"] == "vehicle_visit"})
    zones = len({f["zone"] for f in frames})
    sentence = (
        f"Across {len(frames)} analysed frame{'s' * (len(frames) != 1)} "
        f"({frames[0]['ts'][11:19]} to {frames[-1]['ts'][11:19]}) in {zones} zone{'s' * (zones != 1)}, "
        f"correlation identified {people} person event{'s' * (people != 1)} and "
        f"{visits} vehicle visit{'s' * (visits != 1)}"
    )
    if alerts:
        levels = Counter(a["severity"] for a in alerts)
        breakdown = ", ".join(f"{levels[s]} {s}" for s in ("high", "medium", "low") if levels[s])
        top = next((a for a in alerts if a["severity"] == "high"), alerts[0])
        sentence += f", raising {len(alerts)} alert{'s' * (len(alerts) != 1)} ({breakdown}), led by \"{top['headline']}\"."
    else:
        sentence += ", with no active security alerts."
    return {"sentence": sentence, "frame_ids": sorted(ids), "alerts": alerts}


def hybrid_search_frames(
    conn: sqlite3.Connection,
    session_id: str,
    query_text: str | None = None,
    *,
    vector_store=None,
    object_type: str | None = None,
    zone: str | None = None,
    event_type: str | None = None,
    severity: str | None = None,
    start: str | None = None,
    end: str | None = None,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Combine FAISS semantic search with SQL metadata/temporal filtering."""
    sql_candidates = search_frames(
        conn,
        session_id,
        object_type=object_type,
        zone=zone,
        event_type=event_type,
        severity=severity,
        start=start,
        end=end,
    )
    if not sql_candidates:
        return []
    allowed_ids = {f["frame_id"]: f for f in sql_candidates}

    if not query_text or not query_text.strip():
        return sql_candidates[:top_k]

    q_clean = query_text.strip()
    semantic_scores: dict[str, float] = {}
    if vector_store is not None:
        try:
            sem_hits = vector_store.search(conn, session_id, q_clean, top_k=max(top_k * 2, 20))
            for hit in sem_hits:
                fid = hit["frame_id"]
                if fid in allowed_ids:
                    semantic_scores[fid] = float(hit.get("semantic_score", 0.0))
        except Exception:
            semantic_scores = {}

    # Exact / keyword bonus from SQL text & objects
    q_tokens = {w for w in q_clean.lower().split() if len(w) >= 2}
    scored: list[tuple[float, dict[str, Any]]] = []
    for fid, frame in allowed_ids.items():
        haystack = " ".join([
            frame.get("description") or "",
            frame.get("objects") or "",
            " ".join(frame.get("activities") or []),
            frame.get("zone") or "",
            " ".join(frame.get("potential_risks") or []),
        ]).lower()
        keyword_hits = sum(1 for tok in q_tokens if tok in haystack)
        kw_score = (keyword_hits / len(q_tokens)) if q_tokens else 0.0
        sem_score = semantic_scores.get(fid, 0.0)
        combined = (0.72 * sem_score) + (0.28 * kw_score) if semantic_scores else kw_score
        if semantic_scores or kw_score > 0:
            enriched = dict(frame)
            enriched["semantic_score"] = round(sem_score, 4)
            enriched["keyword_score"] = round(kw_score, 4)
            enriched["hybrid_score"] = round(combined, 4)
            scored.append((combined, enriched))

    scored.sort(key=lambda item: (-item[0], item[1]["ts"], item[1]["frame_id"]))
    return [row for _, row in scored[:top_k]]


def create_evidence_alert(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    event_id: str | None,
    severity: str,
    headline: str,
    reason: str,
    evidence_frame_ids: list[str],
    recommendation: str = "Review the associated video frames.",
    confidence: float | None = None,
    rule: str = "groq_analyst",
    created_by: str = "groq_analyst",
) -> dict[str, Any]:
    """Create and persist an evidence-validated alert, preventing duplicates and invalid frame citations."""
    sev = severity.lower().strip()
    if sev not in ("high", "medium", "low", "info"):
        sev = "medium"

    if not evidence_frame_ids:
        raise ValueError("Cannot create an alert without at least one supporting frame_id.")

    marks = _marks(evidence_frame_ids)
    existing_frames = query(
        conn,
        f"SELECT frame_id, ts, zone FROM frames WHERE session_id = ? AND frame_id IN ({marks}) ORDER BY ts",
        [session_id, *evidence_frame_ids],
    )
    valid_ids = [r["frame_id"] for r in existing_frames]
    missing = set(evidence_frame_ids) - set(valid_ids)
    if missing:
        raise ValueError(f"Rejected alert: referenced frame(s) do not exist: {sorted(missing)}")

    if event_id:
        ev = conn.execute(
            "SELECT zone, start_ts FROM events WHERE session_id = ? AND event_id = ?",
            (session_id, event_id),
        ).fetchone()
        if not ev:
            raise ValueError(f"Rejected alert: event_id '{event_id}' does not exist in session.")
        zone = ev["zone"]
        ts = ev["start_ts"]
    else:
        zone = existing_frames[0]["zone"]
        ts = existing_frames[0]["ts"]

    dedupe_key = f"{rule}|{event_id or ''}|{'-'.join(sorted(valid_ids))}"
    dup = conn.execute(
        "SELECT alert_id FROM alerts WHERE session_id = ? AND dedupe_key = ?",
        (session_id, dedupe_key),
    ).fetchone()
    if dup:
        existing = explain_alert(conn, session_id, dup["alert_id"])
        assert existing is not None
        return {**existing["alert"], "duplicate": True}

    existing_alerts = query(
        conn,
        "SELECT alert_id FROM alerts WHERE session_id = ? AND kind = 'alert'",
        (session_id,),
    )
    next_num = 1
    for row in existing_alerts:
        try:
            next_num = max(next_num, int(row["alert_id"].split("-")[1]) + 1)
        except Exception:
            pass
    alert_id = f"A-{next_num:03d}"

    with conn:
        conn.execute(
            """INSERT INTO alerts (
                   session_id, alert_id, kind, rule, severity, ts, zone, headline,
                   rationale, recommendation, confidence, quality, origin, status,
                   event_id, dedupe_key, created_by
               ) VALUES (?, ?, 'alert', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)""",
            (
                session_id, alert_id, rule, sev, ts, zone, headline[:200],
                reason[:1500], recommendation[:500], confidence,
                "analyst assessment", created_by, event_id, dedupe_key, created_by,
            ),
        )
        for fid in valid_ids:
            conn.execute(
                "INSERT OR IGNORE INTO alert_frames (session_id, alert_id, frame_id) VALUES (?, ?, ?)",
                (session_id, alert_id, fid),
            )
    created = explain_alert(conn, session_id, alert_id)
    assert created is not None
    return {**created["alert"], "duplicate": False}


def get_usage_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    """Summarize API calls, cache hits, errors, and token usage from SQLite."""
    rows = query(
        conn,
        """SELECT provider, status, COUNT(*) AS calls,
                  COALESCE(SUM(tokens), 0) AS tokens,
                  COALESCE(AVG(latency_ms), 0) AS avg_latency_ms
           FROM usage_stats
           GROUP BY provider, status
           ORDER BY provider, status""",
    )
    return {
        "rows": rows,
        "total_calls": sum(r["calls"] for r in rows),
        "total_tokens": sum(r["tokens"] for r in rows),
    }


def get_agent_memory(conn: sqlite3.Connection, session_id: str, limit: int = 20) -> list[dict]:
    rows = query(
        conn,
        """SELECT id, role, content, tool_calls_json, cited_frames_json, metadata_json, created_at
           FROM agent_memory WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
        (session_id, limit),
    )
    rows.reverse()
    for row in rows:
        row["tool_calls"] = json.loads(row.pop("tool_calls_json") or "[]")
        row["cited_frames"] = json.loads(row.pop("cited_frames_json") or "[]")
        row["metadata"] = json.loads(row.pop("metadata_json") or "{}")
    return rows


def append_agent_memory(
    conn: sqlite3.Connection,
    session_id: str,
    role: str,
    content: str,
    *,
    tool_calls: list[dict] | None = None,
    cited_frames: list[str] | None = None,
    metadata: dict | None = None,
) -> None:
    with conn:
        conn.execute(
            """INSERT INTO agent_memory
               (session_id, role, content, tool_calls_json, cited_frames_json, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                role,
                content,
                json.dumps(tool_calls or []),
                json.dumps(cited_frames or []),
                json.dumps(metadata or {}),
                _utc_now(),
            ),
        )


def clear_agent_memory(conn: sqlite3.Connection, session_id: str) -> None:
    with conn:
        conn.execute("DELETE FROM agent_memory WHERE session_id = ?", (session_id,))


def get_storage_usage(data_dir: str | Path) -> dict[str, Any]:
    """Calculate actual disk footprint across videos, frames, FAISS indexes, and SQLite DB."""
    root = Path(data_dir)
    if not root.exists():
        return {"total_bytes": 0, "videos_bytes": 0, "frames_bytes": 0, "faiss_bytes": 0, "temp_bytes": 0}

    def _dir_size(p: Path) -> int:
        if not p.exists():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    return {
        "total_bytes": _dir_size(root),
        "videos_bytes": _dir_size(root / "videos"),
        "frames_bytes": _dir_size(root / "frames"),
        "faiss_bytes": _dir_size(root / "faiss"),
        "temp_bytes": _dir_size(root / "uploads"),
    }
