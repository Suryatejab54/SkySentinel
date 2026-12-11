"""Transactional pipeline: ingest real video frames, correlate events, evaluate hybrid alerts, and index vectors."""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any

from .config import Config
from .correlation import correlate
from .db import query
from .detection import parse_description
from .llm import GroqAgentClient, extract_json_object
from .rules import evaluate
from .tools import create_evidence_alert

log = logging.getLogger("skysentinel.pipeline")

EVENT_FIELDS = (
    "event_id", "event_type", "object_type", "label", "zone", "start_ts",
    "end_ts", "duration_s", "confidence", "quality", "association", "visit_no",
    "summary", "status",
)
ALERT_FIELDS = (
    "alert_id", "kind", "rule", "severity", "ts", "zone", "headline",
    "rationale", "recommendation", "confidence", "quality", "origin", "status",
    "event_id", "dedupe_key", "created_by",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _insert(conn: sqlite3.Connection, table: str, row: dict) -> None:
    conn.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
        tuple(row.values()),
    )


def _preserved_alert_states(conn: sqlite3.Connection, session_id: str) -> dict[str, dict]:
    rows = query(
        conn,
        "SELECT dedupe_key, status, resolution_notes, resolved_at FROM alerts "
        "WHERE session_id = ? AND status IN ('acknowledged', 'resolved')",
        (session_id,),
    )
    return {r["dedupe_key"]: r for r in rows}


def ingest(
    conn: sqlite3.Connection,
    session_id: str,
    label: str,
    frames: list[dict],
    cfg: Config,
    *,
    video_id: str | None = None,
    zone: str = "entrance",
    vector_store=None,
) -> None:
    """Replace one session's frames, detections, derived events, and alerts atomically."""
    unique = {(f["ts"], f["zone"], f.get("frame_index", i), f["description"]): f for i, f in enumerate(frames)}
    ordered = sorted(unique.values(), key=lambda f: (f["ts"], f.get("frame_index", 0), f["description"]))

    with conn:
        preserved = _preserved_alert_states(conn, session_id)
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        _insert(conn, "sessions", {
            "session_id": session_id,
            "video_id": video_id,
            "label": label,
            "zone": zone,
            "created_at": _utc_now(),
        })
        for number, frame in enumerate(ordered, 1):
            frame_id = frame.get("frame_id") or f"frame_{number:04d}"
            _insert(conn, "frames", {
                "session_id": session_id,
                "frame_id": frame_id,
                "video_id": frame.get("video_id") or video_id,
                "frame_index": int(frame.get("frame_index", number - 1)),
                "offset_s": float(frame.get("offset_s", 0.0)),
                "ts": frame["ts"],
                "zone": frame["zone"],
                "description": frame["description"],
                "activities_json": json.dumps(frame.get("activities") or []),
                "spatial_relationships": json.dumps(frame.get("spatial_relationships") or []),
                "environmental_conditions": frame.get("environmental_conditions") or "",
                "potential_risks_json": json.dumps(frame.get("potential_risks") or []),
                "uncertainties_json": json.dumps(frame.get("uncertainties") or []),
                "raw_model_response": frame.get("raw_model_response"),
                "source": frame["source"],
                "image_path": frame.get("image_path"),
                "analyzed_at": frame.get("analyzed_at") or _utc_now(),
            })
            detections = frame.get("detections")
            if detections is None:
                detections = parse_description(frame["description"])
            for det in detections:
                _insert(conn, "detections", {
                    "session_id": session_id,
                    "frame_id": frame_id,
                    "object_type": det["object_type"],
                    "confidence": float(det["confidence"]),
                    "track_id": det.get("track_id"),
                    "color": det.get("color"),
                    "action": det.get("action"),
                    "attributes": json.dumps(det.get("attributes") or {}),
                })
        _derive(conn, session_id, cfg, preserved)

    if vector_store is not None and ordered:
        try:
            vector_store.rebuild_session_index(conn, session_id)
        except Exception as exc:
            log.warning("FAISS index rebuild deferred/failed for %s: %s", session_id, exc)


def upsert_frame_checkpoint(
    conn: sqlite3.Connection,
    session_id: str,
    frame: dict,
    *,
    video_id: str | None = None,
) -> str:
    """Persist a single analysed frame and its detections immediately for checkpoint recovery."""
    frame_id = frame["frame_id"]
    with conn:
        conn.execute(
            "DELETE FROM frames WHERE session_id = ? AND frame_id = ?",
            (session_id, frame_id),
        )
        _insert(conn, "frames", {
            "session_id": session_id,
            "frame_id": frame_id,
            "video_id": frame.get("video_id") or video_id,
            "frame_index": int(frame.get("frame_index", 0)),
            "offset_s": float(frame.get("offset_s", 0.0)),
            "ts": frame["ts"],
            "zone": frame["zone"],
            "description": frame["description"],
            "activities_json": json.dumps(frame.get("activities") or []),
            "spatial_relationships": json.dumps(frame.get("spatial_relationships") or []),
            "environmental_conditions": frame.get("environmental_conditions") or "",
            "potential_risks_json": json.dumps(frame.get("potential_risks") or []),
            "uncertainties_json": json.dumps(frame.get("uncertainties") or []),
            "raw_model_response": frame.get("raw_model_response"),
            "source": frame["source"],
            "image_path": frame.get("image_path"),
            "analyzed_at": frame.get("analyzed_at") or _utc_now(),
        })
        for det in frame.get("detections") or []:
            _insert(conn, "detections", {
                "session_id": session_id,
                "frame_id": frame_id,
                "object_type": det["object_type"],
                "confidence": float(det["confidence"]),
                "track_id": det.get("track_id"),
                "color": det.get("color"),
                "action": det.get("action"),
                "attributes": json.dumps(det.get("attributes") or {}),
            })
    return frame_id


def rebuild(conn: sqlite3.Connection, session_id: str, cfg: Config, *, vector_store=None) -> None:
    """Re-run temporal correlation, deterministic rules, and vector index over stored frames."""
    with conn:
        _derive(conn, session_id, cfg, _preserved_alert_states(conn, session_id))
    if vector_store is not None:
        try:
            vector_store.rebuild_session_index(conn, session_id)
        except Exception as exc:
            log.warning("FAISS index rebuild failed for %s: %s", session_id, exc)


def _derive(conn: sqlite3.Connection, session_id: str, cfg: Config, preserved: dict[str, dict]) -> None:
    observations = query(
        conn,
        """SELECT d.*, f.ts, f.zone FROM detections d
           JOIN frames f USING (session_id, frame_id)
           WHERE d.session_id = ?""",
        (session_id,),
    )
    for obs in observations:
        obs["attributes"] = json.loads(obs["attributes"] or "{}")
    frames = query(conn, "SELECT * FROM frames WHERE session_id = ? ORDER BY ts, frame_id", (session_id,))
    events = correlate(observations, cfg)
    findings = evaluate(events, frames, cfg)
    sources = {f["frame_id"]: f["source"] for f in frames}

    # Preserve Groq-authored alerts whose evidence frames still exist
    groq_alerts = query(
        conn,
        "SELECT * FROM alerts WHERE session_id = ? AND created_by = 'groq_analyst'",
        (session_id,),
    )
    valid_frame_ids = {f["frame_id"] for f in frames}
    preserved_groq = []
    for ga in groq_alerts:
        g_frames = [
            r["frame_id"] for r in query(
                conn,
                "SELECT frame_id FROM alert_frames WHERE session_id = ? AND alert_id = ?",
                (session_id, ga["alert_id"]),
            )
            if r["frame_id"] in valid_frame_ids
        ]
        if g_frames:
            ga["frame_ids"] = g_frames
            preserved_groq.append(ga)

    conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM alerts WHERE session_id = ?", (session_id,))
    for event in events:
        _insert(conn, "events", {"session_id": session_id, **{k: event[k] for k in EVENT_FIELDS}})
        for frame_id in event["frame_ids"]:
            _insert(conn, "event_frames", {
                "session_id": session_id,
                "event_id": event["event_id"],
                "frame_id": frame_id,
            })

    for finding in findings:
        finding["origin"] = ", ".join(sorted({sources[i] for i in finding["frame_ids"] if i in sources})) or "rule_engine"
        prev = preserved.get(finding["dedupe_key"])
        finding["status"] = prev["status"] if prev else "open"
        row = {"session_id": session_id, **{k: finding[k] for k in ALERT_FIELDS}}
        if prev:
            row["resolution_notes"] = prev["resolution_notes"]
            row["resolved_at"] = prev["resolved_at"]
        _insert(conn, "alerts", row)
        for frame_id in finding["frame_ids"]:
            _insert(conn, "alert_frames", {
                "session_id": session_id,
                "alert_id": finding["alert_id"],
                "frame_id": frame_id,
            })

    # Re-insert preserved Groq analyst alerts with non-colliding IDs
    next_num = sum(1 for f in findings if f["kind"] == "alert") + 1
    for ga in preserved_groq:
        new_id = f"A-{next_num:03d}"
        next_num += 1
        _insert(conn, "alerts", {
            "session_id": session_id,
            "alert_id": new_id,
            "kind": "alert",
            "rule": ga["rule"],
            "severity": ga["severity"],
            "ts": ga["ts"],
            "zone": ga["zone"],
            "headline": ga["headline"],
            "rationale": ga["rationale"],
            "recommendation": ga["recommendation"],
            "confidence": ga["confidence"],
            "quality": ga["quality"],
            "origin": ga["origin"],
            "status": ga["status"],
            "event_id": ga["event_id"],
            "dedupe_key": ga["dedupe_key"],
            "created_by": ga["created_by"],
            "resolution_notes": ga["resolution_notes"],
            "resolved_at": ga["resolved_at"],
        })
        for frame_id in ga["frame_ids"]:
            _insert(conn, "alert_frames", {
                "session_id": session_id,
                "alert_id": new_id,
                "frame_id": frame_id,
            })


def evaluate_events_with_groq(
    conn: sqlite3.Connection,
    session_id: str,
    groq_client: GroqAgentClient,
) -> list[dict[str, Any]]:
    """Layer 2 Hybrid Alert Engine: Groq Security Analyst evaluates correlated events and risks."""
    events = query(conn, "SELECT * FROM events WHERE session_id = ? ORDER BY start_ts", (session_id,))
    if not events:
        return []
    for ev in events:
        ev["frame_ids"] = [
            r["frame_id"] for r in query(
                conn,
                "SELECT frame_id FROM event_frames WHERE session_id = ? AND event_id = ? ORDER BY frame_id",
                (session_id, ev["event_id"]),
            )
        ]

    frames = query(
        conn,
        "SELECT frame_id, ts, zone, description, activities_json, potential_risks_json, uncertainties_json "
        "FROM frames WHERE session_id = ? ORDER BY ts",
        (session_id,),
    )
    existing_alerts = query(
        conn,
        "SELECT alert_id, rule, severity, headline, event_id FROM alerts WHERE session_id = ? AND kind = 'alert'",
        (session_id,),
    )

    context = {
        "events": events[:30],
        "frames_with_risks_or_uncertainties": [
            {
                "frame_id": f["frame_id"],
                "ts": f["ts"],
                "zone": f["zone"],
                "description": f["description"],
                "potential_risks": json.loads(f["potential_risks_json"] or "[]"),
                "uncertainties": json.loads(f["uncertainties_json"] or "[]"),
            }
            for f in frames
        ][:40],
        "existing_rule_alerts": existing_alerts,
    }

    prompt = (
        "You are Layer 2 of a hybrid video security alert engine. Review the correlated events, "
        "frame observations, risks, uncertainties, and existing Layer 1 rule alerts below.\n"
        "Identify ONLY genuinely suspicious or noteworthy contextual patterns that Layer 1 missed "
        "(e.g., prolonged presence, suspicious behavior, unattended items, repeated sensitive-area activity).\n"
        "RULES:\n"
        "1. NEVER invent frame_ids or events. Every proposal MUST cite valid frame_ids from the data.\n"
        "2. Do NOT duplicate existing_rule_alerts.\n"
        "3. If nothing additional warrants an alert, return {\"alerts\": []}.\n"
        "4. Return JSON ONLY: {\"alerts\": [{\"alert_title\": str, \"severity\": \"high\"|\"medium\"|\"low\", "
        "\"event_id\": str|null, \"reason\": str, \"evidence_frames\": [str], "
        "\"confidence\": float, \"recommendation\": str}]}\n\n"
        f"Data:\n{json.dumps(context, default=str)}"
    )

    response = groq_client.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=900,
        response_format={"type": "json_object"},
    )
    payload = extract_json_object(response["content"])
    proposals = payload.get("alerts") or []
    created: list[dict[str, Any]] = []
    for item in proposals:
        if not isinstance(item, dict):
            continue
        ev_frames = [str(f).strip() for f in (item.get("evidence_frames") or []) if str(f).strip()]
        if not ev_frames:
            continue
        try:
            alert = create_evidence_alert(
                conn,
                session_id,
                event_id=item.get("event_id"),
                severity=str(item.get("severity") or "medium"),
                headline=str(item.get("alert_title") or "Contextual security observation"),
                reason=str(item.get("reason") or "Contextual pattern flagged by Groq Security Analyst."),
                evidence_frame_ids=ev_frames,
                recommendation=str(item.get("recommendation") or "Review the associated video frames."),
                confidence=float(item["confidence"]) if item.get("confidence") is not None else None,
                rule="groq_analyst",
                created_by="groq_analyst",
            )
            if not alert.get("duplicate"):
                created.append(alert)
        except ValueError as exc:
            log.warning("Discarded invalid Groq alert proposal: %s", exc)
    return created


def acknowledge(conn: sqlite3.Connection, session_id: str, alert_id: str) -> None:
    with conn:
        conn.execute(
            "UPDATE alerts SET status = 'acknowledged' WHERE session_id = ? AND alert_id = ?",
            (session_id, alert_id),
        )


def resolve_alert(
    conn: sqlite3.Connection,
    session_id: str,
    alert_id: str,
    notes: str = "",
) -> None:
    with conn:
        conn.execute(
            "UPDATE alerts SET status = 'resolved', resolution_notes = ?, resolved_at = ? "
            "WHERE session_id = ? AND alert_id = ?",
            (notes.strip()[:500], _utc_now(), session_id, alert_id),
        )
