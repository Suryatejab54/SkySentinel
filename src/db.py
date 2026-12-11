"""SQLite schema, connection management, and lightweight helpers.

Idempotent initialization safe to run on every startup. Zero simulated data seeding.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id        TEXT PRIMARY KEY,
    filename        TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    mime_type       TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    duration_s      REAL,
    width           INTEGER,
    height          INTEGER,
    fps             REAL,
    total_frames    INTEGER,
    storage_path    TEXT NOT NULL,
    upload_status   TEXT NOT NULL DEFAULT 'completed',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS upload_sessions (
    upload_id            TEXT PRIMARY KEY,
    filename             TEXT NOT NULL,
    file_size_bytes      INTEGER NOT NULL,
    chunk_size           INTEGER NOT NULL,
    total_chunks         INTEGER NOT NULL,
    received_chunks_json TEXT NOT NULL DEFAULT '[]',
    mime_type            TEXT NOT NULL,
    zone                 TEXT NOT NULL DEFAULT 'entrance',
    status               TEXT NOT NULL DEFAULT 'initialized',
    temp_dir             TEXT NOT NULL,
    final_path           TEXT,
    video_id             TEXT,
    error_message        TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    video_id   TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
    label      TEXT NOT NULL,
    zone       TEXT NOT NULL DEFAULT 'entrance',
    created_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS processing_jobs (
    job_id                  TEXT PRIMARY KEY,
    video_id                TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    session_id              TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    status                  TEXT NOT NULL,
    sampling_interval_s     REAL NOT NULL,
    batch_size              INTEGER NOT NULL DEFAULT 5,
    max_frames              INTEGER,
    vision_provider         TEXT NOT NULL DEFAULT 'gemini',
    model_name              TEXT NOT NULL DEFAULT '',
    total_frames_to_process INTEGER NOT NULL DEFAULT 0,
    processed_frames        INTEGER NOT NULL DEFAULT 0,
    failed_frames           INTEGER NOT NULL DEFAULT 0,
    last_checkpoint_frame   INTEGER NOT NULL DEFAULT -1,
    api_calls_count         INTEGER NOT NULL DEFAULT 0,
    cache_hits_count        INTEGER NOT NULL DEFAULT 0,
    error_message           TEXT,
    started_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    completed_at            TEXT
);

CREATE TABLE IF NOT EXISTS frames (
    session_id               TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    frame_id                 TEXT NOT NULL,
    video_id                 TEXT,
    frame_index              INTEGER NOT NULL DEFAULT 0,
    offset_s                 REAL NOT NULL DEFAULT 0.0,
    ts                       TEXT NOT NULL,
    zone                     TEXT NOT NULL,
    description              TEXT NOT NULL,
    activities_json          TEXT NOT NULL DEFAULT '[]',
    spatial_relationships    TEXT NOT NULL DEFAULT '[]',
    environmental_conditions TEXT NOT NULL DEFAULT '',
    potential_risks_json     TEXT NOT NULL DEFAULT '[]',
    uncertainties_json       TEXT NOT NULL DEFAULT '[]',
    raw_model_response       TEXT,
    source                   TEXT NOT NULL,
    image_path               TEXT,
    embedding_id             INTEGER,
    analyzed_at              TEXT,
    PRIMARY KEY (session_id, frame_id)
);

CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    frame_id    TEXT NOT NULL,
    object_type TEXT NOT NULL,
    confidence  REAL NOT NULL,
    track_id    TEXT,
    color       TEXT,
    action      TEXT,
    attributes  TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (session_id, frame_id) REFERENCES frames(session_id, frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    event_id    TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    object_type TEXT NOT NULL,
    label       TEXT NOT NULL,
    zone        TEXT NOT NULL,
    start_ts    TEXT NOT NULL,
    end_ts      TEXT NOT NULL,
    duration_s  REAL NOT NULL,
    confidence  REAL NOT NULL,
    quality     TEXT NOT NULL,
    association TEXT NOT NULL,
    visit_no    INTEGER,
    summary     TEXT NOT NULL,
    status      TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id)
);

CREATE TABLE IF NOT EXISTS event_frames (
    session_id TEXT NOT NULL,
    event_id   TEXT NOT NULL,
    frame_id   TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id, frame_id),
    FOREIGN KEY (session_id, event_id) REFERENCES events(session_id, event_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    session_id       TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    alert_id         TEXT NOT NULL,
    kind             TEXT NOT NULL CHECK (kind IN ('alert', 'suppressed', 'insight')),
    rule             TEXT NOT NULL,
    severity         TEXT NOT NULL,
    ts               TEXT NOT NULL,
    zone             TEXT NOT NULL,
    headline         TEXT NOT NULL,
    rationale        TEXT NOT NULL,
    recommendation   TEXT NOT NULL,
    confidence       REAL,
    quality          TEXT NOT NULL,
    origin           TEXT NOT NULL,
    status           TEXT NOT NULL,
    event_id         TEXT,
    dedupe_key       TEXT NOT NULL,
    created_by       TEXT NOT NULL DEFAULT 'rule_engine',
    resolution_notes TEXT,
    resolved_at      TEXT,
    PRIMARY KEY (session_id, alert_id)
);

CREATE TABLE IF NOT EXISTS alert_frames (
    session_id TEXT NOT NULL,
    alert_id   TEXT NOT NULL,
    frame_id   TEXT NOT NULL,
    PRIMARY KEY (session_id, alert_id, frame_id),
    FOREIGN KEY (session_id, alert_id) REFERENCES alerts(session_id, alert_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_memory (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role              TEXT NOT NULL,
    content           TEXT NOT NULL,
    tool_calls_json   TEXT NOT NULL DEFAULT '[]',
    cited_frames_json TEXT NOT NULL DEFAULT '[]',
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vision_cache (
    frame_hash    TEXT NOT NULL,
    model_name    TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (frame_hash, model_name)
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    text_hash   TEXT NOT NULL,
    model_name  TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    dim         INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (text_hash, model_name)
);

CREATE TABLE IF NOT EXISTS usage_stats (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    provider   TEXT NOT NULL,
    operation  TEXT NOT NULL,
    model_name TEXT NOT NULL,
    status     TEXT NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    tokens     INTEGER NOT NULL DEFAULT 0,
    detail     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_videos_sha ON videos (sha256);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames (session_id, ts);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames (session_id, zone);
CREATE INDEX IF NOT EXISTS idx_frames_video ON frames (video_id);
CREATE INDEX IF NOT EXISTS idx_detections_type ON detections (session_id, object_type);
CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections (session_id, frame_id);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (session_id, start_ts);
CREATE INDEX IF NOT EXISTS idx_events_type ON events (session_id, object_type);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events (session_id, zone);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts (session_id, ts);
CREATE INDEX IF NOT EXISTS idx_agent_memory_session ON agent_memory (session_id, id);
CREATE INDEX IF NOT EXISTS idx_jobs_video ON processing_jobs (video_id, started_at);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode and foreign keys enabled."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def query(conn: sqlite3.Connection, sql: str, params: tuple | list = ()) -> list[dict]:
    """Execute a read query and return rows as dictionaries."""
    return [dict(row) for row in conn.execute(sql, params)]
