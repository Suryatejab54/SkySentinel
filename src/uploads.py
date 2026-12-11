"""Chunked, resumable, disk-based video upload manager supporting up to MAX_UPLOAD_SIZE_GB (default 2 GB).

Never loads an entire uploaded video into RAM. Streams chunks directly to disk,
validates file extension, MIME type, size, and OpenCV video integrity, and handles
duplicates and interrupted-upload recovery.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from .config import (
    ALLOWED_VIDEO_EXTENSIONS,
    ALLOWED_VIDEO_MIMES,
    get_max_upload_bytes,
)
from .video import extract_video_metadata

DEFAULT_CHUNK_SIZE = 5 * 1024 * 1024  # 5 MB chunks
STREAM_BUFFER_SIZE = 4 * 1024 * 1024  # 4 MB I/O buffer
STALE_UPLOAD_TTL_S = 24 * 3600


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment basename free of path traversal."""
    base = Path(filename).name.strip()
    safe = "".join(ch if ch.isalnum() or ch in (".", "-", "_") else "_" for ch in base)
    return safe[:160] or "uploaded_video.mp4"


def validate_upload_request(
    filename: str,
    file_size_bytes: int,
    mime_type: str | None = None,
    *,
    max_bytes: int | None = None,
) -> tuple[str, str]:
    """Validate filename extension, MIME type, and file size limit. Returns (safe_name, mime)."""
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix or 'unknown'}'. "
            f"Allowed formats: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}."
        )
    limit = max_bytes if max_bytes is not None else get_max_upload_bytes()
    if file_size_bytes <= 0:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if file_size_bytes > limit:
        limit_gb = limit / (1024 ** 3)
        raise ValueError(
            f"File size ({file_size_bytes / (1024 ** 3):.2f} GB) exceeds the configured "
            f"maximum upload limit of {limit_gb:.2f} GB."
        )
    mime = (mime_type or "application/octet-stream").split(";")[0].strip().lower()
    if mime and mime not in ALLOWED_VIDEO_MIMES:
        raise ValueError(
            f"Invalid MIME type '{mime}'. Expected a valid MP4, MOV, AVI, or MKV video stream."
        )
    return safe_name, mime


def _chunk_path(temp_dir: Path, chunk_index: int) -> Path:
    return temp_dir / f"chunk_{chunk_index:08d}.part"


def init_upload(
    conn: sqlite3.Connection,
    data_dir: str | Path,
    *,
    filename: str,
    file_size_bytes: int,
    mime_type: str = "application/octet-stream",
    zone: str = "entrance",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Initialize a chunked upload session on disk and in SQLite."""
    safe_name, mime = validate_upload_request(
        filename, file_size_bytes, mime_type, max_bytes=max_bytes
    )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    total_chunks = max(1, math.ceil(file_size_bytes / chunk_size))
    upload_id = f"upl-{uuid.uuid4().hex[:12]}"
    root = Path(data_dir)
    temp_dir = root / "uploads" / "tmp" / upload_id
    temp_dir.mkdir(parents=True, exist_ok=True)
    now = _utc_now()

    with conn:
        conn.execute(
            """INSERT INTO upload_sessions (
                   upload_id, filename, file_size_bytes, chunk_size, total_chunks,
                   received_chunks_json, mime_type, zone, status, temp_dir, created_at, updated_at
               ) VALUES (?, ?, ?, ?, ?, '[]', ?, ?, 'uploading', ?, ?, ?)""",
            (upload_id, safe_name, int(file_size_bytes), int(chunk_size), int(total_chunks),
             mime, zone, str(temp_dir), now, now),
        )
    return get_upload_status(conn, upload_id)


def save_chunk_stream(
    conn: sqlite3.Connection,
    upload_id: str,
    chunk_index: int,
    stream: BinaryIO,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Stream one upload chunk directly to a disk .part file without holding the full file in RAM."""
    row = conn.execute(
        "SELECT * FROM upload_sessions WHERE upload_id = ?",
        (upload_id,),
    ).fetchone()
    if not row:
        raise KeyError(f"Upload session '{upload_id}' not found.")
    if row["status"] in ("completed", "cancelled"):
        raise ValueError(f"Upload session '{upload_id}' is already {row['status']}.")
    total_chunks = int(row["total_chunks"])
    if chunk_index < 0 or chunk_index >= total_chunks:
        raise ValueError(f"chunk_index {chunk_index} out of range [0, {total_chunks - 1}].")

    temp_dir = Path(row["temp_dir"])
    temp_dir.mkdir(parents=True, exist_ok=True)
    part_path = _chunk_path(temp_dir, chunk_index)
    tmp_part = temp_dir / f"chunk_{chunk_index:08d}.writing"

    written = 0
    limit = max_bytes if max_bytes is not None else get_max_upload_bytes()
    with tmp_part.open("wb") as out:
        while True:
            buf = stream.read(STREAM_BUFFER_SIZE)
            if not buf:
                break
            written += len(buf)
            if written > limit:
                out.close()
                tmp_part.unlink(missing_ok=True)
                raise ValueError("Upload chunk exceeds maximum allowed size.")
            out.write(buf)
    tmp_part.replace(part_path)

    received = set(json.loads(row["received_chunks_json"] or "[]"))
    received.add(int(chunk_index))
    sorted_received = sorted(received)
    with conn:
        conn.execute(
            "UPDATE upload_sessions SET received_chunks_json = ?, updated_at = ? WHERE upload_id = ?",
            (json.dumps(sorted_received), _utc_now(), upload_id),
        )
    return get_upload_status(conn, upload_id)


def get_upload_status(conn: sqlite3.Connection, upload_id: str) -> dict[str, Any]:
    """Return chunk-level progress and recovery state for an upload session."""
    row = conn.execute(
        "SELECT * FROM upload_sessions WHERE upload_id = ?",
        (upload_id,),
    ).fetchone()
    if not row:
        raise KeyError(f"Upload session '{upload_id}' not found.")
    data = dict(row)
    received = json.loads(data.pop("received_chunks_json") or "[]")
    temp_dir = Path(data["temp_dir"])
    bytes_received = sum(
        _chunk_path(temp_dir, idx).stat().st_size
        for idx in received
        if _chunk_path(temp_dir, idx).is_file()
    )
    total_chunks = int(data["total_chunks"])
    missing = [i for i in range(total_chunks) if i not in set(received)]
    pct = round(min(100.0, (len(received) / max(1, total_chunks)) * 100.0), 1)
    return {
        **data,
        "received_chunks": received,
        "missing_chunks": missing,
        "chunks_received_count": len(received),
        "bytes_received": bytes_received,
        "progress_pct": pct,
    }


def complete_upload(
    conn: sqlite3.Connection,
    data_dir: str | Path,
    upload_id: str,
    *,
    allow_duplicate: bool = False,
) -> dict[str, Any]:
    """Assemble chunks sequentially on disk, compute streaming SHA-256, validate via OpenCV, and clean temp chunks."""
    status = get_upload_status(conn, upload_id)
    if status["status"] == "completed" and status.get("video_id"):
        video_row = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (status["video_id"],),
        ).fetchone()
        if video_row:
            return {"video": dict(video_row), "session_id": _session_for_video(conn, video_row["video_id"]), "duplicate": False}

    if status["missing_chunks"]:
        raise ValueError(
            f"Upload incomplete: missing {len(status['missing_chunks'])} chunk(s): "
            f"{status['missing_chunks'][:10]}"
        )

    root = Path(data_dir)
    temp_dir = Path(status["temp_dir"])
    video_id = f"vid-{uuid.uuid4().hex[:12]}"
    session_id = f"ses-{uuid.uuid4().hex[:12]}"
    dest_dir = root / "videos" / video_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(status["filename"])
    dest_path = dest_dir / safe_name

    hasher = hashlib.sha256()
    total_written = 0
    try:
        with dest_path.open("wb") as out_f:
            for idx in range(int(status["total_chunks"])):
                part = _chunk_path(temp_dir, idx)
                if not part.is_file():
                    raise ValueError(f"Missing chunk file on disk: {idx}")
                with part.open("rb") as in_f:
                    while True:
                        buf = in_f.read(STREAM_BUFFER_SIZE)
                        if not buf:
                            break
                        hasher.update(buf)
                        out_f.write(buf)
                        total_written += len(buf)

        sha256_hex = hasher.hexdigest()

        # Check for duplicate video by SHA-256
        existing = conn.execute(
            "SELECT * FROM videos WHERE sha256 = ? LIMIT 1",
            (sha256_hex,),
        ).fetchone()
        if existing and not allow_duplicate:
            shutil.rmtree(dest_dir, ignore_errors=True)
            shutil.rmtree(temp_dir, ignore_errors=True)
            existing_session = _session_for_video(conn, existing["video_id"])
            with conn:
                conn.execute(
                    """UPDATE upload_sessions
                       SET status = 'duplicate', video_id = ?, final_path = ?, updated_at = ?
                       WHERE upload_id = ?""",
                    (existing["video_id"], existing["storage_path"], _utc_now(), upload_id),
                )
            return {
                "video": dict(existing),
                "session_id": existing_session,
                "duplicate": True,
                "message": f"Duplicate video detected (matches already uploaded '{existing['filename']}').",
            }

        # Validate video integrity and extract metadata via OpenCV
        meta = extract_video_metadata(dest_path)
        now = _utc_now()
        with conn:
            conn.execute(
                """INSERT INTO videos (
                       video_id, filename, file_size_bytes, mime_type, sha256,
                       duration_s, width, height, fps, total_frames, storage_path,
                       upload_status, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?)""",
                (
                    video_id,
                    safe_name,
                    total_written,
                    status["mime_type"],
                    sha256_hex,
                    meta["duration_s"],
                    meta["width"],
                    meta["height"],
                    meta["fps"],
                    meta["total_frames"],
                    str(dest_path),
                    now,
                ),
            )
            conn.execute(
                """INSERT INTO sessions (session_id, video_id, label, zone, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, video_id, safe_name, status["zone"], now),
            )
            conn.execute(
                """UPDATE upload_sessions
                   SET status = 'completed', video_id = ?, final_path = ?, updated_at = ?
                   WHERE upload_id = ?""",
                (video_id, str(dest_path), now, upload_id),
            )
        shutil.rmtree(temp_dir, ignore_errors=True)
        video_row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        return {"video": dict(video_row), "session_id": session_id, "duplicate": False}
    except Exception as exc:
        shutil.rmtree(dest_dir, ignore_errors=True)
        with conn:
            conn.execute(
                "UPDATE upload_sessions SET status = 'failed', error_message = ?, updated_at = ? WHERE upload_id = ?",
                (str(exc)[:500], _utc_now(), upload_id),
            )
        raise


def _session_for_video(conn: sqlite3.Connection, video_id: str) -> str | None:
    row = conn.execute(
        "SELECT session_id FROM sessions WHERE video_id = ? LIMIT 1",
        (video_id,),
    ).fetchone()
    return row["session_id"] if row else None


def cancel_upload(conn: sqlite3.Connection, upload_id: str) -> None:
    row = conn.execute(
        "SELECT temp_dir FROM upload_sessions WHERE upload_id = ?",
        (upload_id,),
    ).fetchone()
    if row and row["temp_dir"]:
        shutil.rmtree(row["temp_dir"], ignore_errors=True)
    with conn:
        conn.execute(
            "UPDATE upload_sessions SET status = 'cancelled', updated_at = ? WHERE upload_id = ?",
            (_utc_now(), upload_id),
        )


def cleanup_stale_uploads(
    conn: sqlite3.Connection,
    data_dir: str | Path,
    *,
    ttl_s: int = STALE_UPLOAD_TTL_S,
) -> int:
    """Remove expired temporary chunk directories and mark interrupted uploads."""
    tmp_root = Path(data_dir) / "uploads" / "tmp"
    if not tmp_root.exists():
        return 0
    removed = 0
    now = time.time()
    for folder in tmp_root.iterdir():
        if folder.is_dir() and (now - folder.stat().st_mtime) > ttl_s:
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
            with conn:
                conn.execute(
                    "UPDATE upload_sessions SET status = 'expired', updated_at = ? "
                    "WHERE upload_id = ? AND status = 'uploading'",
                    (_utc_now(), folder.name),
                )
    return removed


def ingest_stream_via_chunks(
    conn: sqlite3.Connection,
    data_dir: str | Path,
    *,
    filename: str,
    file_size_bytes: int,
    stream: BinaryIO,
    mime_type: str = "application/octet-stream",
    zone: str = "entrance",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    allow_duplicate: bool = False,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Stream any file-like stream through the chunked upload pipeline without full-file RAM buffering."""
    import io

    session = init_upload(
        conn,
        data_dir,
        filename=filename,
        file_size_bytes=file_size_bytes,
        mime_type=mime_type,
        zone=zone,
        chunk_size=chunk_size,
        max_bytes=max_bytes,
    )
    upload_id = session["upload_id"]
    try:
        idx = 0
        while True:
            chunk_data = stream.read(chunk_size)
            if not chunk_data:
                break
            save_chunk_stream(conn, upload_id, idx, io.BytesIO(chunk_data), max_bytes=max_bytes)
            idx += 1
        return complete_upload(conn, data_dir, upload_id, allow_duplicate=allow_duplicate)
    except Exception:
        cancel_upload(conn, upload_id)
        raise
