"""OpenCV video metadata extraction, frame sampling, batch Gemini Vision analysis, and checkpoint resume."""
from __future__ import annotations

import logging
import math
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from .config import ALLOWED_VIDEO_EXTENSIONS, Config
from .db import query
from .llm import GeminiVisionClient, GroqAgentClient
from .pipeline import evaluate_events_with_groq, rebuild, upsert_frame_checkpoint

log = logging.getLogger("skysentinel.video")

SAMPLING_PRESETS = {
    "Every 1 second": 1.0,
    "Every 2 seconds": 2.0,
    "Every 5 seconds": 5.0,
    "Every 10 seconds": 10.0,
}

FrameLabeller = Callable[[str, str, str, str], dict[str, Any]]
ProgressCallback = Callable[[int, int, str], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def format_offset(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def extract_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Validate that a file is a readable video via OpenCV and extract metadata."""
    import cv2

    path = Path(video_path)
    if not path.is_file():
        raise ValueError(f"Video file not found: {path.name}")
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{path.suffix}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Video integrity check failed: OpenCV could not open the file.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not fps or math.isnan(fps) or fps <= 0:
            raise ValueError("Video integrity check failed: invalid or missing FPS metadata.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("Video integrity check failed: could not decode the first frame.")
        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        if total_frames <= 0:
            # Count frames if container metadata omitted frame count
            count = 1
            while capture.grab():
                count += 1
            total_frames = count
        duration_s = round(total_frames / fps, 2) if fps > 0 else 0.0
    finally:
        capture.release()

    return {
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "file_size_bytes": path.stat().st_size,
    }


def extract_frames(
    video_path: str | Path,
    interval_s: float,
    out_dir: str | Path,
    *,
    max_frames: int | None = None,
) -> list[dict[str, Any]]:
    """Sample frames from a real video using OpenCV at interval_s without arbitrary caps.

    Returns list of dicts with frame_index, offset_s, timestamp_str, image_path.
    """
    import cv2

    if interval_s <= 0:
        raise ValueError("Sampling interval must be greater than 0 seconds.")

    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) if capture.isOpened() else 0.0
        if not fps or math.isnan(fps) or fps <= 0:
            raise ValueError("This file could not be read as a valid video.")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        step = max(1, round(fps * interval_s))
        sampled: list[dict[str, Any]] = []
        index = 0
        while capture.grab():
            if max_frames is not None and len(sampled) >= max_frames:
                break
            if index % step == 0:
                ok, image = capture.retrieve()
                if ok and image is not None:
                    seq = len(sampled) + 1
                    frame_id = f"frame_{seq:04d}"
                    offset_s = round(index / fps, 3)
                    path = out / f"{frame_id}.jpg"
                    cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    sampled.append({
                        "frame_id": frame_id,
                        "frame_index": index,
                        "offset_s": offset_s,
                        "offset_clock": format_offset(offset_s),
                        "image_path": str(path),
                    })
            index += 1
    finally:
        capture.release()

    if not sampled:
        raise ValueError("No frames could be decoded from this video.")
    return sampled


def process_video_session(
    conn: sqlite3.Connection,
    *,
    video_id: str,
    session_id: str,
    video_path: str | Path,
    frames_dir: str | Path,
    zone: str,
    recording_start: datetime,
    interval_s: float,
    cfg: Config,
    gemini_client: GeminiVisionClient | None = None,
    groq_client: GroqAgentClient | None = None,
    vector_store=None,
    batch_size: int = 5,
    max_frames: int | None = None,
    resume_job_id: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Extract frames, analyse in batches with Gemini Vision, checkpoint to SQLite, correlate, and index."""
    if gemini_client is None:
        raise ValueError("Gemini Vision client is required to analyse video frames. Configure GEMINI_API_KEY first.")

    sampled = extract_frames(video_path, interval_s, frames_dir, max_frames=max_frames)
    total = len(sampled)

    # Create or resume processing job
    if resume_job_id:
        job_row = conn.execute(
            "SELECT * FROM processing_jobs WHERE job_id = ?",
            (resume_job_id,),
        ).fetchone()
        if not job_row:
            raise ValueError(f"Processing job '{resume_job_id}' not found.")
        job_id = resume_job_id
        with conn:
            conn.execute(
                "UPDATE processing_jobs SET status = 'running', error_message = NULL, updated_at = ? WHERE job_id = ?",
                (_utc_now(), job_id),
            )
    else:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        with conn:
            conn.execute(
                """INSERT INTO processing_jobs (
                       job_id, video_id, session_id, status, sampling_interval_s, batch_size,
                       max_frames, vision_provider, model_name, total_frames_to_process,
                       processed_frames, failed_frames, last_checkpoint_frame, started_at, updated_at
                   ) VALUES (?, ?, ?, 'running', ?, ?, ?, 'gemini', ?, ?, 0, 0, -1, ?, ?)""",
                (
                    job_id, video_id, session_id, interval_s, batch_size, max_frames,
                    gemini_client.model, total, _utc_now(), _utc_now(),
                ),
            )

    # Identify already successfully analysed frames so we never re-analyse them unnecessarily
    already_done = {
        r["frame_id"]
        for r in query(
            conn,
            "SELECT frame_id FROM frames WHERE session_id = ? AND source LIKE 'model:%'",
            (session_id,),
        )
    }

    processed_count = len(already_done)
    failed_count = 0
    api_calls = 0
    cache_hits = 0
    warnings: list[str] = []

    try:
        for batch_start in range(0, total, max(1, batch_size)):
            batch = sampled[batch_start: batch_start + max(1, batch_size)]
            for item in batch:
                fid = item["frame_id"]
                offset_s = item["offset_s"]
                ts_iso = (recording_start + timedelta(seconds=offset_s)).isoformat(timespec="seconds")

                if fid in already_done:
                    if progress_cb:
                        progress_cb(processed_count, total, f"Skipping already analysed {fid}")
                    continue

                if progress_cb:
                    progress_cb(processed_count, total, f"Analysing {fid} ({item['offset_clock']}) with Gemini Vision…")

                try:
                    vision = gemini_client.analyze_frame(
                        item["image_path"],
                        frame_id=fid,
                        timestamp=item["offset_clock"],
                        zone=zone,
                    )
                    if vision.get("cache_hit"):
                        cache_hits += 1
                    else:
                        api_calls += 1

                    frame_record = {
                        "frame_id": fid,
                        "video_id": video_id,
                        "frame_index": item["frame_index"],
                        "offset_s": offset_s,
                        "ts": ts_iso,
                        "zone": zone,
                        "description": vision["description"],
                        "activities": vision["activities"],
                        "spatial_relationships": vision["spatial_relationships"],
                        "environmental_conditions": vision["environmental_conditions"],
                        "potential_risks": vision["potential_risks"],
                        "uncertainties": vision["uncertainties"],
                        "raw_model_response": vision["raw_model_response"],
                        "source": f"model:{gemini_client.model}",
                        "image_path": item["image_path"],
                        "detections": vision["objects"],
                    }
                    upsert_frame_checkpoint(conn, session_id, frame_record, video_id=video_id)
                    already_done.add(fid)
                    processed_count += 1
                except Exception as exc:
                    failed_count += 1
                    msg = f"{fid} ({item['offset_clock']}): {type(exc).__name__}: {exc}"
                    warnings.append(msg)
                    log.warning("Frame analysis failed for %s: %s", fid, exc)
                    if processed_count == 0 and failed_count >= min(3, total):
                        raise RuntimeError(f"Vision analysis failed on initial frames: {exc}") from exc

            # Save batch checkpoint
            last_idx = batch[-1]["frame_index"]
            with conn:
                conn.execute(
                    """UPDATE processing_jobs
                       SET processed_frames = ?, failed_frames = ?, last_checkpoint_frame = ?,
                           api_calls_count = ?, cache_hits_count = ?, updated_at = ?
                       WHERE job_id = ?""",
                    (processed_count, failed_count, last_idx, api_calls, cache_hits, _utc_now(), job_id),
                )

        # Correlate events, evaluate Layer 1 deterministic rules, and rebuild FAISS index
        rebuild(conn, session_id, cfg, vector_store=vector_store)

        # Optional Layer 2 Groq Security Analyst contextual evaluation
        groq_alerts: list[dict] = []
        if groq_client and groq_client.api_key:
            try:
                groq_alerts = evaluate_events_with_groq(conn, session_id, groq_client)
            except Exception as exc:
                warnings.append(f"Groq Layer 2 alert review skipped ({type(exc).__name__}): {exc}")

        final_status = "completed" if failed_count == 0 else "completed_with_warnings"
        with conn:
            conn.execute(
                """UPDATE processing_jobs
                   SET status = ?, processed_frames = ?, failed_frames = ?,
                       api_calls_count = ?, cache_hits_count = ?,
                       error_message = ?, updated_at = ?, completed_at = ?
                   WHERE job_id = ?""",
                (
                    final_status,
                    processed_count,
                    failed_count,
                    api_calls,
                    cache_hits,
                    "\n".join(warnings[:10]) if warnings else None,
                    _utc_now(),
                    _utc_now(),
                    job_id,
                ),
            )

        if progress_cb:
            progress_cb(total, total, "Analysis complete.")

        return {
            "job_id": job_id,
            "video_id": video_id,
            "session_id": session_id,
            "status": final_status,
            "total_sampled": total,
            "processed_frames": processed_count,
            "failed_frames": failed_count,
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "groq_alerts_added": len(groq_alerts),
            "warnings": warnings,
        }
    except Exception as exc:
        with conn:
            conn.execute(
                """UPDATE processing_jobs
                   SET status = 'failed', processed_frames = ?, failed_frames = ?,
                       api_calls_count = ?, cache_hits_count = ?,
                       error_message = ?, updated_at = ?
                   WHERE job_id = ?""",
                (processed_count, failed_count, api_calls, cache_hits, str(exc)[:500], _utc_now(), job_id),
            )
        raise
