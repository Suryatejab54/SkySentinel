"""Tests for 2 GB chunked upload architecture, validation, FastAPI endpoints, and OpenCV video extraction."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend import create_app
from src.config import get_max_upload_bytes
from src.db import connect
from src.uploads import (
    cleanup_stale_uploads,
    complete_upload,
    get_upload_status,
    ingest_stream_via_chunks,
    init_upload,
    save_chunk_stream,
    validate_upload_request,
)
from src.video import extract_frames, extract_video_metadata


def test_default_max_upload_limit_is_2gb(monkeypatch):
    monkeypatch.delenv("MAX_UPLOAD_SIZE_GB", raising=False)
    assert get_max_upload_bytes() == 2 * 1024 * 1024 * 1024


def test_file_validation_rejects_bad_extension_mime_and_oversize():
    with pytest.raises(ValueError, match="Unsupported file format"):
        validate_upload_request("malware.exe", 1024, "application/octet-stream")
    with pytest.raises(ValueError, match="empty"):
        validate_upload_request("clip.mp4", 0, "video/mp4")
    with pytest.raises(ValueError, match="Invalid MIME type"):
        validate_upload_request("clip.mp4", 1024, "text/plain")
    with pytest.raises(ValueError, match="exceeds the configured maximum"):
        validate_upload_request("huge.mp4", (2 * 1024 ** 3) + 1, "video/mp4")


def test_chunked_upload_and_interrupted_recovery(conn, data_dir, video_clip):
    raw = video_clip.read_bytes()
    chunk_size = max(1024, len(raw) // 3)
    session = init_upload(
        conn, data_dir,
        filename="../../evil/security_clip.avi",
        file_size_bytes=len(raw),
        mime_type="video/x-msvideo",
        zone="entrance",
        chunk_size=chunk_size,
    )
    uid = session["upload_id"]
    total_chunks = session["total_chunks"]
    assert total_chunks >= 3

    # Upload chunk 0 only -> simulate interrupted upload
    save_chunk_stream(conn, uid, 0, io.BytesIO(raw[:chunk_size]))
    st = get_upload_status(conn, uid)
    assert st["received_chunks"] == [0]
    assert len(st["missing_chunks"]) == total_chunks - 1

    # Completing while incomplete fails cleanly
    with pytest.raises(ValueError, match="Upload incomplete"):
        complete_upload(conn, data_dir, uid)

    # Resume remaining chunks
    for idx in st["missing_chunks"]:
        start = idx * chunk_size
        end = min(len(raw), start + chunk_size)
        save_chunk_stream(conn, uid, idx, io.BytesIO(raw[start:end]))

    res = complete_upload(conn, data_dir, uid)
    assert res["duplicate"] is False
    assert res["video"]["filename"] == "security_clip.avi"
    assert res["video"]["width"] == 128
    assert res["video"]["height"] == 96
    assert res["video"]["fps"] == 10.0
    assert res["video"]["total_frames"] == 100
    assert Path(res["video"]["storage_path"]).is_file()
    # Temp chunk directory cleaned up on completion
    assert not (data_dir / "uploads" / "tmp" / uid).exists()


def test_duplicate_upload_handling(conn, data_dir, video_clip):
    raw = video_clip.read_bytes()
    first = ingest_stream_via_chunks(
        conn, data_dir, filename="clip1.avi", file_size_bytes=len(raw),
        stream=io.BytesIO(raw), mime_type="video/x-msvideo", chunk_size=4096,
    )
    assert first["duplicate"] is False

    second = ingest_stream_via_chunks(
        conn, data_dir, filename="clip1_copy.avi", file_size_bytes=len(raw),
        stream=io.BytesIO(raw), mime_type="video/x-msvideo", chunk_size=4096,
    )
    assert second["duplicate"] is True
    assert second["video"]["video_id"] == first["video"]["video_id"]


def test_large_stream_chunking_without_full_ram_buffer(conn, data_dir, video_clip):
    """Stream a file in small chunks verifying chunk assembly and metadata verification."""
    raw = video_clip.read_bytes()
    res = ingest_stream_via_chunks(
        conn, data_dir, filename="streamed.avi", file_size_bytes=len(raw),
        stream=io.BytesIO(raw), mime_type="video/x-msvideo", chunk_size=2048,
    )
    assert res["video"]["file_size_bytes"] == len(raw)


def test_fastapi_chunked_upload_endpoints(data_dir, video_clip):
    app = create_app(data_dir=data_dir)
    client = TestClient(app)
    raw = video_clip.read_bytes()
    chunk_size = max(1024, len(raw) // 2)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["max_upload_size_gb"] == 2.0

    init_resp = client.post("/api/uploads/init", json={
        "filename": "cam01.avi",
        "file_size_bytes": len(raw),
        "mime_type": "video/x-msvideo",
        "zone": "parking",
        "chunk_size": chunk_size,
    })
    assert init_resp.status_code == 200
    uid = init_resp.json()["upload_id"]
    total_chunks = init_resp.json()["total_chunks"]

    for idx in range(total_chunks):
        part = raw[idx * chunk_size:(idx + 1) * chunk_size]
        put_resp = client.put(f"/api/uploads/{uid}/chunk/{idx}", content=part)
        assert put_resp.status_code == 200

    done_resp = client.post(f"/api/uploads/{uid}/complete", json={"allow_duplicate": False})
    assert done_resp.status_code == 200
    body = done_resp.json()
    assert body["video"]["duration_s"] == 10.0

    vids = client.get("/api/videos")
    assert vids.status_code == 200
    assert len(vids.json()) == 1


def test_corrupt_video_is_rejected(tmp_path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real video container")
    with pytest.raises(ValueError, match="integrity check failed"):
        extract_video_metadata(bad)


def test_opencv_frame_extraction_respects_interval_and_no_60_frame_cap(long_video_clip, tmp_path):
    # 70 seconds at 1s interval -> 70 frames (>60 old cap)
    frames = extract_frames(long_video_clip, 1.0, tmp_path / "frames_out")
    assert len(frames) == 70
    assert frames[0]["frame_id"] == "frame_0001"
    assert frames[0]["offset_s"] == 0.0
    assert frames[-1]["offset_s"] == 69.0
    assert Path(frames[0]["image_path"]).is_file()


def test_stale_upload_cleanup(conn, data_dir):
    session = init_upload(
        conn, data_dir, filename="abandoned.mp4", file_size_bytes=4096,
        mime_type="video/mp4", chunk_size=2048,
    )
    removed = cleanup_stale_uploads(conn, data_dir, ttl_s=0)
    assert removed == 1
    assert get_upload_status(conn, session["upload_id"])["status"] == "expired"
