"""FastAPI backend for 2 GB chunked/resumable video uploads and background analysis jobs."""
from __future__ import annotations

import logging
import socket
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    Config,
    get_backend_url,
    get_data_dir,
    get_env,
    get_max_upload_bytes,
    get_max_upload_gb,
)
from .db import connect
from .embeddings import LocalEmbedder
from .llm import GeminiVisionClient, GroqAgentClient
from .tools import list_jobs, list_videos
from .uploads import (
    DEFAULT_CHUNK_SIZE,
    cancel_upload,
    cleanup_stale_uploads,
    complete_upload,
    get_upload_status,
    init_upload,
    save_chunk_stream,
)
from .vector_store import FaissFrameStore
from .video import process_video_session

log = logging.getLogger("skysentinel.backend")

_SERVER_LOCK = threading.Lock()
_SERVER_STARTED = False


def get_db_path(data_dir: Path | None = None) -> Path:
    root = data_dir or get_data_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root / "skysentinel.db"


class InitUploadRequest(BaseModel):
    filename: str
    file_size_bytes: int = Field(..., gt=0)
    mime_type: str = "application/octet-stream"
    zone: str = "entrance"
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)


class CompleteUploadRequest(BaseModel):
    allow_duplicate: bool = False


class ProcessVideoRequest(BaseModel):
    zone: str = "entrance"
    sampling_interval_s: float = Field(default=5.0, gt=0)
    batch_size: int = Field(default=5, ge=1, le=50)
    max_frames: int | None = Field(default=None, ge=1)
    recording_start_iso: str | None = None
    gemini_model: str | None = None
    groq_model: str | None = None
    resume_job_id: str | None = None


def create_app(data_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="SkySentinel Video Upload & Analysis API", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _data_root() -> Path:
        return data_dir or get_data_dir()

    def _conn():
        return connect(get_db_path(_data_root()))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "max_upload_size_gb": get_max_upload_gb(),
            "max_upload_bytes": get_max_upload_bytes(),
            "chunk_size_bytes": DEFAULT_CHUNK_SIZE,
        }

    @app.post("/api/uploads/init")
    def api_init_upload(payload: InitUploadRequest) -> dict[str, Any]:
        conn = _conn()
        try:
            cleanup_stale_uploads(conn, _data_root())
            return init_upload(
                conn,
                _data_root(),
                filename=payload.filename,
                file_size_bytes=payload.file_size_bytes,
                mime_type=payload.mime_type,
                zone=payload.zone,
                chunk_size=payload.chunk_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            conn.close()

    @app.put("/api/uploads/{upload_id}/chunk/{chunk_index}")
    async def api_put_chunk(upload_id: str, chunk_index: int, request: Request) -> dict[str, Any]:
        conn = _conn()
        try:
            body = await request.body()
            import io
            return save_chunk_stream(conn, upload_id, chunk_index, io.BytesIO(body))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            conn.close()

    @app.post("/api/uploads/{upload_id}/chunk/{chunk_index}")
    async def api_post_chunk_multipart(
        upload_id: str,
        chunk_index: int,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        conn = _conn()
        try:
            return save_chunk_stream(conn, upload_id, chunk_index, file.file)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            conn.close()

    @app.get("/api/uploads/{upload_id}/status")
    def api_upload_status(upload_id: str) -> dict[str, Any]:
        conn = _conn()
        try:
            return get_upload_status(conn, upload_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        finally:
            conn.close()

    @app.post("/api/uploads/{upload_id}/complete")
    def api_complete_upload(
        upload_id: str,
        payload: CompleteUploadRequest | None = None,
    ) -> dict[str, Any]:
        conn = _conn()
        try:
            allow_dup = payload.allow_duplicate if payload else False
            return complete_upload(conn, _data_root(), upload_id, allow_duplicate=allow_dup)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            conn.close()

    @app.delete("/api/uploads/{upload_id}")
    def api_cancel_upload(upload_id: str) -> dict[str, str]:
        conn = _conn()
        try:
            cancel_upload(conn, upload_id)
            return {"status": "cancelled", "upload_id": upload_id}
        finally:
            conn.close()

    @app.get("/api/videos")
    def api_list_videos() -> list[dict[str, Any]]:
        conn = _conn()
        try:
            return list_videos(conn)
        finally:
            conn.close()

    def _run_background_analysis(
        video_id: str,
        session_id: str,
        storage_path: str,
        payload: ProcessVideoRequest,
    ) -> None:
        root = _data_root()
        conn = connect(get_db_path(root))
        try:
            gemini_key = get_env("GEMINI_API_KEY")
            groq_key = get_env("GROQ_API_KEY")
            g_model = payload.gemini_model or get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            q_model = payload.groq_model or get_env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
            gemini_client = GeminiVisionClient(api_key=gemini_key, model=g_model, conn=conn)
            groq_client = GroqAgentClient(api_key=groq_key, model=q_model, conn=conn) if groq_key else None
            vector_store = FaissFrameStore(root / "faiss", LocalEmbedder(conn=conn))
            rec_start = (
                datetime.fromisoformat(payload.recording_start_iso)
                if payload.recording_start_iso
                else datetime.now().replace(microsecond=0)
            )
            process_video_session(
                conn,
                video_id=video_id,
                session_id=session_id,
                video_path=storage_path,
                frames_dir=root / "frames" / video_id,
                zone=payload.zone,
                recording_start=rec_start,
                interval_s=payload.sampling_interval_s,
                cfg=Config(),
                gemini_client=gemini_client,
                groq_client=groq_client,
                vector_store=vector_store,
                batch_size=payload.batch_size,
                max_frames=payload.max_frames,
                resume_job_id=payload.resume_job_id,
            )
        except Exception as exc:
            log.exception("Background video analysis failed for %s: %s", video_id, exc)
        finally:
            conn.close()

    @app.post("/api/videos/{video_id}/process")
    def api_process_video(
        video_id: str,
        payload: ProcessVideoRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        if not get_env("GEMINI_API_KEY"):
            raise HTTPException(
                status_code=400,
                detail="GEMINI_API_KEY is missing. Configure it before starting Gemini Vision analysis.",
            )
        conn = _conn()
        try:
            vid = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
            if not vid:
                raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
            ses = conn.execute("SELECT session_id FROM sessions WHERE video_id = ?", (video_id,)).fetchone()
            if not ses:
                raise HTTPException(status_code=404, detail=f"Session for video '{video_id}' not found.")
            background_tasks.add_task(
                _run_background_analysis,
                video_id,
                ses["session_id"],
                vid["storage_path"],
                payload,
            )
            return {
                "status": "queued",
                "video_id": video_id,
                "session_id": ses["session_id"],
            }
        finally:
            conn.close()

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        conn = _conn()
        try:
            row = conn.execute("SELECT * FROM processing_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
            return dict(row)
        finally:
            conn.close()

    @app.get("/api/jobs")
    def api_list_jobs(video_id: str | None = None) -> list[dict[str, Any]]:
        conn = _conn()
        try:
            return list_jobs(conn, video_id)
        finally:
            conn.close()

    return app


app = create_app()


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def ensure_embedded_backend() -> str:
    """Start the FastAPI upload/processing backend in a daemon thread if not already listening."""
    global _SERVER_STARTED
    url = get_backend_url()
    host = get_env("BACKEND_HOST", "127.0.0.1") or "127.0.0.1"
    port = int(get_env("BACKEND_PORT", "8000") or "8000")

    with _SERVER_LOCK:
        if _SERVER_STARTED or _is_port_open(host, port):
            _SERVER_STARTED = True
            return url
        import uvicorn
        config = uvicorn.Config(
            create_app(),
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True, name="skysentinel-fastapi")
        thread.start()
        _SERVER_STARTED = True
        return url
