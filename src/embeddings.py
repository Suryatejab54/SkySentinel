"""Local Hugging Face embedding pipeline using Sentence Transformers with SQLite caching."""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from .config import DEFAULT_EMBEDDING_MODEL, get_env

log = logging.getLogger("skysentinel.embeddings")

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, object] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_embedding_model_name(model_name: str | None = None) -> str:
    return model_name or get_env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL) or DEFAULT_EMBEDDING_MODEL


def load_embedding_model(model_name: str | None = None):
    """Load and cache the SentenceTransformer model locally in memory."""
    name = get_embedding_model_name(model_name)
    with _MODEL_LOCK:
        if name not in _LOADED_MODELS:
            from sentence_transformers import SentenceTransformer
            log.info("Loading local SentenceTransformer model: %s", name)
            _LOADED_MODELS[name] = SentenceTransformer(name)
        return _LOADED_MODELS[name]


def embedding_model_status(model_name: str | None = None) -> dict:
    """Check whether sentence-transformers is available and whether the model is loaded/cached."""
    name = get_embedding_model_name(model_name)
    loaded = name in _LOADED_MODELS
    cached_locally = False
    try:
        from huggingface_hub import try_to_load_from_cache
        res = try_to_load_from_cache(repo_id=name, filename="modules.json")
        cached_locally = res is not None and isinstance(res, str)
    except Exception:
        cached_locally = False
    return {
        "model_name": name,
        "loaded_in_memory": loaded,
        "cached_on_disk": cached_locally,
        "ready": loaded or cached_locally,
    }


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (vec / norm).astype(np.float32)


def frame_embedding_text(frame: dict, event_summaries: list[str] | None = None) -> str:
    """Compose a rich, structured text representation of a frame for semantic indexing."""
    parts: list[str] = []
    if frame.get("zone"):
        parts.append(f"Zone: {frame['zone'].replace('_', ' ')}.")
    if frame.get("ts"):
        parts.append(f"Time: {frame['ts']}.")
    if frame.get("description"):
        parts.append(f"Scene: {frame['description']}")
    if frame.get("objects"):
        parts.append(f"Objects observed: {frame['objects']}.")
    activities = frame.get("activities") or []
    if isinstance(activities, str):
        try:
            import json
            activities = json.loads(activities)
        except Exception:
            activities = [activities] if activities else []
    if activities:
        parts.append(f"Activities: {', '.join(activities)}.")
    if frame.get("environmental_conditions"):
        parts.append(f"Environment: {frame['environmental_conditions']}.")
    risks = frame.get("potential_risks") or []
    if risks:
        parts.append(f"Potential risks: {', '.join(risks)}.")
    if event_summaries:
        parts.append(f"Event context: {' '.join(event_summaries)}.")
    return " ".join(parts).strip()


class LocalEmbedder:
    """Generates L2-normalized local embeddings with SQLite persistence cache."""

    def __init__(self, model_name: str | None = None, conn: sqlite3.Connection | None = None):
        self.model_name = get_embedding_model_name(model_name)
        self.conn = conn

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        """Embed one or more strings into L2-normalized float32 vectors."""
        cleaned = [t.strip() if t and t.strip() else "empty observation" for t in texts]
        if not cleaned:
            return np.zeros((0, 384), dtype=np.float32)

        results: list[np.ndarray | None] = [None] * len(cleaned)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in cleaned]

        if self.conn is not None:
            for idx, h in enumerate(hashes):
                row = self.conn.execute(
                    "SELECT vector_blob, dim FROM embedding_cache WHERE text_hash = ? AND model_name = ?",
                    (h, self.model_name),
                ).fetchone()
                if row:
                    vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
                    if vec.shape[0] == row["dim"]:
                        results[idx] = vec
                        continue
                missing_indices.append(idx)
                missing_texts.append(cleaned[idx])
        else:
            missing_indices = list(range(len(cleaned)))
            missing_texts = cleaned

        if missing_texts:
            model = load_embedding_model(self.model_name)
            encoded = model.encode(
                missing_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            encoded = _normalize(np.asarray(encoded, dtype=np.float32))
            now = _utc_now()
            for pos, orig_idx in enumerate(missing_indices):
                vec = encoded[pos]
                results[orig_idx] = vec
                if self.conn is not None:
                    try:
                        with self.conn:
                            self.conn.execute(
                                """INSERT OR REPLACE INTO embedding_cache
                                   (text_hash, model_name, vector_blob, dim, created_at)
                                   VALUES (?, ?, ?, ?, ?)""",
                                (hashes[orig_idx], self.model_name, vec.tobytes(), int(vec.shape[0]), now),
                            )
                    except Exception:
                        pass

        stacked = np.vstack([r for r in results if r is not None])
        return _normalize(stacked)

    def embed_query(self, query_text: str) -> np.ndarray:
        """Embed a single query string into shape (1, dim) float32 array."""
        return self.embed_texts([query_text])
