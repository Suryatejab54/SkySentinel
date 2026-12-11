"""Site security policy, model configuration, and environment validation."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]

DEFAULT_MAX_UPLOAD_SIZE_GB = 2.0
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")
ALLOWED_VIDEO_MIMES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/avi",
    "video/msvideo",
    "video/x-matroska",
    "video/mkv",
    "application/octet-stream",
}

VEHICLE_TYPES = ("vehicle", "truck", "car", "van", "bus", "motorcycle", "bicycle", "suv", "pickup")
UNATTENDED_OBJECT_TYPES = ("bag", "backpack", "package", "box", "suitcase")
OBJECT_TYPES = ("person",) + VEHICLE_TYPES + ("animal",) + UNATTENDED_OBJECT_TYPES + ("object",)

RULE_NAMES = {
    "loitering": "Prolonged presence / Loitering",
    "restricted_zone": "Restricted-zone entry",
    "after_hours_person": "After-hours person in sensitive zone",
    "unattended_object": "Unattended object across multiple observations",
    "repeated_presence": "Repeated presence in sensitive area",
    "repeat_vehicle": "Repeat vehicle appearance (insight only)",
    "groq_analyst": "Groq Security Analyst contextual assessment",
}


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable cleanly (returning None for blank strings)."""
    val = os.getenv(name)
    if val is not None and val.strip():
        return val.strip()
    return default


def get_data_dir() -> Path:
    """Return configured persistent storage root directory."""
    raw = get_env("SKYSENTINEL_DATA_DIR")
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parent.parent / "data"


def get_max_upload_bytes() -> int:
    """Return configured maximum video upload size in bytes (default 2 GB)."""
    raw = get_env("MAX_UPLOAD_SIZE_GB", str(DEFAULT_MAX_UPLOAD_SIZE_GB))
    try:
        gb = float(raw)
    except (TypeError, ValueError):
        gb = DEFAULT_MAX_UPLOAD_SIZE_GB
    if gb <= 0:
        gb = DEFAULT_MAX_UPLOAD_SIZE_GB
    return int(gb * 1024 * 1024 * 1024)


def get_max_upload_gb() -> float:
    return round(get_max_upload_bytes() / (1024 ** 3), 2)


def get_backend_url() -> str:
    host = get_env("BACKEND_HOST", "127.0.0.1")
    port = get_env("BACKEND_PORT", "8000")
    return get_env("BACKEND_URL", f"http://{host}:{port}")


def validate_api_config(
    gemini_key: str | None = None,
    groq_key: str | None = None,
    gemini_model: str | None = None,
    groq_model: str | None = None,
    embedding_model: str | None = None,
) -> dict:
    """Validate runtime API & model configuration without leaking secrets."""
    g_key = gemini_key if gemini_key is not None else get_env("GEMINI_API_KEY")
    q_key = groq_key if groq_key is not None else get_env("GROQ_API_KEY")
    g_model = gemini_model or get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    q_model = groq_model or get_env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    e_model = embedding_model or get_env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    errors: list[str] = []
    warnings: list[str] = []
    if not g_key:
        errors.append("GEMINI_API_KEY is missing. Set it in .env or environment variables for Gemini Vision analysis.")
    if not q_key:
        errors.append("GROQ_API_KEY is missing. Set it in .env or environment variables for Groq Security Analyst reasoning.")
    try:
        gb = float(get_env("MAX_UPLOAD_SIZE_GB", str(DEFAULT_MAX_UPLOAD_SIZE_GB)))
        if gb <= 0:
            errors.append("MAX_UPLOAD_SIZE_GB must be greater than 0.")
    except ValueError:
        errors.append("MAX_UPLOAD_SIZE_GB must be numeric.")

    return {
        "gemini_configured": bool(g_key),
        "gemini_model": g_model,
        "groq_configured": bool(q_key),
        "groq_model": q_model,
        "embedding_model": e_model,
        "max_upload_size_gb": get_max_upload_gb(),
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0,
    }


@dataclass
class Config:
    zones: list[str] = field(default_factory=lambda: [
        "entrance", "main_gate", "parking", "garage", "warehouse", "restricted_yard", "perimeter"
    ])
    restricted_zones: list[str] = field(default_factory=lambda: ["restricted_yard"])
    sensitive_zones: list[str] = field(default_factory=lambda: [
        "entrance", "main_gate", "warehouse", "restricted_yard"
    ])
    loiter_zones: list[str] = field(default_factory=lambda: [
        "entrance", "main_gate", "warehouse", "restricted_yard"
    ])
    after_hours_start: str = "22:00"
    after_hours_end: str = "06:00"
    loiter_seconds: int = 120
    unattended_seconds: int = 60
    max_gap_seconds: int = 90        # longer silence than this ends an event
    visit_gap_seconds: int = 900     # longer absence than this starts a new vehicle visit
    min_confidence: float = 0.5
    default_sampling_interval_s: float = 5.0
    batch_size: int = 5
    enabled_rules: list[str] = field(default_factory=lambda: list(RULE_NAMES))

    def validate(self) -> list[str]:
        """Human-readable problems; empty list means the config is usable."""
        problems = []
        if not self.zones:
            problems.append("Add at least one zone.")
        for label, value in (("start", self.after_hours_start), ("end", self.after_hours_end)):
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value):
                problems.append(f"After-hours {label} must be HH:MM, got '{value}'.")
        if self.loiter_seconds <= 0 or self.max_gap_seconds <= 0 or self.unattended_seconds <= 0:
            problems.append("Loiter, unattended, and event gap thresholds must be positive.")
        if not 0 <= self.min_confidence <= 1:
            problems.append("Minimum confidence must be between 0 and 1.")
        if self.default_sampling_interval_s <= 0:
            problems.append("Sampling interval must be positive.")
        if self.batch_size <= 0:
            problems.append("Batch size must be positive.")
        return problems

    def is_after_hours(self, hhmm: str) -> bool:
        start, end = self.after_hours_start, self.after_hours_end
        if start <= end:
            return start <= hhmm < end
        return hhmm >= start or hhmm < end  # window wraps past midnight
