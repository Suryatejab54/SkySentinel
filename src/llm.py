"""Gemini Vision (google-genai) and Groq API wrappers with retry, caching, and usage tracking."""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GROQ_MODEL, OBJECT_TYPES, get_env

log = logging.getLogger("skysentinel.llm")

VISION_PROMPT_TEMPLATE = """You are an objective security video frame analyst.
Examine the provided video frame image carefully and report ONLY what is directly visible.

Context:
- frame_id: {frame_id}
- timestamp: {timestamp}
- zone: {zone}

STRICT RULES:
1. Never invent vehicle makes, models, license plates, or personal identities.
2. Never claim a person or vehicle is the same one from earlier frames based only on colour or type.
3. Distinguish factual visual observations from potential safety risks or uncertainties.
4. Do not infer criminal intent from clothing, appearance, or ethnicity.
5. If visibility is poor (dark, blurry, occluded, shadow), record that explicitly in uncertainties.

Return ONLY valid JSON matching this schema:
{{
  "frame_id": "{frame_id}",
  "timestamp": "{timestamp}",
  "description": "<clear, factual 1-2 sentence description of the visible scene>",
  "objects": [
    {{
      "type": "<one of: person, vehicle, truck, car, van, bus, motorcycle, bicycle, animal, bag, backpack, package, box, suitcase, object>",
      "attributes": {{
        "color": "<visible color or null>",
        "visible_type": "<e.g. car, pickup, sedan, pedestrian, backpack, or null>",
        "position": "<where in the frame, e.g. near entrance, center, left>",
        "state": "<e.g. stationary, walking, driving, unattended, parked>"
      }},
      "confidence": 0.90
    }}
  ],
  "activities": ["<short factual activity strings, e.g. person walking near entrance>"],
  "zone": "{zone}",
  "spatial_relationships": ["<e.g. white car parked beside warehouse door>"],
  "environmental_conditions": "<lighting, weather, shadows, visibility>",
  "potential_risks": ["<factual potential safety concerns if any, else empty list>"],
  "uncertainties": ["<any ambiguities, occlusions, or low-light limitations, else empty list>"]
}}"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record_usage(
    conn: sqlite3.Connection | None,
    provider: str,
    operation: str,
    model_name: str,
    status: str,
    latency_ms: float = 0.0,
    tokens: int = 0,
    detail: str = "",
) -> None:
    if conn is None:
        return
    try:
        with conn:
            conn.execute(
                """INSERT INTO usage_stats
                   (provider, operation, model_name, status, latency_ms, tokens, detail, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (provider, operation, model_name, status, round(latency_ms, 2), int(tokens),
                 detail[:300], _utc_now()),
            )
    except Exception:
        pass


def _is_retryable(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(tok in msg for tok in (
        "429", "rate", "quota", "resource_exhausted", "503", "502", "500",
        "timeout", "timed out", "temporarily", "connection", "unavailable", "overloaded",
    ))


def _with_retry(
    fn,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
):
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn(), attempt
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable(exc):
                raise
            sleep_s = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.5)
            log.warning("Transient API error (%s), retrying in %.2fs (attempt %d/%d)",
                        type(exc).__name__, sleep_s, attempt + 1, max_retries)
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output, tolerating fences or preamble."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
        # Fix common trailing-comma issues cleanly
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model output did not contain a valid JSON object.")


def parse_vision_payload(
    raw_text: str,
    *,
    frame_id: str = "frame_001",
    timestamp: str = "00:00:00",
    zone: str = "entrance",
) -> dict[str, Any]:
    """Validate and normalize a Gemini Vision JSON response into canonical structure."""
    data = extract_json_object(raw_text)
    normalized_objects: list[dict[str, Any]] = []
    for item in data.get("objects") or []:
        if not isinstance(item, dict):
            continue
        raw_type = str(item.get("type", "")).strip().lower()
        attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else {}
        visible_type = str(attrs.get("visible_type") or "").strip().lower() or None

        # Map generic "vehicle" to specific visible_type if it is a known vehicle category
        if raw_type == "vehicle" and visible_type in (
            "car", "truck", "van", "bus", "motorcycle", "bicycle", "suv", "pickup"
        ):
            obj_type = "car" if visible_type == "suv" else ("truck" if visible_type == "pickup" else visible_type)
        elif raw_type in OBJECT_TYPES:
            obj_type = raw_type
        elif visible_type in OBJECT_TYPES:
            obj_type = visible_type
        else:
            obj_type = "object" if raw_type else ""

        if not obj_type:
            continue

        raw_conf = item.get("confidence", 0.5)
        try:
            conf = min(max(float(raw_conf), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.5

        color = attrs.get("color") or item.get("color")
        color_str = str(color).strip().lower() if color and str(color).strip().lower() not in ("null", "none", "") else None

        clean_attrs = {
            k: v for k, v in attrs.items()
            if v is not None and str(v).strip().lower() not in ("null", "none", "")
        }
        if color_str:
            clean_attrs["color"] = color_str
        if visible_type:
            clean_attrs["visible_type"] = visible_type

        state = str(clean_attrs.get("state") or "").lower()
        action = None
        if any(w in state for w in ("enter", "arriv", "approach")):
            action = "enter"
        elif any(w in state for w in ("exit", "leav", "depart")):
            action = "exit"

        normalized_objects.append({
            "type": raw_type or obj_type,
            "object_type": obj_type,
            "color": color_str,
            "confidence": round(conf, 3),
            "action": action,
            "attributes": clean_attrs,
        })

    def _str_list(key: str) -> list[str]:
        val = data.get(key) or []
        if isinstance(val, str):
            return [val.strip()] if val.strip() else []
        if isinstance(val, list):
            return [str(x).strip() for x in val if x is not None and str(x).strip()]
        return []

    description = str(data.get("description") or "").strip()[:1000]
    if not description:
        description = "No description returned by vision model."

    return {
        "frame_id": str(data.get("frame_id") or frame_id),
        "timestamp": str(data.get("timestamp") or timestamp),
        "description": description,
        "objects": normalized_objects,
        "activities": _str_list("activities"),
        "zone": str(data.get("zone") or zone),
        "spatial_relationships": _str_list("spatial_relationships"),
        "environmental_conditions": str(data.get("environmental_conditions") or "").strip()[:300],
        "potential_risks": _str_list("potential_risks"),
        "uncertainties": _str_list("uncertainties"),
    }


class GeminiVisionClient:
    """Google GenAI SDK wrapper for frame-level image understanding with caching and retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 45.0,
        min_request_interval_s: float = 0.25,
        conn: sqlite3.Connection | None = None,
    ):
        self.api_key = (api_key if api_key is not None else get_env("GEMINI_API_KEY")) or ""
        self.model = model or get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
        self.timeout_s = timeout_s
        self.min_request_interval_s = min_request_interval_s
        self.conn = conn
        self._last_call_ts = 0.0
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        if self._client is None:
            from google import genai
            from google.genai import types
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
        return self._client

    def _throttle(self) -> None:
        if self.min_request_interval_s > 0:
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.min_request_interval_s:
                time.sleep(self.min_request_interval_s - elapsed)
        self._last_call_ts = time.monotonic()

    def analyze_frame(
        self,
        image_path: str | Path,
        *,
        frame_id: str = "frame_001",
        timestamp: str = "00:00:00",
        zone: str = "entrance",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Analyze one extracted JPEG/PNG frame and return validated structured data + raw response."""
        path = Path(image_path)
        image_bytes = path.read_bytes()
        frame_hash = hashlib.sha256(image_bytes).hexdigest()

        if use_cache and self.conn is not None:
            row = self.conn.execute(
                "SELECT response_json FROM vision_cache WHERE frame_hash = ? AND model_name = ?",
                (frame_hash, self.model),
            ).fetchone()
            if row:
                raw_cached = row["response_json"]
                parsed = parse_vision_payload(raw_cached, frame_id=frame_id, timestamp=timestamp, zone=zone)
                parsed["raw_model_response"] = raw_cached
                parsed["cache_hit"] = True
                _record_usage(self.conn, "gemini", "vision_frame", self.model, "cache_hit")
                return parsed

        prompt = VISION_PROMPT_TEMPLATE.format(frame_id=frame_id, timestamp=timestamp, zone=zone)
        mime_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        t0 = time.monotonic()

        def _invoke() -> tuple[str, int]:
            from google.genai import types
            self._throttle()
            client = self._get_client()
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            text = (response.text or "").strip()
            tokens = 0
            if getattr(response, "usage_metadata", None):
                tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)
            return text, tokens

        try:
            (raw_text, tokens), retries = _with_retry(_invoke)
            latency_ms = (time.monotonic() - t0) * 1000
            parsed = parse_vision_payload(raw_text, frame_id=frame_id, timestamp=timestamp, zone=zone)
            parsed["raw_model_response"] = raw_text
            parsed["cache_hit"] = False
            if self.conn is not None:
                with self.conn:
                    self.conn.execute(
                        """INSERT OR REPLACE INTO vision_cache (frame_hash, model_name, response_json, created_at)
                           VALUES (?, ?, ?, ?)""",
                        (frame_hash, self.model, raw_text, _utc_now()),
                    )
                _record_usage(self.conn, "gemini", "vision_frame", self.model, "ok",
                              latency_ms=latency_ms, tokens=tokens,
                              detail=f"retries={retries}")
            return parsed
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            _record_usage(self.conn, "gemini", "vision_frame", self.model, "error",
                          latency_ms=latency_ms, detail=type(exc).__name__)
            raise


class GroqAgentClient:
    """Groq API wrapper supporting standard chat completions and multi-turn tool calling."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 45.0,
        conn: sqlite3.Connection | None = None,
    ):
        self.api_key = (api_key if api_key is not None else get_env("GROQ_API_KEY")) or ""
        self.model = model or get_env("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL
        self.timeout_s = timeout_s
        self.conn = conn
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not configured.")
        if self._client is None:
            from groq import Groq
            self._client = Groq(api_key=self.api_key, timeout=self.timeout_s)
        return self._client

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call Groq Chat Completions with retry and usage tracking."""
        t0 = time.monotonic()

        def _invoke():
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if response_format:
                kwargs["response_format"] = response_format
            return client.chat.completions.create(**kwargs)

        try:
            resp, retries = _with_retry(_invoke)
            latency_ms = (time.monotonic() - t0) * 1000
            msg = resp.choices[0].message
            tokens = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 0)
            _record_usage(self.conn, "groq", "chat_completion", self.model, "ok",
                          latency_ms=latency_ms, tokens=tokens, detail=f"retries={retries}")
            tool_calls = []
            for tc in getattr(msg, "tool_calls", None) or []:
                tool_calls.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })
            return {
                "content": (msg.content or "").strip(),
                "tool_calls": tool_calls,
                "tokens": tokens,
            }
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            _record_usage(self.conn, "groq", "chat_completion", self.model, "error",
                          latency_ms=latency_ms, detail=type(exc).__name__)
            raise


def verify_gemini_connection(api_key: str | None = None, model: str | None = None) -> tuple[bool, str]:
    """Perform a live minimal request to verify Gemini API connectivity."""
    key = api_key if api_key is not None else get_env("GEMINI_API_KEY")
    mdl = model or get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if not key:
        return False, "GEMINI_API_KEY is not set."
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000))
        resp = client.models.generate_content(
            model=mdl,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(max_output_tokens=10, temperature=0.0),
        )
        text = (resp.text or "").strip()
        return True, f"Verified live connection to Gemini ({mdl}): '{text[:30]}'"
    except Exception as exc:
        return False, f"Gemini verification failed ({type(exc).__name__}): {str(exc)[:180]}"


def verify_groq_connection(api_key: str | None = None, model: str | None = None) -> tuple[bool, str]:
    """Perform a live minimal request to verify Groq API connectivity."""
    key = api_key if api_key is not None else get_env("GROQ_API_KEY")
    mdl = model or get_env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if not key:
        return False, "GROQ_API_KEY is not set."
    try:
        client = GroqAgentClient(api_key=key, model=mdl, timeout_s=15.0)
        res = client.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=10, temperature=0.0)
        return True, f"Verified live connection to Groq ({mdl}): '{res['content'][:30]}'"
    except Exception as exc:
        return False, f"Groq verification failed ({type(exc).__name__}): {str(exc)[:180]}"
