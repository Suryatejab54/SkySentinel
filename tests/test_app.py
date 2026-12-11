"""Headless Streamlit AppTest verifying empty state, all 8 redesigned pages, and real video flow."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from src.llm import GeminiVisionClient
from src.views import EMPTY_VIDEO_MESSAGE, PAGES

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def empty_app(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSENTINEL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SKYSENTINEL_EMBEDDED_BACKEND", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def open_page(at, name: str):
    at.sidebar.radio[0].set_value(name).run()
    assert not at.exception, at.exception
    return at


def test_initial_empty_state_shows_no_simulated_data(empty_app):
    # Dashboard opens in empty state with required message
    markdown_text = "\n".join(m.value for m in empty_app.markdown)
    assert EMPTY_VIDEO_MESSAGE in markdown_text
    assert empty_app.session_state.session_id is None


@pytest.mark.parametrize("page", list(PAGES))
def test_every_page_renders_cleanly_in_empty_state(empty_app, page):
    open_page(empty_app, page)


def test_settings_never_claims_connected_without_keys(empty_app):
    open_page(empty_app, "Settings")
    errors = "\n".join(e.value for e in empty_app.error)
    assert "GEMINI_API_KEY missing" in errors
    assert "GROQ_API_KEY missing" in errors


def test_upload_and_analyse_video_end_to_end_in_ui(tmp_path, video_clip, monkeypatch):
    monkeypatch.setenv("SKYSENTINEL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SKYSENTINEL_EMBEDDED_BACKEND", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    raw = video_clip.read_bytes()
    monkeypatch.setattr(
        streamlit,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(name="gate_test.avi", size=len(raw), read=io.BytesIO(raw).read, type="video/x-msvideo"),
    )

    # Patch GeminiVisionClient.analyze_frame so no real network call is made
    def fake_analyze(self, image_path, *, frame_id="frame_0001", timestamp="00:00:00", zone="entrance", use_cache=True):
        return {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "description": "A person is standing inside the restricted yard.",
            "objects": [{"type": "person", "object_type": "person", "color": None, "confidence": 0.92, "action": None, "attributes": {"state": "standing"}}],
            "activities": ["person standing in restricted yard"],
            "zone": zone,
            "spatial_relationships": [],
            "environmental_conditions": "daylight",
            "potential_risks": ["entry into restricted area"],
            "uncertainties": [],
            "raw_model_response": json.dumps({"description": "A person is standing inside the restricted yard."}),
            "cache_hit": False,
        }

    monkeypatch.setattr(GeminiVisionClient, "analyze_frame", fake_analyze)

    at = AppTest.from_file(APP, default_timeout=45).run()
    assert not at.exception

    # Upload video via fallback streaming uploader
    open_page(at, "Video Upload")
    at.selectbox[0].set_value("restricted_yard")
    next(b for b in at.button if b.label == "Upload & Verify Video").click().run()
    assert not at.exception
    assert at.session_state.session_id is not None

    # Analyse video with Gemini Vision (mocked)
    next(b for b in at.button if b.label == "Analyse Video with Gemini Vision").click().run()
    assert not at.exception

    # All 8 pages render with real analysed video data
    for page in PAGES:
        open_page(at, page)
