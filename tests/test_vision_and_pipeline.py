"""Tests for Gemini Vision response parsing, caching, failure recovery, checkpoints, correlation, and hybrid alerts."""
import io
import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from src import tools
from src.config import Config
from src.correlation import correlate
from src.llm import GeminiVisionClient, GroqAgentClient, parse_vision_payload
from src.pipeline import acknowledge, evaluate_events_with_groq, ingest, rebuild, resolve_alert
from src.rules import evaluate
from src.uploads import ingest_stream_via_chunks
from src.video import process_video_session


def test_gemini_vision_payload_parsing_and_malformed_json():
    raw = """Here is the output:
    ```json
    {
      "frame_id": "frame_001",
      "timestamp": "00:00:05",
      "description": "A white car is visible near the entrance.",
      "objects": [
        {"type": "vehicle", "attributes": {"color": "White", "visible_type": "car"}, "confidence": 1.4},
        {"type": "alien_spaceship", "attributes": {}, "confidence": 0.9}
      ],
      "activities": ["vehicle stopped near entrance"],
      "zone": "entrance",
      "potential_risks": [],
      "uncertainties": ["license plate not legible"],
    }
    ```"""
    parsed = parse_vision_payload(raw, frame_id="frame_001", timestamp="00:00:05", zone="entrance")
    assert parsed["description"] == "A white car is visible near the entrance."
    assert parsed["objects"][0]["object_type"] == "car"
    assert parsed["objects"][0]["color"] == "white"
    assert parsed["objects"][0]["confidence"] == 1.0
    assert parsed["objects"][1]["object_type"] == "object"
    assert parsed["uncertainties"] == ["license plate not legible"]


def test_gemini_vision_caching_avoids_duplicate_api_calls(conn, data_dir, video_clip, cfg):
    raw = video_clip.read_bytes()
    up = ingest_stream_via_chunks(
        conn, data_dir, filename="cache_test.avi", file_size_bytes=len(raw),
        stream=io.BytesIO(raw), mime_type="video/x-msvideo",
    )
    vid = up["video"]["video_id"]
    sid = up["session_id"]

    # Extract 2 frames manually? No, let process_video_session run with mocked Gemini API
    mock_client = GeminiVisionClient(api_key="test-key", model="gemini-2.5-flash", min_request_interval_s=0.0, conn=conn)
    calls = {"n": 0}

    def fake_generate(**kwargs):
        calls["n"] += 1
        resp = MagicMock()
        resp.text = json.dumps({
            "frame_id": f"frame_{calls['n']:04d}",
            "timestamp": "00:00:00",
            "description": "Person standing near entrance.",
            "objects": [{"type": "person", "attributes": {"state": "standing"}, "confidence": 0.9}],
            "activities": ["person standing"],
            "zone": "entrance",
            "potential_risks": [],
            "uncertainties": [],
        })
        resp.usage_metadata = MagicMock(total_token_count=120)
        return resp

    fake_genai = MagicMock()
    fake_genai.models.generate_content.side_effect = fake_generate
    mock_client._client = fake_genai

    res1 = process_video_session(
        conn, video_id=vid, session_id=sid, video_path=up["video"]["storage_path"],
        frames_dir=data_dir / "frames" / vid, zone="entrance",
        recording_start=datetime(2026, 6, 1, 23, 0, 0), interval_s=5.0, cfg=cfg,
        gemini_client=mock_client, batch_size=2,
    )
    assert res1["processed_frames"] == 2
    assert res1["api_calls"] == 2
    assert res1["cache_hits"] == 0

    # Re-running does not re-analyse already completed frames
    res2 = process_video_session(
        conn, video_id=vid, session_id=sid, video_path=up["video"]["storage_path"],
        frames_dir=data_dir / "frames" / vid, zone="entrance",
        recording_start=datetime(2026, 6, 1, 23, 0, 0), interval_s=5.0, cfg=cfg,
        gemini_client=mock_client, batch_size=2,
    )
    assert calls["n"] == 2
    assert res2["api_calls"] == 0


def test_gemini_api_failure_saves_checkpoint_and_allows_resume(conn, data_dir, video_clip, cfg):
    raw = video_clip.read_bytes()
    up = ingest_stream_via_chunks(
        conn, data_dir, filename="resume_test.avi", file_size_bytes=len(raw),
        stream=io.BytesIO(raw), mime_type="video/x-msvideo",
    )
    vid = up["video"]["video_id"]
    sid = up["session_id"]

    # 10s clip at 2s interval -> 5 frames. Fail on frame 3, then resume.
    mock_client = GeminiVisionClient(api_key="test-key", model="gemini-2.5-flash", min_request_interval_s=0.0, conn=conn)
    attempt = {"n": 0}

    def flaky_generate(**kwargs):
        attempt["n"] += 1
        if attempt["n"] == 3:
            raise RuntimeError("400 bad request non-retryable")
        resp = MagicMock()
        resp.text = json.dumps({
            "frame_id": f"frame_{attempt['n']:04d}",
            "timestamp": "00:00:00",
            "description": "Empty entrance area.",
            "objects": [],
            "activities": [],
            "zone": "entrance",
            "potential_risks": [],
            "uncertainties": [],
        })
        resp.usage_metadata = None
        return resp

    fake_genai = MagicMock()
    fake_genai.models.generate_content.side_effect = flaky_generate
    mock_client._client = fake_genai

    res_partial = process_video_session(
        conn, video_id=vid, session_id=sid, video_path=up["video"]["storage_path"],
        frames_dir=data_dir / "frames" / vid, zone="entrance",
        recording_start=datetime(2026, 6, 1, 10, 0, 0), interval_s=2.0, cfg=cfg,
        gemini_client=mock_client, batch_size=2,
    )
    assert res_partial["status"] == "completed_with_warnings"
    assert res_partial["processed_frames"] == 4
    assert res_partial["failed_frames"] == 1

    # Resume fills only the missing 1 frame without repeating the 4 completed frames
    prev_calls = attempt["n"]
    res_resumed = process_video_session(
        conn, video_id=vid, session_id=sid, video_path=up["video"]["storage_path"],
        frames_dir=data_dir / "frames" / vid, zone="entrance",
        recording_start=datetime(2026, 6, 1, 10, 0, 0), interval_s=2.0, cfg=cfg,
        gemini_client=mock_client, batch_size=2, resume_job_id=res_partial["job_id"],
    )
    assert res_resumed["processed_frames"] == 5
    assert attempt["n"] == prev_calls + 1


def test_correlation_unattended_object_and_rules(conn, cfg):
    frames = [
        {
            "frame_id": "frame_0001", "ts": "2026-06-01T12:00:00", "zone": "warehouse",
            "description": "Black backpack left on floor.", "source": "model:gemini-2.5-flash",
            "detections": [{"object_type": "backpack", "confidence": 0.9, "color": "black"}],
        },
        {
            "frame_id": "frame_0002", "ts": "2026-06-01T12:01:30", "zone": "warehouse",
            "description": "Black backpack still sitting unattended.", "source": "model:gemini-2.5-flash",
            "detections": [{"object_type": "backpack", "confidence": 0.92, "color": "black"}],
        },
    ]
    ingest(conn, "ses-unatt", "unatt.mp4", frames, cfg)
    alerts = tools.get_alerts(conn, "ses-unatt")
    assert [a["rule"] for a in alerts] == ["unattended_object"]
    assert alerts[0]["frame_ids"] == ["frame_0001", "frame_0002"]


def test_vehicle_correlation_never_claims_identity_across_visits(cfg):
    obs = [
        {"frame_id": "frame_0001", "ts": "2026-06-01T08:00:00", "zone": "entrance",
         "object_type": "car", "confidence": 0.9, "color": "white", "action": "exit", "track_id": None, "attributes": {}},
        {"frame_id": "frame_0002", "ts": "2026-06-01T10:00:00", "zone": "entrance",
         "object_type": "car", "confidence": 0.9, "color": "white", "action": None, "track_id": None, "attributes": {}},
    ]
    events = correlate(obs, cfg)
    assert [e["visit_no"] for e in events] == [1, 2]
    findings = evaluate(events, [{"frame_id": "frame_0001"}, {"frame_id": "frame_0002"}], cfg)
    insight = next(f for f in findings if f["rule"] == "repeat_vehicle")
    assert "not verified" in insight["rationale"].lower()


def test_groq_layer2_alert_engine_validates_evidence_and_prevents_duplicates(conn, cfg):
    frames = [
        {
            "frame_id": "frame_0001", "ts": "2026-06-01T14:00:00", "zone": "entrance",
            "description": "Person inspecting lock.", "source": "model:gemini-2.5-flash",
            "detections": [{"object_type": "person", "confidence": 0.9}],
        }
    ]
    ingest(conn, "ses-g2", "g2.mp4", frames, cfg)

    mock_groq = MagicMock(spec=GroqAgentClient)
    mock_groq.api_key = "test-groq"
    mock_groq.chat.return_value = {
        "content": json.dumps({
            "alerts": [
                {
                    "alert_title": "Suspicious lock inspection",
                    "severity": "medium",
                    "event_id": "E-001",
                    "reason": "Person appears to examine entrance lock.",
                    "evidence_frames": ["frame_0001"],
                    "confidence": 0.84,
                    "recommendation": "Review entrance clip.",
                },
                {
                    "alert_title": "Hallucinated alert",
                    "severity": "high",
                    "event_id": None,
                    "reason": "Fabricated frame",
                    "evidence_frames": ["frame_9999"],
                    "confidence": 0.99,
                    "recommendation": "Ignore.",
                },
            ]
        })
    }
    created = evaluate_events_with_groq(conn, "ses-g2", mock_groq)
    assert len(created) == 1
    assert created[0]["headline"] == "Suspicious lock inspection"
    assert created[0]["frame_ids"] == ["frame_0001"]

    # Running again prevents duplicate alert
    created_again = evaluate_events_with_groq(conn, "ses-g2", mock_groq)
    assert created_again == []


def test_alert_acknowledgement_and_resolution(conn, cfg):
    frames = [
        {
            "frame_id": "frame_0001", "ts": "2026-06-01T14:00:00", "zone": "restricted_yard",
            "description": "Person inside restricted yard.", "source": "model:gemini-2.5-flash",
            "detections": [{"object_type": "person", "confidence": 0.92}],
        }
    ]
    ingest(conn, "ses-ack", "ack.mp4", frames, cfg)
    acknowledge(conn, "ses-ack", "A-001")
    assert tools.get_alerts(conn, "ses-ack")[0]["status"] == "acknowledged"
    resolve_alert(conn, "ses-ack", "A-001", "Verified maintenance technician")
    alert = tools.get_alerts(conn, "ses-ack")[0]
    assert alert["status"] == "resolved"
    assert "maintenance" in alert["resolution_notes"]
