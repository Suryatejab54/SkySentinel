"""Automated test fixtures ONLY.

These synthetic observations and labelled semantic search queries are strictly for
automated unit/integration tests and retrieval evaluation. They are never loaded
by the SkySentinel user-facing application.
"""
from __future__ import annotations

from src.config import Config
from src.pipeline import ingest


TEST_FRAMES = [
    {
        "frame_id": "frame_0001",
        "frame_index": 0,
        "offset_s": 0.0,
        "ts": "2026-06-01T00:01:00",
        "zone": "entrance",
        "description": "A person is standing near the main entrance barrier in dim lighting.",
        "activities": ["person standing near entrance"],
        "environmental_conditions": "night, artificial streetlight, low light",
        "potential_risks": ["person present near entrance after dark"],
        "uncertainties": ["facial features not visible due to distance"],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "person", "confidence": 0.91, "color": None, "action": None,
             "attributes": {"position": "near entrance", "state": "standing"}},
        ],
    },
    {
        "frame_id": "frame_0002",
        "frame_index": 150,
        "offset_s": 150.0,
        "ts": "2026-06-01T00:03:30",
        "zone": "entrance",
        "description": "A person remains lingering beside the entrance gate.",
        "activities": ["person lingering near entrance"],
        "environmental_conditions": "night, low light",
        "potential_risks": ["prolonged presence at entrance"],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "person", "confidence": 0.89, "color": None, "action": None,
             "attributes": {"position": "entrance gate", "state": "lingering"}},
        ],
    },
    {
        "frame_id": "frame_0003",
        "frame_index": 300,
        "offset_s": 300.0,
        "ts": "2026-06-01T08:15:00",
        "zone": "entrance",
        "description": "A white sedan automobile pulls up near the property entrance.",
        "activities": ["white car arriving at entrance"],
        "environmental_conditions": "daylight, clear",
        "potential_risks": [],
        "uncertainties": ["license plate unreadable"],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "car", "confidence": 0.94, "color": "white", "action": "enter",
             "attributes": {"visible_type": "sedan", "color": "white", "state": "entering"}},
        ],
    },
    {
        "frame_id": "frame_0004",
        "frame_index": 400,
        "offset_s": 400.0,
        "ts": "2026-06-01T08:16:00",
        "zone": "garage",
        "description": "A white car exits the garage driveway toward the road.",
        "activities": ["white car driving away"],
        "environmental_conditions": "daylight, clear",
        "potential_risks": [],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "car", "confidence": 0.92, "color": "white", "action": "exit",
             "attributes": {"visible_type": "car", "color": "white", "state": "exiting"}},
        ],
    },
    {
        "frame_id": "frame_0005",
        "frame_index": 500,
        "offset_s": 500.0,
        "ts": "2026-06-01T12:10:00",
        "zone": "warehouse",
        "description": "A black backpack is left unattended on the concrete floor outside the warehouse door.",
        "activities": ["unattended bag sitting near warehouse"],
        "environmental_conditions": "daylight",
        "potential_risks": ["unattended backpack near warehouse entrance"],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "backpack", "confidence": 0.88, "color": "black", "action": None,
             "attributes": {"color": "black", "state": "unattended"}},
        ],
    },
    {
        "frame_id": "frame_0006",
        "frame_index": 600,
        "offset_s": 600.0,
        "ts": "2026-06-01T12:12:00",
        "zone": "warehouse",
        "description": "The same black backpack remains unattended outside the warehouse door with nobody around.",
        "activities": ["unattended bag still present"],
        "environmental_conditions": "daylight",
        "potential_risks": ["object unattended for two minutes"],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "backpack", "confidence": 0.90, "color": "black", "action": None,
             "attributes": {"color": "black", "state": "unattended"}},
        ],
    },
    {
        "frame_id": "frame_0007",
        "frame_index": 700,
        "offset_s": 700.0,
        "ts": "2026-06-01T14:30:00",
        "zone": "restricted_yard",
        "description": "An individual is walking inside the fenced restricted storage yard.",
        "activities": ["person walking in restricted yard"],
        "environmental_conditions": "daylight",
        "potential_risks": ["unauthorized entry into restricted zone"],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "person", "confidence": 0.93, "color": None, "action": None,
             "attributes": {"state": "walking"}},
        ],
    },
    {
        "frame_id": "frame_0008",
        "frame_index": 800,
        "offset_s": 800.0,
        "ts": "2026-06-01T15:00:00",
        "zone": "parking",
        "description": "A red delivery van is parked cleanly in the parking lot.",
        "activities": ["delivery van parked"],
        "environmental_conditions": "daylight",
        "potential_risks": [],
        "uncertainties": [],
        "source": "model:gemini-2.5-flash",
        "detections": [
            {"object_type": "van", "confidence": 0.91, "color": "red", "action": None,
             "attributes": {"color": "red", "state": "parked"}},
        ],
    },
]

# Labelled evaluation benchmark for measuring Precision@K and Recall@K of semantic search
SEMANTIC_EVAL_DATASET = [
    {
        "query": "Did any automobile enter the property?",
        "relevant_frames": {"frame_0003", "frame_0004"},
    },
    {
        "query": "Show observations involving people after dark",
        "relevant_frames": {"frame_0001", "frame_0002"},
    },
    {
        "query": "Find frames showing unattended bags or luggage",
        "relevant_frames": {"frame_0005", "frame_0006"},
    },
    {
        "query": "What happened inside the fenced restricted area?",
        "relevant_frames": {"frame_0007"},
    },
    {
        "query": "Were any delivery vehicles parked on site?",
        "relevant_frames": {"frame_0008"},
    },
]


def seed_test_session(conn, session_id: str = "ses-test01", cfg: Config | None = None, vector_store=None) -> str:
    """Populate an in-memory or temporary test DB session strictly for automated tests."""
    config = cfg or Config()
    with conn:
        conn.execute(
            """INSERT OR IGNORE INTO videos (
                   video_id, filename, file_size_bytes, mime_type, sha256,
                   duration_s, width, height, fps, total_frames, storage_path, upload_status, created_at
               ) VALUES ('vid-test01', 'test_cam.mp4', 1024000, 'video/mp4', 'deadbeef',
                         900.0, 1280, 720, 10.0, 9000, '/tmp/test_cam.mp4', 'completed', '2026-06-01T00:00:00')"""
        )
    ingest(
        conn,
        session_id,
        "test_cam.mp4",
        TEST_FRAMES,
        config,
        video_id="vid-test01",
        zone="entrance",
        vector_store=vector_store,
    )
    return session_id
