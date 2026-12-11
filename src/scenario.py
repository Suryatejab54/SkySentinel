"""Deterministic, SYNTHETIC one-day patrol of an imaginary property.

Nothing here was captured by a drone. Descriptions stand in for video frames and
telemetry is invented. GPS values are the drone's (synthetic) position, never the
ground position of a detected object: that would need camera calibration.
"""
from __future__ import annotations

from .config import Config
from .detection import parse_description
from .pipeline import ingest

DEMO_ID = "demo"
DEMO_LABEL = "Demo scenario: synthetic one-day patrol"
DAY = "2026-01-15"

# (time, zone, description, simulated tracker ID, battery %, altitude m, speed m/s,
#  heading deg, flight state)
ROWS = [
    ("00:00:00", "main_gate", "Main gate is closed. No people or vehicles visible.",
     None, 98, 30, 4.0, 10, "patrol"),
    ("00:01:00", "main_gate", "Person standing near the main gate.",
     "P-01", 97, 25, 0.0, 15, "hover"),
    ("00:01:45", "main_gate", "Same person still near the main gate, facing the barrier.",
     "P-01", 96, 25, 0.0, 15, "hover"),
    ("00:02:30", "main_gate", "Person lingering beside the gate post.",
     "P-01", 95, 25, 0.0, 15, "hover"),
    ("00:03:15", "main_gate", "Person still waiting at the main gate.",
     "P-01", 94, 25, 0.0, 15, "hover"),
    ("00:06:00", "warehouse", "Warehouse doors closed, area clear.",
     None, 91, 30, 4.5, 90, "patrol"),
    ("08:00:00", "main_gate", "Blue Ford F150 pickup truck arrives at the main gate.",
     "T-01", 96, 30, 1.0, 180, "hover"),
    ("08:00:20", "main_gate", "Blue Ford F150 truck stopped at the gate barrier.",
     "T-01", 95, 30, 0.0, 180, "hover"),
    ("08:00:40", "main_gate", "Blue Ford F150 truck waiting while the barrier lifts.",
     "T-01", 95, 30, 0.0, 180, "hover"),
    ("08:01:00", "main_gate", "Blue Ford F150 truck drives away and leaves through the main gate.",
     "T-01", 94, 30, 0.0, 180, "hover"),
    ("08:01:30", "main_gate", "Gate area empty after the departure.",
     None, 93, 30, 3.0, 200, "patrol"),
    ("09:15:00", "main_gate", "Person walking past the main gate on the footpath.",
     None, 88, 30, 3.5, 200, "patrol"),
    ("09:15:15", "main_gate", "Person walking past, already well along the footpath.",
     None, 87, 30, 3.5, 200, "patrol"),
    ("12:00:00", "garage", "Blue Ford F150 truck returns and parks at the garage.",
     "T-02", 92, 28, 0.5, 270, "hover"),
    ("12:00:30", "garage", "Blue Ford F150 truck parked at the garage, engine off.",
     "T-02", 91, 28, 0.0, 270, "hover"),
    ("12:05:00", "parking", "White car and a red van parked in the parking area.",
     None, 86, 35, 5.0, 300, "patrol"),
    ("14:30:00", "restricted_yard", "Person walking inside the restricted yard near stored equipment.",
     "P-04", 82, 25, 1.0, 45, "hover"),
    ("14:30:30", "restricted_yard", "Person still inside the restricted yard.",
     "P-04", 81, 25, 0.0, 45, "hover"),
    ("17:45:00", "restricted_yard", "Possible person near the fence, heavy shadow, unclear.",
     None, 64, 35, 4.0, 60, "patrol"),
    ("17:50:00", "parking", "Dog crossing the parking area.",
     None, 60, 35, 4.0, 300, "patrol"),
    ("23:10:00", "parking", "Person walking to a silver car in the parking lot.",
     None, 34, 30, 2.0, 300, "patrol"),
    ("23:10:25", "parking", "Silver car leaving the parking lot.",
     None, 33, 30, 2.0, 300, "patrol"),
    ("23:30:00", "warehouse", "Warehouse perimeter clear. No activity.",
     None, 27, 30, 4.5, 90, "patrol"),
    ("23:40:00", "restricted_yard", "Restricted yard empty, fence intact.",
     None, 22, 30, 4.5, 45, "patrol"),
    ("23:45:00", "main_gate", "Main gate closed, nobody in view.",
     None, 18, 30, 5.0, 10, "patrol"),
    ("23:48:00", "garage", "Passing over the garage on the way to the dock, nothing detected.",
     None, 15, 20, 5.0, 270, "returning"),
]

ZONE_GPS = {  # synthetic drone positions, one per zone
    "main_gate": (12.90010, 77.60010),
    "parking": (12.90055, 77.60040),
    "garage": (12.90070, 77.60095),
    "warehouse": (12.90120, 77.60080),
    "restricted_yard": (12.90140, 77.60020),
}


def demo_frames() -> list[dict]:
    frames = []
    for time, zone, description, track_id, *_ in ROWS:
        detections = parse_description(description)
        for det in detections:
            det["track_id"] = track_id
        frames.append({"ts": f"{DAY}T{time}", "zone": zone, "description": description,
                       "source": "simulated", "detections": detections})
    return frames


def demo_telemetry() -> list[dict]:
    return [
        {"ts": f"{DAY}T{time}", "latitude": ZONE_GPS[zone][0], "longitude": ZONE_GPS[zone][1],
         "battery_pct": battery, "altitude_m": altitude, "speed_mps": speed,
         "heading_deg": heading, "flight_state": state}
        for time, zone, _, _, battery, altitude, speed, heading, state in ROWS
    ]


def load_demo(conn, cfg: Config) -> None:
    ingest(conn, DEMO_ID, DEMO_LABEL, demo_frames(), demo_telemetry(), cfg)
