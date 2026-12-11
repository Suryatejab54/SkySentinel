"""Temporal correlation: raw per-frame detections -> contextual multi-frame events. Pure, no I/O."""
from __future__ import annotations

from datetime import datetime

from .config import UNATTENDED_OBJECT_TYPES, VEHICLE_TYPES, Config


def seconds_between(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def fmt_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def pretty_zone(zone: str) -> str:
    return zone.replace("_", " ")


def evidence_quality(confidence: float, frame_count: int, tracked: bool) -> str:
    """Assess evidence strength: 'strong', 'moderate', or 'weak'."""
    if confidence < 0.5:
        return "weak"
    if confidence >= 0.8 and (frame_count >= 3 or tracked):
        return "strong"
    return "moderate"


def _compatible(a, b) -> bool:
    return a is None or b is None or a == b


def _continues(group: list[dict], obs: dict, cfg: Config) -> bool:
    """Determine if a frame observation extends an existing event group."""
    last = group[-1]
    return (
        last["object_type"] == obs["object_type"]
        and last["zone"] == obs["zone"]
        and last["frame_id"] != obs["frame_id"]
        and last.get("action") != "exit"
        and seconds_between(last["ts"], obs["ts"]) <= cfg.max_gap_seconds
        and all(_compatible(o.get("track_id"), obs.get("track_id")) for o in group)
        and all(_compatible(o.get("color"), obs.get("color")) for o in group)
    )


def _event_type_for(kind: str) -> str:
    if kind in VEHICLE_TYPES:
        return "vehicle_visit"
    if kind == "person":
        return "person_presence"
    if kind in UNATTENDED_OBJECT_TYPES:
        return "unattended_object"
    if kind == "animal":
        return "animal_sighting"
    return "object_observation"


def _build_event(number: int, group: list[dict]) -> dict:
    first, last = group[0], group[-1]
    kind = first["object_type"]
    color = next((o.get("color") for o in group if o.get("color")), None)
    attrs_list = [o.get("attributes") or {} for o in group]
    make_model = next((a["make_model"] for a in attrs_list if a.get("make_model")), None)
    visible_type = next((a["visible_type"] for a in attrs_list if a.get("visible_type")), None)
    tracks = {o.get("track_id") for o in group}
    tracked = len(group) > 1 and len(tracks) == 1 and None not in tracks
    confidence = round(sum(o["confidence"] for o in group) / len(group), 2)
    duration = seconds_between(first["ts"], last["ts"])

    noun = make_model or (visible_type if kind == "vehicle" and visible_type else kind)
    label = " ".join(filter(None, [color, noun])).strip()
    label = label[0].upper() + label[1:]
    when = first["ts"][11:19] if len(first["ts"]) >= 19 else first["ts"]
    summary = f"{label} observed at {pretty_zone(first['zone'])}, {when}"
    if duration:
        summary += f" (present {fmt_duration(duration)}, {len(group)} frames)"
    elif len(group) > 1:
        summary += f" ({len(group)} frames)"

    return {
        "event_id": f"E-{number:03d}",
        "event_type": _event_type_for(kind),
        "object_type": kind,
        "label": label,
        "color": color,
        "make_model": make_model,
        "zone": first["zone"],
        "start_ts": first["ts"],
        "end_ts": last["ts"],
        "duration_s": duration,
        "confidence": confidence,
        "quality": evidence_quality(confidence, len(group), tracked),
        "association": (
            "same object track" if tracked
            else "single sighting" if len(group) == 1
            else "inferred grouping (appearance & temporal proximity)"
        ),
        "visit_no": None,
        "summary": summary,
        "status": "exit observed" if last.get("action") == "exit" else "no exit observed",
        "frame_ids": [o["frame_id"] for o in group],
        "frame_times": [o["ts"] for o in group],
    }


def _number_visits(events: list[dict], cfg: Config) -> None:
    """Assign vehicle visit numbers without claiming verified physical identity."""
    previous: dict[tuple, dict] = {}
    for event in events:
        if event["event_type"] != "vehicle_visit":
            continue
        signature = (event["object_type"], event["color"], event["make_model"])
        before = previous.get(signature)
        if before is None:
            event["visit_no"] = 1
        else:
            left = (
                before["status"] == "exit observed"
                or seconds_between(before["end_ts"], event["start_ts"]) > cfg.visit_gap_seconds
            )
            event["visit_no"] = before["visit_no"] + int(left)
        previous[signature] = event


def correlate(observations: list[dict], cfg: Config) -> list[dict]:
    """Group frame detections into ordered contextual events."""
    groups: list[list[dict]] = []
    for obs in sorted(observations, key=lambda o: (o["ts"], o["frame_id"], o["object_type"])):
        group = next((g for g in reversed(groups) if _continues(g, obs, cfg)), None)
        if group is None:
            groups.append([obs])
        else:
            group.append(obs)
    events = [_build_event(i, g) for i, g in enumerate(groups, 1)]
    _number_visits(events, cfg)
    return events
