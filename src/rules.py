"""Layer 1 Deterministic security alert rules.

Every finding is categorized as:
  alert      - deterministic rule conditions were met with sufficient evidence
  suppressed - candidate considered and held back with explicit audit rationale
  insight    - contextual pattern worth surfacing, not a direct security alert
"""
from __future__ import annotations

from .config import RULE_NAMES, Config
from .correlation import fmt_duration, pretty_zone, seconds_between

ADVICE = {
    "loitering": "Review the linked video frames around the entrance or sensitive zone; verify whether the individual is authorized.",
    "restricted_zone": "Confirm authorization for the restricted area immediately and review all supporting frames.",
    "after_hours_person": "Check after-hours access logs for the observed time window and inspect the frame evidence.",
    "unattended_object": "Inspect the object across the recorded frames and verify whether an owner or authorized drop-off is expected.",
    "repeated_presence": "Review the recurring timestamps and frames to determine if the repeated visits correspond to routine staff or unexpected access.",
    "repeat_vehicle": "Cross-check visitor or delivery logs; matching is based on appearance attributes only (no plate identity claimed).",
}


def _finding(
    kind: str,
    rule: str,
    severity: str,
    ts: str,
    zone: str,
    headline: str,
    rationale: str,
    frame_ids: list[str],
    key: str,
    event: dict | None = None,
) -> dict:
    return {
        "kind": kind,
        "rule": rule,
        "severity": severity,
        "ts": ts,
        "zone": zone,
        "headline": headline,
        "rationale": rationale,
        "recommendation": ADVICE.get(rule, "Review the associated video frames.") if kind != "suppressed" else "No action needed.",
        "confidence": event["confidence"] if event else None,
        "quality": event["quality"] if event else "rule evaluation",
        "event_id": event["event_id"] if event else None,
        "frame_ids": list(dict.fromkeys(frame_ids)),
        "dedupe_key": key,
        "created_by": "rule_engine",
    }


def _event_finding(
    kind: str,
    rule: str,
    severity: str,
    ts: str,
    event: dict,
    headline: str,
    rationale: str,
) -> dict:
    return _finding(
        kind,
        rule,
        severity,
        ts,
        event["zone"],
        headline,
        rationale,
        event["frame_ids"],
        f"{rule}|{event['zone']}|{event['start_ts']}",
        event,
    )


def _weak(rule: str, severity: str, event: dict, cfg: Config) -> dict:
    return _event_finding(
        "suppressed",
        rule,
        severity,
        event["start_ts"],
        event,
        f"Low-confidence sighting at {pretty_zone(event['zone'])} not escalated",
        f"{RULE_NAMES.get(rule, rule)} conditions matched, but mean confidence "
        f"{event['confidence']:.2f} is below the configured threshold {cfg.min_confidence:.2f}.",
    )


def _loitering(event: dict, cfg: Config) -> dict | None:
    if event["object_type"] != "person" or event["zone"] not in cfg.loiter_zones:
        return None
    start, zone = event["start_ts"], pretty_zone(event["zone"])
    weak = event["confidence"] < cfg.min_confidence
    limit = fmt_duration(cfg.loiter_seconds)
    if event["duration_s"] < cfg.loiter_seconds:
        if weak:
            return None
        seen = (
            "appeared in a single sampled frame, so duration cannot be established"
            if len(event["frame_ids"]) == 1
            else f"was observed for {fmt_duration(event['duration_s'])}"
        )
        return _event_finding(
            "suppressed",
            "loitering",
            "medium",
            start,
            event,
            f"Brief presence at {zone} not escalated as loitering",
            f"The person {seen}. Prolonged-presence threshold is {limit}.",
        )
    if weak:
        return _weak("loitering", "medium", event, cfg)
    crossed = next(
        t for t in event["frame_times"]
        if seconds_between(start, t) >= cfg.loiter_seconds
    )
    severity = "high" if cfg.is_after_hours(start[11:16]) else "medium"
    return _event_finding(
        "alert",
        "loitering",
        severity,
        crossed,
        event,
        f"Prolonged presence at {zone}, {start[11:16]}",
        f"A person remained at {zone} from {start[11:19]} to {event['end_ts'][11:19]} "
        f"({fmt_duration(event['duration_s'])}, {len(event['frame_ids'])} frames, "
        f"{event['association']}). Exceeded the {limit} threshold at {crossed[11:19]}.",
    )


def _restricted_zone(event: dict, cfg: Config) -> dict | None:
    if event["zone"] not in cfg.restricted_zones or event["object_type"] == "animal":
        return None
    if event["confidence"] < cfg.min_confidence:
        return _weak("restricted_zone", "high", event, cfg)
    zone = pretty_zone(event["zone"])
    return _event_finding(
        "alert",
        "restricted_zone",
        "high",
        event["start_ts"],
        event,
        f"{event['label']} in restricted {zone}, {event['start_ts'][11:16]}",
        f"A {event['object_type']} was observed inside {zone}, which is configured as a restricted zone.",
    )


def _after_hours_person(event: dict, cfg: Config) -> dict | None:
    if event["object_type"] != "person":
        return None
    late = [t for t in event["frame_times"] if cfg.is_after_hours(t[11:16])]
    if not late:
        return None
    zone = pretty_zone(event["zone"])
    window = f"{cfg.after_hours_start}-{cfg.after_hours_end}"
    if event["zone"] not in cfg.sensitive_zones:
        return _event_finding(
            "suppressed",
            "after_hours_person",
            "medium",
            late[0],
            event,
            f"After-hours person at {zone} not escalated",
            f"Sighting occurred during after-hours ({window}), but {zone} is not a configured sensitive zone.",
        )
    if event["confidence"] < cfg.min_confidence:
        return _weak("after_hours_person", "medium", event, cfg)
    return _event_finding(
        "alert",
        "after_hours_person",
        "medium",
        late[0],
        event,
        f"After-hours person at {zone}, {late[0][11:16]}",
        f"A person was observed at sensitive zone {zone} at {late[0][11:19]} inside after-hours ({window}).",
    )


def _unattended_object(event: dict, cfg: Config) -> dict | None:
    if event["event_type"] != "unattended_object":
        return None
    zone = pretty_zone(event["zone"])
    limit = fmt_duration(cfg.unattended_seconds)
    if len(event["frame_ids"]) < 2 or event["duration_s"] < cfg.unattended_seconds:
        return _event_finding(
            "suppressed",
            "unattended_object",
            "medium",
            event["start_ts"],
            event,
            f"Brief {event['label']} observation at {zone} not escalated",
            f"{event['label']} was observed across {len(event['frame_ids'])} frame(s) "
            f"({fmt_duration(event['duration_s'])}); unattended alert requires >= 2 observations spanning {limit}.",
        )
    if event["confidence"] < cfg.min_confidence:
        return _weak("unattended_object", "medium", event, cfg)
    return _event_finding(
        "alert",
        "unattended_object",
        "medium",
        event["end_ts"],
        event,
        f"Possible unattended {event['label'].lower()} at {zone}, {event['start_ts'][11:16]}",
        f"{event['label']} remained visible at {zone} across {len(event['frame_ids'])} frames "
        f"from {event['start_ts'][11:19]} to {event['end_ts'][11:19]} ({fmt_duration(event['duration_s'])}).",
    )


def _repeat_vehicle(events: list[dict]) -> list[dict]:
    by_signature: dict[tuple, list[dict]] = {}
    for event in events:
        if event["event_type"] == "vehicle_visit":
            signature = (event["object_type"], event["color"], event["make_model"])
            by_signature.setdefault(signature, []).append(event)
    findings = []
    for group in by_signature.values():
        visits: dict[int, dict] = {}
        for event in group:
            visits.setdefault(event["visit_no"], event)
        if len(visits) < 2:
            continue
        label = group[0]["label"]
        times = ", ".join(v["start_ts"][11:16] for v in visits.values())
        second = visits[2]
        findings.append(_finding(
            "insight",
            "repeat_vehicle",
            "info",
            second["start_ts"],
            second["zone"],
            f"{label} observed across {len(visits)} visits (possible repeat)",
            f"{len(visits)} separate visits at {times} match on visible vehicle type and colour only. "
            f"Physical vehicle identity is not verified without license-plate confirmation.",
            [f for e in group for f in e["frame_ids"]],
            f"repeat_vehicle|{label}",
            second,
        ))
    return findings


def _repeated_presence(events: list[dict], cfg: Config) -> list[dict]:
    by_zone: dict[str, list[dict]] = {}
    for event in events:
        if event["object_type"] == "person" and event["zone"] in cfg.sensitive_zones:
            by_zone.setdefault(event["zone"], []).append(event)
    findings = []
    for zone, group in by_zone.items():
        if len(group) < 2:
            continue
        times = ", ".join(e["start_ts"][11:16] for e in group)
        latest = group[-1]
        findings.append(_finding(
            "insight",
            "repeated_presence",
            "info",
            latest["start_ts"],
            zone,
            f"Repeated person presence in {pretty_zone(zone)} ({len(group)} events)",
            f"{len(group)} separate person presence events were observed in sensitive zone "
            f"{pretty_zone(zone)} at {times}. Individuals are not biometrically identified.",
            [f for e in group for f in e["frame_ids"]],
            f"repeated_presence|{zone}",
            latest,
        ))
    return findings


def evaluate(events: list[dict], frames: list[dict], cfg: Config) -> list[dict]:
    """Run all enabled deterministic security rules in deterministic time order."""
    findings = [
        found
        for event in events
        for rule in (_loitering, _restricted_zone, _after_hours_person, _unattended_object)
        if (found := rule(event, cfg))
    ]
    findings += _repeat_vehicle(events) + _repeated_presence(events, cfg)
    findings = [f for f in findings if f["rule"] in cfg.enabled_rules]

    # Validate every finding references existing frames
    valid_frame_ids = {f.get("frame_id") for f in frames if f.get("frame_id")}
    if valid_frame_ids:
        for finding in findings:
            finding["frame_ids"] = [fid for fid in finding["frame_ids"] if fid in valid_frame_ids]
        findings = [f for f in findings if f["frame_ids"]]

    findings.sort(key=lambda f: (f["ts"], f["rule"], f["zone"]))
    counters = {"alert": 0, "suppressed": 0, "insight": 0}
    prefix = {"alert": "A", "suppressed": "S", "insight": "I"}
    for finding in findings:
        counters[finding["kind"]] += 1
        finding["alert_id"] = f"{prefix[finding['kind']]}-{counters[finding['kind']]:03d}"
    return findings
