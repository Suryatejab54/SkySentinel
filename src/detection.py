"""Text-frame detector: turns a frame description into structured detections.

This is keyword matching, not computer vision. It is the detection path for
simulated and typed frames; confidence is a heuristic, not a model score.
"""
from __future__ import annotations

import re
from datetime import datetime

KEYWORDS = {
    "person": ("person", "people", "man", "woman", "individual", "pedestrian", "guard",
               "visitor", "intruder", "someone", "worker"),
    "truck": ("truck", "pickup", "f150", "lorry"),
    "car": ("car", "sedan", "suv", "hatchback"),
    "van": ("van",),
    "bus": ("bus",),
    "motorcycle": ("motorcycle", "motorbike", "scooter"),
    "bicycle": ("bicycle", "cyclist"),
    "animal": ("dog", "cat", "animal", "deer"),
}
WORD_TO_TYPE = {word: kind for kind, words in KEYWORDS.items() for word in words}
WORD_TO_TYPE.update({"men": "person", "women": "person", "trucks": "truck", "cars": "car",
                     "vans": "van", "dogs": "animal", "guards": "person", "workers": "person"})
COLORS = {"blue", "red", "white", "black", "silver", "grey", "gray", "green", "yellow"}
MAKE_MODELS = {r"ford\s+f150": "Ford F150"}  # recorded only when the text says it
HEDGES = {"possible", "possibly", "maybe", "unclear", "shadow", "blurry", "faint", "appears"}
EXIT_PATTERN = r"\b(leav\w+|exit\w*|depart\w*|drives? (out|away|off)|driving (out|away|off))\b"
ENTER_PATTERN = r"\b(enter\w*|arriv\w+|pulls? up|pulling up|return\w*)\b"

CLEAR_CONFIDENCE = 0.9
HEDGED_CONFIDENCE = 0.4


def parse_description(text: str) -> list[dict]:
    """One detection per object type mentioned. Negated mentions are ignored."""
    lowered = text.lower().replace("f-150", "f150")
    tokens = re.findall(r"[a-z0-9]+", lowered)
    confidence = HEDGED_CONFIDENCE if HEDGES & set(tokens) else CLEAR_CONFIDENCE
    action = ("exit" if re.search(EXIT_PATTERN, lowered)
              else "enter" if re.search(ENTER_PATTERN, lowered) else None)
    make_model = next((name for pattern, name in MAKE_MODELS.items()
                       if re.search(pattern, lowered)), None)

    found: dict[str, dict] = {}
    for i, token in enumerate(tokens):
        kind = WORD_TO_TYPE.get(token)
        if not kind or {"no", "without"} & set(tokens[max(0, i - 2):i]):
            continue
        color = None
        for previous in reversed(tokens[max(0, i - 3):i]):
            if previous in WORD_TO_TYPE:
                break
            if previous in COLORS:
                color = "grey" if previous == "gray" else previous
                break
        detection = found.setdefault(kind, {
            "object_type": kind, "confidence": confidence, "track_id": None,
            "color": None, "action": action, "attributes": {}})
        detection["color"] = detection["color"] or color
        if kind == "truck" and make_model:
            detection["attributes"]["make_model"] = make_model
    return list(found.values())


def parse_frame_lines(text: str, day: str, zones: list[str]) -> tuple[list[dict], list[str]]:
    """Parse typed lines `HH:MM[:SS] | zone | description` into frames.

    Returns (frames, errors) so one bad line never silently disappears.
    """
    frames, errors = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|", 2)]
        if len(parts) != 3 or not all(parts):
            errors.append(f"Line {number}: use `HH:MM | zone | description`.")
            continue
        clock, zone, description = parts
        zone = zone.lower().replace(" ", "_")
        ts = None
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                ts = datetime.strptime(f"{day} {clock}", f"%Y-%m-%d {fmt}")
                break
            except ValueError:
                pass
        if ts is None:
            errors.append(f"Line {number}: '{clock}' is not a time (HH:MM or HH:MM:SS).")
        elif zone not in zones:
            errors.append(f"Line {number}: unknown zone '{zone}'. Known: {', '.join(zones)}.")
        elif len(description) > 500:
            errors.append(f"Line {number}: description is over 500 characters.")
        else:
            frames.append({"ts": ts.isoformat(), "zone": zone, "description": description,
                           "source": "user_text"})
    return frames, errors
