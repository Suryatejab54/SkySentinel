"""Text parsing, typed input and the video path."""
from datetime import datetime

import pytest

from src.detection import parse_description, parse_frame_lines
from src.video import extract_frames, parse_notes, parse_vision_reply, video_to_frames


def test_description_gives_type_colour_and_stated_model():
    [truck] = parse_description("Blue Ford F-150 spotted at garage")
    assert (truck["object_type"], truck["color"]) == ("truck", "blue")
    assert truck["attributes"] == {"make_model": "Ford F150"}


def test_make_and_model_are_never_invented():
    assert parse_description("Blue truck at gate")[0]["attributes"] == {}


def test_negated_mentions_are_ignored():
    assert parse_description("No person or vehicle, no car in view") == []


def test_two_objects_keep_their_own_colours():
    found = {d["object_type"]: d["color"] for d in parse_description("White car and a red van")}
    assert found == {"car": "white", "van": "red"}


def test_hedged_language_lowers_confidence():
    assert parse_description("Possible person in shadow")[0]["confidence"] < 0.5


def test_typed_lines_report_each_bad_line():
    frames, errors = parse_frame_lines(
        "00:01 | main gate | Person at gate\nnonsense\n99:00 | parking | car\n10:00 | moon | car",
        "2026-01-15", ["main_gate", "parking"])
    assert [f["zone"] for f in frames] == ["main_gate"]
    assert len(errors) == 3


def test_video_sampling_timestamps_come_from_fps(video, tmp_path):
    offsets = [offset for offset, _ in extract_frames(video, 2, tmp_path / "out")]
    assert offsets == [0, 2, 4, 6, 8]


def test_video_without_a_model_is_labelled_unanalysed(video, tmp_path):
    notes, errors = parse_notes("2 | Person at the gate")
    frames, warnings = video_to_frames(video, tmp_path / "out", datetime(2026, 1, 15),
                                       "main_gate", 2, notes=notes)
    assert not errors and not warnings
    assert [f["source"] for f in frames] == [
        "video_unlabelled", "user_text", "video_unlabelled", "video_unlabelled", "video_unlabelled"]
    assert frames[1]["detections"][0]["object_type"] == "person"
    assert frames[0]["detections"] == []


def test_model_output_is_labelled_as_model_derived(video, tmp_path):
    fake = lambda path: ("A person.", [{"object_type": "person", "confidence": 0.8}])
    frames, _ = video_to_frames(video, tmp_path / "out", datetime(2026, 1, 15), "parking", 5,
                                labeller=fake, model_name="fake")
    assert {f["source"] for f in frames} == {"model:fake"}


def test_non_video_file_is_rejected(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    with pytest.raises(ValueError):
        extract_frames(bad, 1, tmp_path / "out")


def test_vision_reply_is_validated():
    reply = ('```json\n{"description": "A van.", "objects": ['
             '{"type": "van", "color": "White", "confidence": 7}, {"type": "ufo"}]}\n```')
    description, detections = parse_vision_reply(reply)
    assert description == "A van."
    assert detections == [{"object_type": "van", "confidence": 1.0, "color": "white"}]
