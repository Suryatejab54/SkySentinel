"""The analyst answers from stored records only."""
import pytest

from src.analyst import EXAMPLES, answer
from src.scenario import DEMO_ID


def ask(conn, cfg, question, llm=None):
    return answer(conn, DEMO_ID, question, cfg, llm)


@pytest.mark.parametrize("question", EXAMPLES)
def test_every_example_question_returns_evidence(demo, cfg, question):
    result = ask(demo, cfg, question)
    assert result["frame_ids"], result["answer"]
    assert "no LLM" in result["mode"]


def test_why_did_an_alert_fire(demo, cfg):
    result = ask(demo, cfg, "Why did alert A-003 fire?")
    assert "Restricted-zone entry" in result["answer"]
    assert result["frame_ids"] == ["F-0017", "F-0018"]


def test_truck_question_returns_the_truck_frames(demo, cfg):
    assert len(ask(demo, cfg, "show all truck events")["frame_ids"]) == 6


def test_truck_visit_count(demo, cfg):
    assert "Blue Ford F150: 2 visit(s)" in ask(demo, cfg, "How many times did the truck enter?")["answer"]


def test_after_hours_people(demo, cfg):
    result = ask(demo, cfg, "Were there any after-hours people detections?")
    assert "2 person event(s)" in result["answer"] and "A-001" in result["answer"]


@pytest.mark.parametrize("question", [
    "Was there a helicopter?", "What was the intruder wearing?", "Who owns the truck?"])
def test_says_when_evidence_is_insufficient(demo, cfg, question):
    result = ask(demo, cfg, question)
    assert result["records"] == []
    assert "evidence" in result["answer"] or "can't answer" in result["answer"]


def test_unknown_alert_id(demo, cfg):
    assert "no record A-999" in ask(demo, cfg, "explain A-999")["answer"]


def test_llm_citing_an_unretrieved_frame_is_discarded(demo, cfg):
    result = ask(demo, cfg, "Why did alert A-003 fire?", llm=lambda _: "See [F-9999].")
    assert "F-9999" not in result["answer"]
    assert "discarded" in result["note"]


def test_grounded_llm_answer_is_used_and_labelled(demo, cfg):
    result = ask(demo, cfg, "Why did alert A-003 fire?", llm=lambda _: "Yard entry [F-0017].")
    assert result["answer"] == "Yard entry [F-0017]."
    assert result["mode"].startswith("LLM")


def test_llm_failure_falls_back(demo, cfg):
    def broken(_):
        raise TimeoutError

    result = ask(demo, cfg, "What happened?", llm=broken)
    assert "frames" in result["answer"] and "failed" in result["note"]
