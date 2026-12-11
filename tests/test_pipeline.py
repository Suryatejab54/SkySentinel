"""Behaviour of indexing, event correlation and alert rules."""
from src import tools
from src.config import Config
from src.correlation import evidence_quality
from src.pipeline import acknowledge, ingest, rebuild
from src.scenario import DEMO_ID, demo_frames, demo_telemetry


def frame(clock, zone, description):
    return {"ts": f"2026-01-15T{clock}", "zone": zone, "description": description,
            "source": "user_text"}


def run(conn, cfg, *frames, telemetry=()):
    ingest(conn, "t", "test", list(frames), list(telemetry), cfg)


def rules_fired(conn, session="t", kind="alert"):
    return [a["rule"] for a in tools.get_alerts(conn, session, kind=kind)]


def truck_events(conn, session=DEMO_ID):
    return tools.search_events(conn, session, object_type="truck")


# --- frame-by-frame index ---------------------------------------------------

def test_frame_saved_and_retrievable_by_time(demo):
    found = tools.search_frames(demo, DEMO_ID, start="12:00", end="12:00")  # whole minute
    assert [f["ts"][11:] for f in found] == ["12:00:00", "12:00:30"]
    assert found[0]["description"] == "Blue Ford F150 truck returns and parks at the garage."
    assert found[0]["telemetry_ts"] == found[0]["ts"]


def test_time_range_can_wrap_past_midnight(demo):
    clocks = {f["ts"][11:13] for f in tools.search_frames(demo, DEMO_ID, start="23:00", end="01:00")}
    assert clocks == {"23", "00"}


def test_object_query_returns_only_matching_frames(demo):
    found = tools.search_frames(demo, DEMO_ID, object_type="truck")
    assert [f["frame_id"] for f in found] == [
        "F-0007", "F-0008", "F-0009", "F-0010", "F-0014", "F-0015"]
    assert all("truck" in f["objects"] for f in found)


def test_text_search_treats_wildcards_literally(demo):
    assert tools.search_frames(demo, DEMO_ID, text="%") == []
    assert tools.search_frames(demo, DEMO_ID, text="footpath")


def test_frame_with_no_objects_is_indexed(demo):
    first = tools.search_frames(demo, DEMO_ID, frame_ids=["F-0001"])[0]
    assert first["objects"] == ""


# --- temporal correlation ---------------------------------------------------

def test_truck_logged_correctly_as_one_visit(demo):
    morning = truck_events(demo)[0]
    assert morning["frame_ids"] == ["F-0007", "F-0008", "F-0009", "F-0010"]
    assert morning["visit_no"] == 1
    assert morning["summary"].startswith("Blue Ford F150 spotted at main gate, 08:00")


def test_return_after_exit_is_a_second_visit(demo):
    assert [e["visit_no"] for e in truck_events(demo)] == [1, 2]
    insight = tools.get_alerts(demo, DEMO_ID, kind="insight")
    assert [i["rule"] for i in insight] == ["repeat_vehicle"]
    assert "possible repeat" in insight[0]["headline"]


def test_zone_change_without_exit_is_still_the_same_visit(conn, cfg):
    run(conn, cfg, frame("10:00:00", "main_gate", "Blue truck at the gate"),
        frame("10:01:00", "garage", "Blue truck at the garage"))
    assert [e["visit_no"] for e in truck_events(conn, "t")] == [1, 1]
    assert rules_fired(conn, kind="insight") == []


def test_long_gap_splits_events(conn, cfg):
    run(conn, cfg, frame("10:00:00", "main_gate", "Person at gate"),
        frame("10:30:00", "main_gate", "Person at gate"))
    assert len(tools.search_events(conn, "t")) == 2
    assert "loitering" not in rules_fired(conn)  # two sightings 30 min apart are not loitering


# --- alert rules ------------------------------------------------------------

def test_passing_person_does_not_trigger_loitering(conn, cfg):
    run(conn, cfg, frame("09:15:00", "main_gate", "Person walking past the gate"),
        frame("09:15:15", "main_gate", "Person walking past the gate"))
    assert rules_fired(conn) == []
    suppressed = tools.get_alerts(conn, "t", kind="suppressed")
    assert "15s" in suppressed[0]["rationale"]


def test_loitering_alert_raised_at_midnight(demo):
    alert = tools.get_alerts(demo, DEMO_ID, rule="loitering")[0]
    assert alert["headline"] == "Person loitering at main gate, 00:01"
    assert alert["severity"] == "high"
    assert alert["ts"].endswith("00:03:15")
    assert alert["frame_ids"] == ["F-0002", "F-0003", "F-0004", "F-0005"]
    assert alert["origin"] == "simulated"


def test_loitering_fires_on_the_frame_that_crosses_the_threshold(conn, cfg):
    frames = demo_frames()
    ingest(conn, "t", "test", frames[:4], [], cfg)  # up to 00:02:30 = 90s present
    assert "loitering" not in rules_fired(conn)
    ingest(conn, "t", "test", frames[:5], [], cfg)  # 00:03:15 = 135s present
    assert "loitering" in rules_fired(conn)


def test_restricted_zone_entry_triggers_alert(conn, cfg):
    run(conn, cfg, frame("14:30:00", "restricted_yard", "Person inside the yard"))
    assert rules_fired(conn) == ["restricted_zone"]


def test_weak_evidence_is_suppressed_with_a_reason(conn, cfg):
    run(conn, cfg, frame("14:30:00", "restricted_yard", "Possible person, heavy shadow"))
    assert rules_fired(conn) == []
    suppressed = tools.get_alerts(conn, "t", kind="suppressed")
    assert "below the minimum" in suppressed[0]["rationale"]


def test_after_hours_person_outside_sensitive_zone_is_benign(conn, cfg):
    run(conn, cfg, frame("23:10:00", "parking", "Person walking to a car"))
    assert rules_fired(conn) == []
    assert rules_fired(conn, kind="suppressed") == ["after_hours_person"]


def test_after_hours_person_in_sensitive_zone_alerts(conn, cfg):
    run(conn, cfg, frame("23:10:00", "warehouse", "Person at the warehouse door"))
    assert rules_fired(conn) == ["after_hours_person"]


def test_low_battery_raises_one_alert_per_episode(demo):
    alerts = tools.get_alerts(demo, DEMO_ID, rule="low_battery")
    assert len(alerts) == 1  # two samples are below 20%, one episode
    assert "18%" in alerts[0]["headline"]


def test_low_battery_while_docked_is_not_an_alert(conn, cfg):
    run(conn, cfg, telemetry=[{"ts": "2026-01-15T10:00:00", "battery_pct": 10,
                               "flight_state": "docked"}])
    assert rules_fired(conn) == []
    assert rules_fired(conn, kind="suppressed") == ["low_battery"]


def test_demo_scenario_produces_exactly_the_expected_alerts(demo):
    assert [(a["alert_id"], a["rule"]) for a in tools.get_alerts(demo, DEMO_ID)] == [
        ("A-001", "after_hours_person"), ("A-002", "loitering"),
        ("A-003", "restricted_zone"), ("A-004", "low_battery")]


# --- policy -----------------------------------------------------------------

def test_changing_policy_re_evaluates_alerts(demo):
    rebuild(demo, DEMO_ID, Config(loiter_seconds=600, enabled_rules=["loitering"]))
    assert tools.get_alerts(demo, DEMO_ID) == []
    rebuild(demo, DEMO_ID, Config(loiter_seconds=10, enabled_rules=["loitering"]))
    assert len(tools.get_alerts(demo, DEMO_ID)) == 3


def test_invalid_config_is_reported():
    assert Config(after_hours_start="25:00").validate()
    assert Config().validate() == []


# --- robustness -------------------------------------------------------------

def snapshot(conn):
    tables = ("frames", "detections", "events", "event_frames", "alerts", "alert_frames",
              "telemetry")
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


def test_reprocessing_does_not_duplicate_anything(demo, cfg):
    before = snapshot(demo)
    ingest(demo, DEMO_ID, "again", demo_frames(), demo_telemetry(), cfg)
    rebuild(demo, DEMO_ID, cfg)
    assert snapshot(demo) == before


def test_acknowledgement_survives_reprocessing(demo, cfg):
    acknowledge(demo, DEMO_ID, "A-002")
    ingest(demo, DEMO_ID, "again", demo_frames(), demo_telemetry(), cfg)
    status = {a["alert_id"]: a["status"] for a in tools.get_alerts(demo, DEMO_ID)}
    assert status["A-002"] == "acknowledged" and status["A-001"] == "open"


def test_out_of_order_and_duplicate_input(conn, cfg):
    frames = demo_frames()
    ingest(conn, "t", "test", frames[::-1] + frames, demo_telemetry(), cfg)
    assert len(tools.search_frames(conn, "t")) == len(frames)
    assert rules_fired(conn) == ["after_hours_person", "loitering", "restricted_zone", "low_battery"]


def test_empty_data_is_safe(conn, cfg):
    run(conn, cfg)
    assert tools.search_frames(conn, "t") == []
    assert tools.search_events(conn, "t") == []
    assert tools.get_alerts(conn, "t") == []
    assert tools.get_telemetry(conn, "t") == []
    assert "No frames" in tools.summarize_patrol(conn, "t")["sentence"]
    assert tools.explain_alert(conn, "t", "A-001") is None
    assert tools.get_event_evidence(conn, "t", "E-001") is None


def test_alert_explanation_returns_supporting_evidence(demo):
    found = tools.explain_alert(demo, DEMO_ID, "A-003")
    assert found["alert"]["rule"] == "restricted_zone"
    assert [f["frame_id"] for f in found["frames"]] == ["F-0017", "F-0018"]


def test_evidence_quality_invariants():
    assert evidence_quality(0.3, 5, True) == "weak"
    assert evidence_quality(0.95, 5, True) == "strong"
