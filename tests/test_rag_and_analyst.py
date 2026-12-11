"""Tests for local Hugging Face embeddings, FAISS indexing, hybrid RAG, precision/recall eval, and Groq Agent."""
import json
from unittest.mock import MagicMock

import pytest

from src import tools
from src.analyst import SecurityAnalystAgent
from src.embeddings import LocalEmbedder
from src.llm import GroqAgentClient
from src.pipeline import ingest
from src.vector_store import FaissFrameStore
from tests.fixtures import SEMANTIC_EVAL_DATASET, seed_test_session


def test_local_embeddings_and_sqlite_cache(conn):
    embedder = LocalEmbedder(conn=conn)
    v1 = embedder.embed_query("Did any automobile enter the property?")
    assert v1.shape[0] == 1 and v1.shape[1] == 384
    # Cached in SQLite
    cached_count = conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
    assert cached_count == 1
    v2 = embedder.embed_query("Did any automobile enter the property?")
    assert (v1 == v2).all()


def test_faiss_index_semantic_search_and_rebuild(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-rag", cfg, vector_store=vs)

    # Semantic search: "automobile" should find white sedan / car even without word "automobile"
    hits = vs.search(conn, sid, "Did any automobile enter the property?", top_k=3)
    top_ids = [h["frame_id"] for h in hits]
    assert "frame_0003" in top_ids or "frame_0004" in top_ids

    # Delete FAISS index file and verify seamless rebuild from SQLite records
    vs.index_path(sid).unlink()
    assert not vs.index_path(sid).exists()
    rebuilt = vs.rebuild_session_index(conn, sid)
    assert rebuilt == 8
    hits_after = vs.search(conn, sid, "unattended luggage or bag", top_k=3)
    assert any(h["frame_id"] in ("frame_0005", "frame_0006") for h in hits_after)


def test_hybrid_sql_and_vector_retrieval_with_metadata_filters(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-hyb", cfg, vector_store=vs)

    # Filter by zone + natural language query
    hits = tools.hybrid_search_frames(
        conn, sid, "person standing or walking", vector_store=vs, zone="restricted_yard", top_k=5
    )
    assert [h["frame_id"] for h in hits] == ["frame_0007"]

    # Temporal filter after hours (00:00 - 05:00)
    night_hits = tools.hybrid_search_frames(
        conn, sid, "someone near entrance", vector_store=vs, start="00:00", end="05:00", top_k=5
    )
    assert {h["frame_id"] for h in night_hits} == {"frame_0001", "frame_0002"}


def test_semantic_search_precision_and_recall_at_k(conn, data_dir, cfg):
    """Evaluate actual Precision@3 and Recall@3 on the labelled semantic evaluation fixture."""
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-eval", cfg, vector_store=vs)

    k = 3
    precisions, recalls = [], []
    for item in SEMANTIC_EVAL_DATASET:
        hits = tools.hybrid_search_frames(conn, sid, item["query"], vector_store=vs, top_k=k)
        retrieved = {h["frame_id"] for h in hits}
        rel = item["relevant_frames"]
        tp = len(retrieved & rel)
        precisions.append(tp / k)
        recalls.append(tp / len(rel))

    mean_p = sum(precisions) / len(precisions)
    mean_r = sum(recalls) / len(recalls)
    assert mean_r >= 0.8, f"Expected recall@3 >= 0.8, got {mean_r:.2f}"
    assert mean_p >= 0.4, f"Expected precision@3 >= 0.4, got {mean_p:.2f}"


def test_groq_agent_tool_calling_and_persistent_memory(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-agent", cfg, vector_store=vs)

    mock_groq = MagicMock(spec=GroqAgentClient)
    mock_groq.api_key = "test-groq-key"
    mock_groq.model = "llama-3.3-70b-versatile"

    # Turn 1: agent calls get_existing_alerts -> then answers citing real frames
    mock_groq.chat.side_effect = [
        {
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_existing_alerts", "arguments": json.dumps({"video_id": sid})},
            }],
            "tokens": 80,
        },
        {
            "content": "**Direct Answer:** Restricted-zone entry was detected at 14:30:00 [frame_0007].",
            "tool_calls": [],
            "tokens": 110,
        },
    ]

    agent = SecurityAnalystAgent(conn, sid, cfg, vector_store=vs, groq_client=mock_groq)
    res = agent.answer("Were there any suspicious activities?")
    assert "frame_0007" in res["answer"]
    assert res["tool_calls"][0]["tool"] == "get_existing_alerts"
    assert "frame_0007" in res["frame_ids"]

    # Persistent SQLite memory holds both user and assistant messages
    mem = tools.get_agent_memory(conn, sid)
    assert len(mem) == 2
    assert mem[0]["role"] == "user"
    assert mem[1]["role"] == "assistant"


def test_groq_hallucination_prevention_rejects_invented_frames(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-halluc", cfg, vector_store=vs)

    mock_groq = MagicMock(spec=GroqAgentClient)
    mock_groq.api_key = "test-groq-key"
    mock_groq.model = "llama-3.3-70b-versatile"
    mock_groq.chat.side_effect = [
        {
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "search_frames", "arguments": json.dumps({"query": "restricted"})},
            }],
            "tokens": 60,
        },
        {
            "content": "Intruder seen in [frame_9999] carrying a ladder.",
            "tool_calls": [],
            "tokens": 60,
        },
    ]

    agent = SecurityAnalystAgent(conn, sid, cfg, vector_store=vs, groq_client=mock_groq)
    res = agent.answer("What happened in the restricted yard?")
    assert "frame_9999" not in res["answer"]
    assert "discarded" in (res["note"] or "").lower()


def test_groq_failure_falls_back_cleanly(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-fail", cfg, vector_store=vs)

    mock_groq = MagicMock(spec=GroqAgentClient)
    mock_groq.api_key = "test-groq-key"
    mock_groq.model = "llama-3.3-70b-versatile"
    mock_groq.chat.side_effect = TimeoutError("Groq API timed out")

    agent = SecurityAnalystAgent(conn, sid, cfg, vector_store=vs, groq_client=mock_groq)
    res = agent.answer("What happened in this video?")
    assert "frame_0001" in str(res["frame_ids"]) or len(res["records"]) > 0
    assert "failed" in (res["note"] or "").lower()


def test_session_isolation(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid1 = seed_test_session(conn, "ses-iso-1", cfg, vector_store=vs)
    ingest(
        conn,
        "ses-iso-2",
        "other_cam.mp4",
        [{
            "frame_id": "frame_0001", "ts": "2026-06-02T11:00:00", "zone": "parking",
            "description": "Empty parking lot.", "source": "model:gemini-2.5-flash", "detections": [],
        }],
        cfg,
        vector_store=vs,
    )
    assert len(tools.search_frames(conn, sid1)) == 8
    assert len(tools.search_frames(conn, "ses-iso-2")) == 1
    assert tools.get_alerts(conn, "ses-iso-2") == []


def test_agent_create_alert_tool_validates_evidence(conn, cfg):
    sid = seed_test_session(conn, "ses-tool-alert", cfg)
    agent = SecurityAnalystAgent(conn, sid, cfg)

    rejected = agent.execute_tool("create_alert", {
        "severity": "high",
        "reason": "Fake alert",
        "evidence": ["frame_9999"],
    })
    assert rejected["status"] == "rejected"

    created = agent.execute_tool("create_alert", {
        "event_id": "E-001",
        "severity": "medium",
        "reason": "Corroborated suspicious lingering.",
        "evidence": ["frame_0001", "frame_0002"],
    })
    assert created["status"] == "created"
    assert created["alert"]["frame_ids"] == ["frame_0001", "frame_0002"]


def test_all_eight_agent_tools_and_unrecorded_refusal(conn, data_dir, cfg):
    vs = FaissFrameStore(data_dir / "faiss", LocalEmbedder(conn=conn))
    sid = seed_test_session(conn, "ses-all-tools", cfg, vector_store=vs)
    agent = SecurityAnalystAgent(conn, sid, cfg, vector_store=vs)

    assert agent.execute_tool("search_frames", {"query": "white car"})["count"] >= 1
    assert agent.execute_tool("get_frame_details", {"frame_id": "frame_0001"})["frame_id"] == "frame_0001"
    assert agent.execute_tool("get_event_history", {"video_id": sid, "object_type": "car"})["count"] >= 1
    assert agent.execute_tool("get_object_observations", {"video_id": sid, "object_type": "person"})["count"] >= 1
    assert agent.execute_tool("get_activity_timeline", {"video_id": sid, "zone": "entrance"})["count"] >= 1
    alerts_out = agent.execute_tool("get_existing_alerts", {"video_id": sid})
    assert alerts_out["count"] >= 1
    first_alert_id = alerts_out["alerts"][0]["alert_id"]
    rec_out = agent.execute_tool("recommend_action", {"alert_id": first_alert_id})
    assert rec_out["alert_id"] == first_alert_id

    # Unrecorded personal identity / clothing questions must refuse rather than guess
    refusal = agent.answer("What was the intruder wearing and what is their name?")
    assert "does not establish" in refusal["answer"].lower()
    assert refusal["frame_ids"] == []

