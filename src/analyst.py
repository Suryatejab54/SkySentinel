"""Groq-powered Security Analyst Agent with controlled tool calling, hybrid RAG, and SQLite memory."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import Any

from . import tools
from .config import RULE_NAMES, Config
from .correlation import fmt_duration, pretty_zone
from .detection import WORD_TO_TYPE
from .llm import GroqAgentClient

log = logging.getLogger("skysentinel.analyst")

EXAMPLES = [
    "What happened in this video?",
    "What objects were detected?",
    "Were there any suspicious activities?",
    "How many vehicles were observed?",
    "Did any vehicle appear repeatedly?",
    "What happened near the entrance?",
    "Show me all observations involving people.",
    "Which alerts have the strongest evidence?",
    "Summarise the important events.",
    "What happened before the detected incident?",
]

QUERY_WORDS = {**WORD_TO_TYPE, "vehicle": "vehicle", "vehicles": "vehicle", "anyone": "person"}
UNRECORDED = {
    "name", "face", "identity", "plate", "license", "numberplate",
    "shoes", "clothing", "intent", "intention", "age", "gender", "owner",
}

AGENT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_frames",
            "description": "Hybrid semantic (FAISS) and structured SQL search across analysed video frames.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "video_id": {"type": "string", "description": "Optional video_id or session_id."},
                    "start_time": {"type": "string", "description": "Optional start time HH:MM."},
                    "end_time": {"type": "string", "description": "Optional end time HH:MM."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_frame_details",
            "description": "Retrieve full visual description, objects, activities, risks, uncertainties, and linked events/alerts for a frame_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_id": {"type": "string", "description": "Exact frame_id (e.g. frame_0001)."},
                },
                "required": ["frame_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_event_history",
            "description": "Get correlated multi-frame events for a video, optionally filtered by object_type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "Video or session ID."},
                    "object_type": {"type": "string", "description": "Optional object type filter (e.g. person, car, truck, vehicle)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_observations",
            "description": "Retrieve frame-by-frame object detections, attributes, and confidence scores.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "Video or session ID."},
                    "object_type": {"type": "string", "description": "Optional object type filter."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_activity_timeline",
            "description": "Retrieve chronological frame descriptions, activities, risks, and uncertainties, optionally filtered by zone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "Video or session ID."},
                    "zone": {"type": "string", "description": "Optional zone name."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_existing_alerts",
            "description": "List existing rule-based and analyst-created alerts, optionally filtered by severity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "Video or session ID."},
                    "severity": {"type": "string", "description": "Optional severity filter: high, medium, low."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_alert",
            "description": "Create an evidence-backed security alert when multiple observations warrant escalation. Never triggers physical actions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string", "description": "Related event_id (e.g. E-001) or empty string."},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string", "description": "Evidence-grounded justification."},
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of existing supporting frame_ids.",
                    },
                },
                "required": ["severity", "reason", "evidence"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_action",
            "description": "Retrieve recommended human review and follow-up actions for an alert_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "alert_id": {"type": "string", "description": "Alert ID (e.g. A-001)."},
                },
                "required": ["alert_id"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are SkySentinel's Senior Security Analyst Agent.
You analyze real surveillance video observations stored in SQLite and indexed in FAISS.

MANDATORY RULES:
1. Always retrieve evidence using the provided tools BEFORE answering. Never guess or fabricate observations.
2. Cite exact supporting frame IDs (e.g., [frame_0001]) and timestamps from retrieved tool outputs.
3. Never invent vehicle makes, license plates, personal identities, or unrecorded clothing/intent details.
4. Never claim two vehicles are the exact same physical vehicle based solely on color/type; explicitly note uncertainty.
5. If no relevant evidence exists in the tools' outputs, clearly state that the available video evidence does not establish an answer.
6. Never propose or imply autonomous physical actions; only recommend human review steps.

Structure your final response clearly with:
- **Direct Answer**
- **Explanation & Timeline** (with timestamps)
- **Supporting Evidence** (frame IDs)
- **Confidence & Uncertainties**
- **Recommended Follow-up**"""


def cite(frame_ids: list[str]) -> str:
    shown = ", ".join(frame_ids[:8]) + (", …" if len(frame_ids) > 8 else "")
    return f"[{shown}]" if frame_ids else "[no frames]"


class SecurityAnalystAgent:
    """Orchestrates hybrid semantic+SQL tool retrieval and Groq LLM reasoning with persistent memory."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        cfg: Config,
        *,
        vector_store=None,
        groq_client: GroqAgentClient | None = None,
    ):
        self.conn = conn
        self.session_id = session_id
        self.cfg = cfg
        self.vector_store = vector_store
        self.groq_client = groq_client

    def _resolve_sid(self, video_id: str | None) -> str:
        if not video_id:
            return self.session_id
        resolved = tools.resolve_session_id(self.conn, video_id)
        return resolved or self.session_id

    # --- 8 Tool Implementations ------------------------------------------------

    def tool_search_frames(
        self,
        query: str,
        video_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_sid(video_id)
        hits = tools.hybrid_search_frames(
            self.conn,
            sid,
            query,
            vector_store=self.vector_store,
            start=start_time,
            end=end_time,
            top_k=10,
        )
        # If hybrid search returned nothing for broad queries, return recent session frames as context
        if not hits and any(k in query.lower() for k in ("all", "summary", "everything", "video", "happened")):
            hits = tools.search_frames(self.conn, sid, start=start_time, end=end_time)[:10]
        compact = [
            {
                "frame_id": f["frame_id"],
                "ts": f["ts"],
                "offset_s": f.get("offset_s"),
                "zone": f["zone"],
                "description": f["description"],
                "objects": f.get("objects", ""),
                "activities": f.get("activities", []),
                "potential_risks": f.get("potential_risks", []),
                "uncertainties": f.get("uncertainties", []),
                "hybrid_score": f.get("hybrid_score"),
            }
            for f in hits
        ]
        return {"frames": compact, "count": len(compact)}

    def tool_get_frame_details(self, frame_id: str) -> dict[str, Any]:
        found = tools.get_frame_details(self.conn, self.session_id, frame_id)
        if not found:
            return {"error": f"Frame '{frame_id}' does not exist in this video session."}
        frame = found["frame"]
        return {
            "frame_id": frame["frame_id"],
            "ts": frame["ts"],
            "offset_s": frame.get("offset_s"),
            "zone": frame["zone"],
            "description": frame["description"],
            "environmental_conditions": frame.get("environmental_conditions", ""),
            "activities": frame.get("activities", []),
            "spatial_relationships": frame.get("spatial_relationships_list", []),
            "potential_risks": frame.get("potential_risks", []),
            "uncertainties": frame.get("uncertainties", []),
            "detections": found["detections"],
            "linked_events": [e["event_id"] for e in found["events"]],
            "linked_alerts": [a["alert_id"] for a in found["alerts"]],
        }

    def tool_get_event_history(
        self,
        video_id: str | None = None,
        object_type: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_sid(video_id)
        events = tools.search_events(self.conn, sid, object_type=object_type)
        return {"events": events[:25], "count": len(events)}

    def tool_get_object_observations(
        self,
        video_id: str | None = None,
        object_type: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_sid(video_id)
        obs = tools.get_object_observations(self.conn, sid, object_type=object_type)
        return {"observations": obs[:35], "count": len(obs)}

    def tool_get_activity_timeline(
        self,
        video_id: str | None = None,
        zone: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_sid(video_id)
        timeline = tools.get_activity_timeline(self.conn, sid, zone=zone)
        return {"timeline": timeline[:30], "count": len(timeline)}

    def tool_get_existing_alerts(
        self,
        video_id: str | None = None,
        severity: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_sid(video_id)
        alerts = tools.get_alerts(self.conn, sid, kind=None, severity=severity)
        return {"alerts": alerts, "count": len(alerts)}

    def tool_create_alert(
        self,
        severity: str,
        reason: str,
        evidence: list[str],
        event_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            created = tools.create_evidence_alert(
                self.conn,
                self.session_id,
                event_id=event_id or None,
                severity=severity,
                headline=f"Analyst escalation: {reason[:90]}",
                reason=reason,
                evidence_frame_ids=evidence,
                recommendation="Review the cited video frames and verify authorization.",
                rule="groq_analyst",
                created_by="groq_analyst",
            )
            return {"status": "created", "alert": created}
        except ValueError as exc:
            return {"status": "rejected", "error": str(exc)}

    def tool_recommend_action(self, alert_id: str) -> dict[str, Any]:
        found = tools.explain_alert(self.conn, self.session_id, alert_id)
        if not found:
            return {"error": f"Alert '{alert_id}' not found."}
        a = found["alert"]
        return {
            "alert_id": a["alert_id"],
            "headline": a["headline"],
            "severity": a["severity"],
            "status": a["status"],
            "recommendation": a["recommendation"],
            "evidence_frames": a["frame_ids"],
        }

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        dispatch = {
            "search_frames": self.tool_search_frames,
            "get_frame_details": self.tool_get_frame_details,
            "get_event_history": self.tool_get_event_history,
            "get_object_observations": self.tool_get_object_observations,
            "get_activity_timeline": self.tool_get_activity_timeline,
            "get_existing_alerts": self.tool_get_existing_alerts,
            "create_alert": self.tool_create_alert,
            "recommend_action": self.tool_recommend_action,
        }
        fn = dispatch.get(name)
        if fn is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"error": f"Invalid tool arguments for '{name}': {exc}"}

    # --- Deterministic Hybrid Retrieval Fallback -------------------------------

    def _deterministic_retrieval(self, question: str) -> dict[str, Any]:
        q = question.lower().strip()
        words = re.findall(r"[a-z0-9_]+", q)
        obj = next((QUERY_WORDS[w] for w in words if w in QUERY_WORDS), None)
        zone = next(
            (z for z in self.cfg.zones if z in q or pretty_zone(z) in q),
            None,
        )
        has = lambda *phrases: any(p in q for p in phrases)

        frames_in_session = tools.search_frames(self.conn, self.session_id)
        if not frames_in_session:
            return {
                "tool": "none",
                "answer": "No analysed video frames exist in this session yet. Upload and analyse a video first.",
                "records": [],
                "frame_ids": [],
            }

        if match := re.search(r"\b([asi])-(\d{3})\b", q):
            alert_id = f"{match[1].upper()}-{match[2]}"
            found = tools.explain_alert(self.conn, self.session_id, alert_id)
            if not found:
                return {"tool": "get_existing_alerts", "answer": f"No alert or record '{alert_id}' exists in this video.", "records": [], "frame_ids": []}
            a = found["alert"]
            ans = (
                f"**Direct Answer:** {alert_id} ({RULE_NAMES.get(a['rule'], a['rule'])}, {a['severity']} severity) "
                f"occurred at {a['ts'][11:19]}.\n\n"
                f"**Explanation:** {a['rationale']}\n\n"
                f"**Supporting Evidence:** {cite(a['frame_ids'])}\n\n"
                f"**Recommended Follow-up:** {a['recommendation']}"
            )
            return {"tool": "get_existing_alerts", "answer": ans, "records": found["frames"], "frame_ids": a["frame_ids"]}

        if UNRECORDED & set(words):
            return {
                "tool": "none",
                "answer": (
                    "The available video evidence does not establish that. Stored observations capture "
                    "visible object types, colors, activities, zones, timestamps, and environmental conditions — "
                    "not personal identity, license plates, or hidden intent."
                ),
                "records": [],
                "frame_ids": [],
            }

        if has("strongest", "best evidence", "most reliable"):
            events = tools.search_events(self.conn, self.session_id, object_type=obj, zone=zone)
            rank = {"strong": 0, "moderate": 1, "weak": 2}
            events.sort(key=lambda e: (rank.get(e["quality"], 3), -len(e["frame_ids"]), -e["confidence"]))
            if not events:
                return {"tool": "get_event_history", "answer": "No correlated events exist yet in this video.", "records": [], "frame_ids": []}
            top = events[:5]
            lines = [f"- **{e['event_id']}**: {e['summary']} — {e['quality']} evidence ({e['confidence']:.0%}) {cite(e['frame_ids'])}" for e in top]
            fids = sorted({fid for e in top for fid in e["frame_ids"]})
            return {"tool": "get_event_history", "answer": "Events ranked by evidence quality:\n" + "\n".join(lines), "records": top, "frame_ids": fids}

        if has("alert", "alerts", "suspicious", "incident", "risk"):
            alerts = tools.get_alerts(self.conn, self.session_id, kind="alert", zone=zone)
            if alerts:
                lines = [f"- **{a['alert_id']} ({a['severity']})**: {a['headline']} — {a['rationale']} {cite(a['frame_ids'])}" for a in alerts]
                fids = sorted({fid for a in alerts for fid in a["frame_ids"]})
                return {"tool": "get_existing_alerts", "answer": f"Found {len(alerts)} security alert(s):\n" + "\n".join(lines), "records": alerts, "frame_ids": fids}

        if obj and has("how many", "repeated", "repeat", "often", "times", "visit"):
            events = tools.search_events(self.conn, self.session_id, object_type=obj, zone=zone)
            if not events:
                return {"tool": "get_event_history", "answer": f"No {obj} observations were recorded in this video.", "records": [], "frame_ids": []}
            fids = sorted({fid for e in events for fid in e["frame_ids"]})
            lines = [f"- **{e['event_id']}**: {e['summary']} {cite(e['frame_ids'])}" for e in events]
            note = " (matched by visible type/color only; physical identity unverified)" if obj != "person" else ""
            return {"tool": "get_event_history", "answer": f"Recorded {len(events)} {obj} event(s){note}:\n" + "\n".join(lines), "records": events, "frame_ids": fids}

        if has("what happened", "summar", "overview", "what objects", "which objects"):
            summary = tools.summarize_video_session(self.conn, self.session_id)
            events = tools.search_events(self.conn, self.session_id)
            lines = [f"- **{e['event_id']}**: {e['summary']} {cite(e['frame_ids'])}" for e in events[:10]]
            text = summary["sentence"] + ("\n\n" + "\n".join(lines) if lines else "")
            return {"tool": "get_activity_timeline", "answer": text, "records": events or frames_in_session[:10], "frame_ids": summary["frame_ids"]}

        # Hybrid semantic (FAISS) + SQL fallback for open-ended natural-language queries
        hits = tools.hybrid_search_frames(
            self.conn,
            self.session_id,
            question,
            vector_store=self.vector_store,
            object_type=obj,
            zone=zone,
            top_k=8,
        )
        if not hits:
            return {
                "tool": "search_frames",
                "answer": "The available video evidence does not establish an answer to that question.",
                "records": [],
                "frame_ids": [],
            }
        lines = [
            f"- **{f['frame_id']}** ({f['ts'][11:19]}, {pretty_zone(f['zone'])}): {f['description']}"
            + (f" [objects: {f['objects']}]" if f.get("objects") else "")
            for f in hits
        ]
        fids = [f["frame_id"] for f in hits]
        return {
            "tool": "search_frames",
            "answer": f"Retrieved {len(hits)} relevant frame(s) via hybrid semantic search:\n" + "\n".join(lines),
            "records": hits,
            "frame_ids": fids,
        }

    # --- Full Agentic Execution Loop -------------------------------------------

    def answer(self, question: str, *, persist_memory: bool = True) -> dict[str, Any]:
        """Run the Groq Security Analyst Agent (with tool calling + SQLite memory) or deterministic fallback."""
        q_clean = question.strip()
        if not q_clean:
            return {"answer": "Ask a security question about the analysed video.", "tool": "none", "mode": "idle", "records": [], "frame_ids": [], "tool_calls": [], "note": None}

        if persist_memory:
            tools.append_agent_memory(self.conn, self.session_id, "user", q_clean)

        # Ensure session actually has analysed frames before invoking LLM
        session_frames = tools.search_frames(self.conn, self.session_id)
        if not session_frames:
            ans = "No video uploaded or analysed yet. Upload and process a security video first."
            if persist_memory:
                tools.append_agent_memory(self.conn, self.session_id, "assistant", ans)
            return {
                "tool": "none",
                "answer": ans,
                "records": [],
                "frame_ids": [],
                "tool_calls": [],
                "mode": "Empty state (no analysed frames)",
                "note": None,
            }

        valid_session_frames = {f["frame_id"] for f in session_frames}

        # Fallback path when Groq API key is not configured
        if self.groq_client is None or not self.groq_client.api_key:
            fallback = self._deterministic_retrieval(q_clean)
            fallback["mode"] = "Hybrid FAISS + SQL retrieval (GROQ_API_KEY not configured)"
            fallback["tool_calls"] = [{"tool": fallback["tool"], "args": {"query": q_clean}}]
            fallback["note"] = "Configure GROQ_API_KEY in .env or Settings to enable full Groq Security Analyst reasoning."
            if persist_memory:
                tools.append_agent_memory(
                    self.conn, self.session_id, "assistant", fallback["answer"],
                    tool_calls=fallback["tool_calls"], cited_frames=fallback["frame_ids"],
                )
            return fallback

        # Build conversation context from persistent SQLite memory
        history_rows = tools.get_agent_memory(self.conn, self.session_id, limit=8)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for row in history_rows[:-1]:  # exclude the user turn we just appended
            if row["role"] in ("user", "assistant"):
                messages.append({"role": row["role"], "content": row["content"]})

        # Inject current session metadata summary
        vid_info = self.conn.execute(
            "SELECT label, zone FROM sessions WHERE session_id = ?",
            (self.session_id,),
        ).fetchone()
        session_label = vid_info["label"] if vid_info else self.session_id
        messages.append({
            "role": "user",
            "content": f"[Active video session: {session_label}, total_frames={len(session_frames)}]\nQuestion: {q_clean}",
        })

        executed_calls: list[dict[str, Any]] = []
        retrieved_frame_ids: set[str] = set()
        retrieved_records: list[dict[str, Any]] = []

        try:
            final_text = ""
            for _step in range(6):
                resp = self.groq_client.chat(messages, tools=AGENT_TOOLS_SCHEMA, temperature=0.1, max_tokens=1100)
                if not resp["tool_calls"]:
                    final_text = resp["content"]
                    break

                messages.append({
                    "role": "assistant",
                    "content": resp["content"] or None,
                    "tool_calls": resp["tool_calls"],
                })
                for tc in resp["tool_calls"]:
                    fn_name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    out = self.execute_tool(fn_name, args)
                    executed_calls.append({"tool": fn_name, "args": args})

                    # Collect grounded frame IDs and records from tool output
                    for key in ("frames", "events", "observations", "timeline", "alerts"):
                        for item in out.get(key) or []:
                            if isinstance(item, dict):
                                retrieved_records.append(item)
                                if item.get("frame_id"):
                                    retrieved_frame_ids.add(item["frame_id"])
                                for fid in item.get("frame_ids") or []:
                                    retrieved_frame_ids.add(fid)
                    if out.get("frame_id"):
                        retrieved_frame_ids.add(out["frame_id"])
                        retrieved_records.append(out)
                    if isinstance(out.get("alert"), dict):
                        for fid in out["alert"].get("frame_ids") or []:
                            retrieved_frame_ids.add(fid)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(out, default=str)[:12000],
                    })

            if not final_text:
                # Ask model for final synthesis without further tool calls
                resp = self.groq_client.chat(messages, temperature=0.1, max_tokens=1100)
                final_text = resp["content"]

            # Anti-hallucination check on cited frame IDs
            cited_in_text = set(re.findall(r"\b(?:frame_\d+|F-\d{4})\b", final_text))
            invented = cited_in_text - valid_session_frames
            if invented:
                fallback = self._deterministic_retrieval(q_clean)
                fallback["mode"] = f"Hybrid fallback (Groq cited unknown frames: {', '.join(sorted(invented))})"
                fallback["note"] = f"Groq response discarded because it cited non-existent frame IDs: {', '.join(sorted(invented))}."
                fallback["tool_calls"] = executed_calls
                if persist_memory:
                    tools.append_agent_memory(
                        self.conn, self.session_id, "assistant", fallback["answer"],
                        tool_calls=executed_calls, cited_frames=fallback["frame_ids"],
                    )
                return fallback

            used_fids = sorted((cited_in_text & valid_session_frames) or retrieved_frame_ids)
            tool_label = ", ".join(dict.fromkeys(c["tool"] for c in executed_calls)) or "direct"
            result = {
                "tool": tool_label,
                "answer": final_text,
                "records": retrieved_records[:40],
                "frame_ids": used_fids,
                "tool_calls": executed_calls,
                "mode": f"Groq Security Analyst ({self.groq_client.model})",
                "note": None,
            }
            if persist_memory:
                tools.append_agent_memory(
                    self.conn, self.session_id, "assistant", final_text,
                    tool_calls=executed_calls, cited_frames=used_fids,
                )
            return result
        except Exception as exc:
            log.warning("Groq Security Analyst failed (%s): %s", type(exc).__name__, exc)
            fallback = self._deterministic_retrieval(q_clean)
            fallback["mode"] = f"Hybrid FAISS + SQL fallback (Groq error: {type(exc).__name__})"
            fallback["note"] = f"Groq API call failed ({type(exc).__name__}: {str(exc)[:140]}). Showing verified retrieval evidence."
            fallback["tool_calls"] = executed_calls or [{"tool": fallback["tool"], "args": {"query": q_clean}}]
            if persist_memory:
                tools.append_agent_memory(
                    self.conn, self.session_id, "assistant", fallback["answer"],
                    tool_calls=fallback["tool_calls"], cited_frames=fallback["frame_ids"],
                )
            return fallback


def answer(
    conn: sqlite3.Connection,
    session_id: str,
    question: str,
    cfg: Config,
    *,
    vector_store=None,
    groq_client: GroqAgentClient | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint for single-turn or persistent-memory analyst queries."""
    agent = SecurityAnalystAgent(
        conn, session_id, cfg, vector_store=vector_store, groq_client=groq_client
    )
    return agent.answer(question)
