"""The eight redesigned real-data-first pages of SkySentinel."""
from __future__ import annotations

import json
import os
from datetime import datetime, time as clock_time
from html import escape
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import streamlit as st

from . import analyst, tools, ui
from .config import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    EMBEDDING_MODELS,
    GEMINI_MODELS,
    GROQ_MODELS,
    RULE_NAMES,
    Config,
    get_backend_url,
    get_data_dir,
    get_env,
    get_max_upload_bytes,
    get_max_upload_gb,
    validate_api_config,
)
from .correlation import fmt_duration, pretty_zone
from .db import query
from .embeddings import LocalEmbedder, embedding_model_status, load_embedding_model
from .llm import (
    GeminiVisionClient,
    GroqAgentClient,
    verify_gemini_connection,
    verify_groq_connection,
)
from .pipeline import acknowledge, rebuild, resolve_alert
from .uploads import cleanup_stale_uploads, ingest_stream_via_chunks
from .vector_store import FaissFrameStore
from .video import SAMPLING_PRESETS, process_video_session

EMPTY_VIDEO_MESSAGE = "No video uploaded. Upload a security video to begin analysis."


def secret(name: str, default: str | None = None) -> str | None:
    """Resolve runtime override in session_state, env var, or Streamlit secrets."""
    overrides = st.session_state.get("runtime_settings") or {}
    if overrides.get(name):
        return str(overrides[name]).strip()
    env_val = get_env(name)
    if env_val:
        return env_val
    try:
        val = st.secrets.get(name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    return default


def _flash(message: str) -> None:
    st.session_state.flash = message


def _ctx():
    return st.session_state.conn, st.session_state.get("session_id"), st.session_state.cfg


def _vector_store() -> FaissFrameStore:
    data_dir = st.session_state.get("data_dir") or get_data_dir()
    emb_model = secret("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return FaissFrameStore(Path(data_dir) / "faiss", LocalEmbedder(emb_model, st.session_state.conn))


def _empty_state(detail: str = "") -> None:
    st.markdown(
        f"<div class='sk-hero'>"
        f"<div class='sk-hero-title'>{escape(EMPTY_VIDEO_MESSAGE)}</div>"
        f"<div class='sk-hero-sub'>{escape(detail or 'Upload an MP4, MOV, AVI, or MKV security recording in the Video Upload section to extract frames with OpenCV, generate Gemini Vision descriptions, build local FAISS semantic embeddings, and query the Groq Security Analyst Agent.')}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _active_video_header(conn, sid: str) -> dict | None:
    row = conn.execute(
        """SELECT v.*, s.session_id, s.zone, s.label
           FROM sessions s
           LEFT JOIN videos v ON v.video_id = s.video_id
           WHERE s.session_id = ?""",
        (sid,),
    ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------- A. Dashboard

def dashboard() -> None:
    conn, sid, _ = _ctx()
    ui.header(
        "Security Operations Dashboard",
        "Real-data telemetry across uploaded security videos, Gemini Vision frames, events, and evidence-backed alerts.",
    )
    videos = tools.list_videos(conn)
    if not videos or not sid:
        return _empty_state()

    total_videos = len(videos)
    total_frames_all = query(conn, "SELECT COUNT(*) AS n FROM frames")[0]["n"]
    total_analyzed_all = query(conn, "SELECT COUNT(*) AS n FROM frames WHERE source LIKE 'model:%'")[0]["n"]
    total_objects_all = query(conn, "SELECT COUNT(*) AS n FROM detections")[0]["n"]
    total_events_all = query(conn, "SELECT COUNT(*) AS n FROM events")[0]["n"]
    total_alerts_all = query(conn, "SELECT COUNT(*) AS n FROM alerts WHERE kind = 'alert'")[0]["n"]
    open_alerts_all = query(conn, "SELECT COUNT(*) AS n FROM alerts WHERE kind = 'alert' AND status = 'open'")[0]["n"]

    ui.cards([
        ("Uploaded Videos", total_videos, "persisted on disk"),
        ("Frames Analysed", total_analyzed_all, f"of {total_frames_all} indexed"),
        ("Objects Detected", total_objects_all, "across analysed frames"),
        ("Events Identified", total_events_all, "multi-frame correlations"),
        ("Alerts Generated", total_alerts_all, f"{open_alerts_all} open requiring review"),
    ])

    active_info = _active_video_header(conn, sid)
    frames = tools.search_frames(conn, sid)
    events = tools.search_events(conn, sid)
    alerts = tools.get_alerts(conn, sid)
    jobs = tools.list_jobs(conn)

    if active_info and active_info.get("filename"):
        st.markdown(
            f"<div class='sk-panel'>"
            f"<b>Active Video:</b> {escape(active_info['filename'])} &nbsp;·&nbsp; "
            f"<b>Resolution:</b> {active_info.get('width') or '?'}×{active_info.get('height') or '?'} &nbsp;·&nbsp; "
            f"<b>Duration:</b> {active_info.get('duration_s') or 0:.1f}s &nbsp;·&nbsp; "
            f"<b>FPS:</b> {active_info.get('fps') or 0:.1f} &nbsp;·&nbsp; "
            f"<b>Zone:</b> {escape(pretty_zone(active_info.get('zone') or 'entrance'))}"
            f"</div>",
            unsafe_allow_html=True,
        )

    if frames:
        summary = tools.summarize_video_session(conn, sid)
        ui.html(
            f"<div class='sk-row'><div class='sk-label'>Active Video Summary · Computed from Stored Records</div>"
            f"{escape(summary['sentence'])}</div>"
        )

        det_rows = query(
            conn,
            "SELECT object_type, COUNT(*) AS n FROM detections WHERE session_id = ? GROUP BY object_type",
            (sid,),
        )
        counts = {r["object_type"]: r["n"] for r in det_rows}
        c1, c2 = st.columns(2, gap="large")
        with c1:
            if counts:
                ui.plotly_object_distribution(counts)
            else:
                st.info("No objects were detected in the analysed frames of this video.")
        with c2:
            ui.plotly_zone_activity(frames)

        if events:
            ui.plotly_timeline(events, alerts)
    else:
        st.info("This video has been uploaded and verified. Open **Video Upload** to run Gemini Vision frame analysis.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Recent Alerts")
        open_alerts = [a for a in alerts if a["status"] == "open"]
        if not alerts:
            st.info("No security alerts have been generated for the active video.")
        else:
            for a in (open_alerts or alerts)[:5]:
                ui.html(
                    f"<div class='sk-row {a['severity']}'>"
                    f"{ui.badge(a['severity'], a['severity'])}{ui.badge(a['status'], 'ok' if a['status'] != 'open' else 'neutral')}"
                    f"<b>{escape(a['headline'])}</b>"
                    f"<div class='sk-note'>{a['alert_id']} · {a['ts'][11:19]} · {escape(a['recommendation'])}</div>"
                    f"</div>"
                )
    with right:
        st.subheader("Processing Jobs & Activity")
        if jobs:
            st.dataframe(
                [
                    {
                        "Job": j["job_id"],
                        "Video": j["filename"],
                        "Status": j["status"],
                        "Frames": f"{j['processed_frames']}/{j['total_frames_to_process']}",
                        "API Calls": j["api_calls_count"],
                        "Cache Hits": j["cache_hits_count"],
                    }
                    for j in jobs[:8]
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No frame analysis jobs recorded yet.")


# ---------------------------------------------------------------- B. Video Upload

def video_upload() -> None:
    conn, sid, cfg = _ctx()
    data_dir = Path(st.session_state.get("data_dir") or get_data_dir())
    max_gb = get_max_upload_gb()
    max_bytes = get_max_upload_bytes()
    backend_url = get_backend_url()

    ui.header(
        "Video Upload & Analysis",
        f"Chunked disk-backed uploads up to {max_gb:.1f} GB (MP4, MOV, AVI, MKV) with OpenCV sampling and Gemini Vision.",
    )

    col_zone, col_start = st.columns(2)
    upload_zone = col_zone.selectbox("Camera Zone", cfg.zones, key="upload_zone")
    rec_time = col_start.time_input("Recording Start Time (local)", value=clock_time(0, 0))
    rec_date = datetime.now().date()
    recording_start = datetime.combine(rec_date, rec_time)

    st.subheader("1. Upload Real Security Video")
    ui.render_chunked_uploader(backend_url, upload_zone, max_gb)

    c_ref, c_note = st.columns([1, 3])
    if c_ref.button("Refresh Video Library", type="secondary"):
        videos = tools.list_videos(conn)
        if videos:
            st.session_state.pending_session = videos[0]["session_id"]
        st.rerun()
    c_note.caption(
        "Application-level chunked upload supports up to "
        f"{max_gb:.1f} GB directly to disk via FastAPI. Hosting infrastructure limits (e.g. reverse proxy timeouts or ephemeral cloud storage) depend on deployment environment."
    )

    with st.expander("Direct Streaming Uploader (fallback / small clips / local testing)"):
        direct_file = st.file_uploader(
            f"Upload video file (MP4, MOV, AVI, MKV up to {max_gb:.1f} GB)",
            type=[s.lstrip(".") for s in ALLOWED_VIDEO_EXTENSIONS],
            key="direct_video_uploader",
        )
        allow_dup = st.checkbox("Allow re-uploading identical video file (SHA-256)", value=False)
        if st.button("Upload & Verify Video", disabled=direct_file is None, type="primary"):
            try:
                res = ingest_stream_via_chunks(
                    conn,
                    data_dir,
                    filename=direct_file.name,
                    file_size_bytes=direct_file.size,
                    stream=direct_file,
                    mime_type=getattr(direct_file, "type", None) or "application/octet-stream",
                    zone=upload_zone,
                    allow_duplicate=allow_dup,
                    max_bytes=max_bytes,
                )
                if res.get("duplicate"):
                    st.warning(res["message"])
                else:
                    _flash(
                        f"Uploaded & verified {res['video']['filename']} "
                        f"({res['video']['width']}x{res['video']['height']}, {res['video']['duration_s']}s)."
                    )
                st.session_state.pending_session = res["session_id"]
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("2. Uploaded Video Library & Metadata")
    videos = tools.list_videos(conn)
    if not videos:
        st.info(EMPTY_VIDEO_MESSAGE)
        return

    st.dataframe(
        [
            {
                "Video ID": v["video_id"],
                "Filename": v["filename"],
                "Size": ui.format_bytes(v["file_size_bytes"]),
                "Duration": f"{v['duration_s'] or 0:.1f}s",
                "Resolution": f"{v['width'] or 0}x{v['height'] or 0}",
                "FPS": f"{v['fps'] or 0:.2f}",
                "Total Frames": v["total_frames"] or 0,
                "Upload Status": v["upload_status"],
                "Analysed": f"{v['analyzed_count'] or 0}/{v['frames_count'] or 0}",
            }
            for v in videos
        ],
        hide_index=True,
        width="stretch",
    )

    st.subheader("3. OpenCV Sampling & Gemini Vision Analysis")
    video_map = {v["session_id"]: v for v in videos if v.get("session_id")}
    selected_sid = st.selectbox(
        "Select uploaded video to analyse",
        list(video_map),
        index=list(video_map).index(sid) if sid in video_map else 0,
        format_func=lambda s: f"{video_map[s]['filename']} ({video_map[s]['duration_s']:.1f}s · {video_map[s]['video_id']})",
    )
    target = video_map[selected_sid]

    s1, s2, s3 = st.columns(3)
    preset_choice = s1.selectbox(
        "Frame Sampling Interval",
        [*SAMPLING_PRESETS.keys(), "Custom interval"],
        index=2,
    )
    if preset_choice == "Custom interval":
        interval_s = float(s2.number_input("Custom interval (seconds)", min_value=0.5, max_value=300.0, value=float(cfg.default_sampling_interval_s), step=0.5))
    else:
        interval_s = SAMPLING_PRESETS[preset_choice]
        s2.metric("Sampling Step", f"Every {interval_s:.0f}s")

    batch_size = int(s3.number_input("Batch Size (checkpoint interval)", min_value=1, max_value=25, value=int(cfg.batch_size)))

    c_cap, c_g, c_q = st.columns(3)
    limit_frames = c_cap.checkbox("Limit max frames for this run", value=False)
    max_frames = (
        int(c_cap.number_input("Max frames to extract", min_value=1, max_value=10000, value=60))
        if limit_frames
        else None
    )
    gemini_model = c_g.selectbox(
        "Gemini Vision Model",
        GEMINI_MODELS,
        index=GEMINI_MODELS.index(secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
        if secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) in GEMINI_MODELS
        else 0,
    )
    run_groq_layer2 = c_q.checkbox(
        "Run Groq Layer 2 contextual alert review",
        value=bool(secret("GROQ_API_KEY")),
        disabled=not bool(secret("GROQ_API_KEY")),
    )

    gemini_key = secret("GEMINI_API_KEY")
    if not gemini_key:
        st.warning("`GEMINI_API_KEY` is not set. Configure it in `.env` or **Settings** to analyse frames with Gemini Vision.")

    jobs_for_video = tools.list_jobs(conn, target["video_id"])
    failed_job = next((j for j in jobs_for_video if j["status"] == "failed"), None)

    b1, b2 = st.columns([2, 2])
    start_clicked = b1.button(
        "Analyse Video with Gemini Vision",
        type="primary",
        disabled=not bool(gemini_key),
    )
    resume_clicked = b2.button(
        f"Resume Failed Job ({failed_job['job_id']})" if failed_job else "No Failed Job to Resume",
        disabled=failed_job is None or not bool(gemini_key),
    )

    if start_clicked or resume_clicked:
        progress_bar = st.progress(0.0, "Initializing OpenCV extraction & Gemini Vision pipeline...")
        status_slot = st.empty()

        def _on_progress(done: int, total: int, msg: str) -> None:
            pct = min(1.0, done / max(1, total))
            progress_bar.progress(pct, msg)
            status_slot.caption(msg)

        try:
            g_client = GeminiVisionClient(api_key=gemini_key, model=gemini_model, conn=conn)
            q_client = (
                GroqAgentClient(api_key=secret("GROQ_API_KEY"), model=secret("GROQ_MODEL", DEFAULT_GROQ_MODEL), conn=conn)
                if run_groq_layer2 and secret("GROQ_API_KEY")
                else None
            )
            res = process_video_session(
                conn,
                video_id=target["video_id"],
                session_id=selected_sid,
                video_path=target["storage_path"],
                frames_dir=data_dir / "frames" / target["video_id"],
                zone=target.get("zone") or upload_zone,
                recording_start=recording_start,
                interval_s=interval_s,
                cfg=cfg,
                gemini_client=g_client,
                groq_client=q_client,
                vector_store=_vector_store(),
                batch_size=batch_size,
                max_frames=max_frames,
                resume_job_id=failed_job["job_id"] if resume_clicked and failed_job else None,
                progress_cb=_on_progress,
            )
            for w in res["warnings"]:
                st.warning(w)
            _flash(
                f"Analysed {res['processed_frames']}/{res['total_sampled']} frames "
                f"(API calls: {res['api_calls']}, cache hits: {res['cache_hits']})."
            )
            st.session_state.pending_session = selected_sid
            st.rerun()
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    if jobs_for_video:
        st.markdown("**Processing History for Selected Video**")
        st.dataframe(
            [
                {
                    "Job ID": j["job_id"],
                    "Status": j["status"],
                    "Interval (s)": j["sampling_interval_s"],
                    "Processed": f"{j['processed_frames']}/{j['total_frames_to_process']}",
                    "Failed": j["failed_frames"],
                    "Model": j["model_name"],
                    "API Calls": j["api_calls_count"],
                    "Cache Hits": j["cache_hits_count"],
                    "Started": j["started_at"],
                }
                for j in jobs_for_video
            ],
            hide_index=True,
            width="stretch",
        )


# ---------------------------------------------------------------- C. Frame Analysis

def frame_analysis() -> None:
    conn, sid, _ = _ctx()
    ui.header(
        "Frame-by-Frame Analysis",
        "Inspect extracted frames, Gemini Vision scene descriptions, object attributes, activities, and uncertainties.",
    )
    if not sid:
        return _empty_state()
    frames = tools.search_frames(conn, sid)
    if not frames:
        return _empty_state("No analysed frames found for the active video. Run Gemini Vision analysis on the Video Upload page.")

    total = len(frames)
    pos = min(max(st.session_state.get("frame_pos", 1), 1), total)
    st.session_state.frame_pos = pos

    def _step(delta: int) -> None:
        st.session_state.frame_pos = min(max(st.session_state.frame_pos + delta, 1), total)

    c1, c2, c3 = st.columns([1, 1, 5])
    c1.button("◀ Previous", on_click=_step, args=(-1,), width="stretch")
    c2.button("Next ▶", on_click=_step, args=(1,), width="stretch")
    if total > 1:
        c3.slider("Select Frame", 1, total, key="frame_pos", label_visibility="collapsed")

    frame = frames[st.session_state.frame_pos - 1]
    details = tools.get_frame_details(conn, sid, frame["frame_id"])

    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.frame_view(frame)
    with right:
        ui.html(
            f"<div class='sk-panel'>"
            f"<b>{escape(frame['frame_id'])}</b> &nbsp;·&nbsp; {escape(frame['ts'][:19].replace('T', ' '))} "
            f"(+{frame.get('offset_s', 0):.1f}s)<br>"
            f"Zone: <b>{escape(pretty_zone(frame['zone']))}</b><br><br>"
            f"{ui.source_badge(frame['source'])}"
            f"</div>"
        )
        st.markdown("**Gemini Vision Description**")
        st.write(frame["description"])

        if frame.get("environmental_conditions"):
            st.caption(f"Environment: {frame['environmental_conditions']}")

        st.markdown("**Detected Objects**")
        dets = details["detections"] if details else []
        if dets:
            for d in dets:
                attrs = d.get("attributes") or {}
                attr_str = ", ".join(f"{k}: {v}" for k, v in attrs.items())
                st.markdown(
                    f"- **{d['object_type']}** (`{d['confidence']:.0%}` confidence)"
                    + (f" — {attr_str}" if attr_str else "")
                )
        else:
            st.caption("No objects detected in this frame.")

        if frame.get("activities"):
            st.markdown("**Activities**")
            for act in frame["activities"]:
                st.markdown(f"- {act}")

        if frame.get("spatial_relationships_list"):
            st.markdown("**Spatial Relationships**")
            for rel in frame["spatial_relationships_list"]:
                st.markdown(f"- {rel}")

        if frame.get("potential_risks"):
            st.warning("Potential risks noted: " + "; ".join(frame["potential_risks"]))

        if frame.get("uncertainties"):
            st.info("Uncertainties noted: " + "; ".join(frame["uncertainties"]))

    if frame.get("raw_model_response"):
        with st.expander("Raw Gemini Vision JSON Response"):
            st.code(frame["raw_model_response"], language="json")


# ---------------------------------------------------------------- D. Event Timeline

def event_timeline() -> None:
    conn, sid, _ = _ctx()
    ui.header(
        "Contextual Event Timeline",
        "Correlated multi-frame observations grouped across time without fabricating unverified identity.",
    )
    if not sid:
        return _empty_state()
    frames = tools.search_frames(conn, sid)
    if not frames:
        return _empty_state("No analysed frames exist yet for this video.")

    events = tools.search_events(conn, sid)
    if not events:
        st.info("No objects were detected in the analysed frames, so no multi-frame events were correlated.")
        return

    c1, c2 = st.columns(2)
    kind = c1.selectbox("Filter by Object", ["All", *sorted({e["object_type"] for e in events})])
    zone = c2.selectbox("Filter by Zone", ["All", *sorted({e["zone"] for e in events})], format_func=pretty_zone)
    shown = [e for e in events if kind in ("All", e["object_type"]) and zone in ("All", e["zone"])]
    if not shown:
        st.info("No correlated events match the selected filters.")
        return

    st.caption(f"{sum(len(e['frame_ids']) for e in shown)} frame observations correlated into {len(shown)} event(s).")
    ui.plotly_timeline(shown, tools.get_alerts(conn, sid))

    for e in shown:
        visit = f" · visit {e['visit_no']}" if e["visit_no"] else ""
        title = (
            f"{e['event_id']} · {e['start_ts'][11:19]} → {e['end_ts'][11:19]} · "
            f"{e['label']} at {pretty_zone(e['zone'])}{visit} ({e['quality']} evidence)"
        )
        with st.expander(title):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Start", e["start_ts"][11:19])
            m2.metric("End", e["end_ts"][11:19])
            m3.metric("Duration", fmt_duration(e["duration_s"]))
            m4.metric("Supporting Frames", len(e["frame_ids"]))
            st.markdown(
                f"**Event Type:** {e['event_type'].replace('_', ' ')} &nbsp;·&nbsp; "
                f"**Association:** {e['association']} &nbsp;·&nbsp; "
                f"**Mean Confidence:** {e['confidence']:.0%}"
            )
            if (e["visit_no"] or 0) > 1:
                st.info("Possible repeat appearance based on visible type and colour only; physical vehicle identity is not verified.")
            ev_frames = tools.search_frames(conn, sid, frame_ids=e["frame_ids"])
            ui.frame_table(ev_frames)
            thumbs = [f for f in ev_frames if f.get("image_path") and Path(f["image_path"]).is_file()][:4]
            if thumbs:
                cols = st.columns(len(thumbs))
                for col, tf in zip(cols, thumbs):
                    col.image(tf["image_path"], caption=f"{tf['frame_id']} ({tf['ts'][11:19]})", width="stretch")


# ---------------------------------------------------------------- E. Security Alerts

def _alert_card(conn, sid: str, finding: dict) -> None:
    with st.container(border=True):
        tone = "neutral" if finding["kind"] == "suppressed" else finding["severity"]
        label = "suppressed" if finding["kind"] == "suppressed" else finding["severity"]
        state = (
            ui.badge(finding["status"], "ok" if finding["status"] in ("acknowledged", "resolved") else "neutral")
            if finding["kind"] == "alert"
            else ""
        )
        creator = ui.source_badge(finding.get("created_by") or finding["origin"])
        ui.html(
            f"{ui.badge(label, tone)}{state}{creator}"
            f"<br><b style='font-size:1.05rem'>{escape(finding['headline'])}</b>"
        )
        st.caption(
            f"{finding['alert_id']} · {finding['ts'][:19].replace('T', ' ')} · "
            f"{pretty_zone(finding['zone'])} · Rule: {RULE_NAMES.get(finding['rule'], finding['rule'])}"
        )
        why_label = {
            "alert": "Reasoning",
            "suppressed": "Why it was suppressed",
            "insight": "Contextual insight",
        }[finding["kind"]]
        st.markdown(f"**{why_label}:** {finding['rationale']}")
        if finding["kind"] != "suppressed":
            st.markdown(f"**Recommended action:** {finding['recommendation']}")
        if finding.get("resolution_notes"):
            st.success(f"Resolution notes: {finding['resolution_notes']}")

        conf_txt = f"{finding['confidence']:.0%} confidence · " if finding["confidence"] is not None else ""
        st.caption(f"{conf_txt}Evidence quality: {finding['quality']} · Frames: {analyst.cite(finding['frame_ids'])}")

        sup_frames = tools.search_frames(conn, sid, frame_ids=finding["frame_ids"])
        with st.expander(f"Evidence Frames ({len(sup_frames)})"):
            ui.frame_table(sup_frames)
            thumbs = [f for f in sup_frames if f.get("image_path") and Path(f["image_path"]).is_file()][:4]
            if thumbs:
                cols = st.columns(len(thumbs))
                for col, tf in zip(cols, thumbs):
                    col.image(tf["image_path"], caption=f"{tf['frame_id']} ({tf['ts'][11:19]})", width="stretch")

        if finding["kind"] == "alert" and finding["status"] != "resolved":
            b1, b2, b3 = st.columns([1, 2, 1])
            if finding["status"] == "open":
                b1.button(
                    "Acknowledge",
                    key=f"ack_{finding['alert_id']}",
                    on_click=acknowledge,
                    args=(conn, sid, finding["alert_id"]),
                )
            note = b2.text_input(
                "Resolution note",
                key=f"note_{finding['alert_id']}",
                placeholder="Optional note (e.g. Authorized delivery)",
                label_visibility="collapsed",
            )
            if b3.button("Mark Resolved", key=f"res_{finding['alert_id']}"):
                resolve_alert(conn, sid, finding["alert_id"], note)
                st.rerun()


def security_alerts() -> None:
    conn, sid, cfg = _ctx()
    ui.header(
        "Security Alerts",
        "Hybrid Layer 1 deterministic rules + Layer 2 Groq Security Analyst reasoning. Every alert is backed by real frame evidence.",
    )
    if not sid or not tools.search_frames(conn, sid):
        return _empty_state()

    findings = tools.get_alerts(conn, sid, kind=None)
    by_kind = {k: [f for f in findings if f["kind"] == k] for k in ("alert", "suppressed", "insight")}
    t_alerts, t_suppressed, t_insights = st.tabs([
        f"Active & Resolved Alerts ({len(by_kind['alert'])})",
        f"Suppressed Candidates ({len(by_kind['suppressed'])})",
        f"Insights ({len(by_kind['insight'])})",
    ])

    with t_alerts:
        sev = st.radio("Severity filter", ["All", "high", "medium", "low"], horizontal=True)
        shown = [f for f in by_kind["alert"] if sev in ("All", f["severity"])]
        if not shown:
            st.success("No alerts at this severity level.")
        for f in shown:
            _alert_card(conn, sid, f)

    with t_suppressed:
        st.caption("Near-miss candidates held back by confidence or duration thresholds, logged for auditability.")
        if not by_kind["suppressed"]:
            st.info("No suppressed candidates recorded.")
        for f in by_kind["suppressed"]:
            _alert_card(conn, sid, f)

    with t_insights:
        st.caption("Contextual patterns worth reviewing that do not trigger direct alerts.")
        if not by_kind["insight"]:
            st.info("No contextual insights recorded.")
        for f in by_kind["insight"]:
            _alert_card(conn, sid, f)


# ---------------------------------------------------------------- F. Ask Security Analyst

def ask_analyst() -> None:
    conn, sid, cfg = _ctx()
    ui.header(
        "Ask Security Analyst",
        "Groq-powered Security Analyst Agent with tool calling, FAISS semantic retrieval, and persistent SQLite memory.",
    )
    if not sid or not tools.search_frames(conn, sid):
        return _empty_state()

    groq_key = secret("GROQ_API_KEY")
    groq_model = secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if groq_key:
        st.caption(f"Agent Model: **Groq `{groq_model}`** · Embeddings: `{secret('EMBEDDING_MODEL', DEFAULT_EMBEDDING_MODEL)}`")
    else:
        st.warning("`GROQ_API_KEY` is not set. Running in deterministic hybrid FAISS + SQL retrieval fallback mode.")

    c_examples = st.columns(2)
    clicked_q = None
    for i, example in enumerate(analyst.EXAMPLES[:8]):
        if c_examples[i % 2].button(example, width="stretch"):
            clicked_q = example

    c_inp, c_clr = st.columns([5, 1])
    if c_clr.button("Clear Memory", help="Clear persistent SQLite analyst memory for this video"):
        tools.clear_agent_memory(conn, sid)
        st.rerun()

    user_q = st.chat_input("Ask a security question about this video...", max_chars=400) or clicked_q
    if user_q:
        q_client = GroqAgentClient(api_key=groq_key, model=groq_model, conn=conn) if groq_key else None
        agent = analyst.SecurityAnalystAgent(
            conn, sid, cfg, vector_store=_vector_store(), groq_client=q_client
        )
        with st.spinner("Security Analyst Agent is retrieving evidence and reasoning..."):
            res = agent.answer(user_q, persist_memory=True)
        st.session_state.last_agent_meta = {
            "mode": res["mode"],
            "tool": res["tool"],
            "note": res.get("note"),
            "tool_calls": res.get("tool_calls") or [],
        }

    history = tools.get_agent_memory(conn, sid, limit=24)
    # Pair user/assistant messages newest-first or chronological? Chat interfaces read best chronological
    for idx, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                tcalls = msg.get("tool_calls") or []
                fids = msg.get("cited_frames") or []
                if tcalls:
                    st.caption("Tools used: " + ", ".join(tc.get("tool", "") for tc in tcalls))
                if fids:
                    with st.expander(f"Supporting Frame Evidence ({len(fids)})", expanded=(idx >= len(history) - 2)):
                        ev_frames = tools.search_frames(conn, sid, frame_ids=fids)
                        ui.frame_table(ev_frames)
                        thumbs = [f for f in ev_frames if f.get("image_path") and Path(f["image_path"]).is_file()][:4]
                        if thumbs:
                            cols = st.columns(len(thumbs))
                            for col, tf in zip(cols, thumbs):
                                col.image(tf["image_path"], caption=f"{tf['frame_id']} ({tf['ts'][11:19]})", width="stretch")

    last_meta = st.session_state.get("last_agent_meta")
    if last_meta and last_meta.get("note"):
        st.info(last_meta["note"])


# ---------------------------------------------------------------- G. Search Explorer

def _csv(rows: list[dict]) -> str:
    safe = lambda v: f"'{v}" if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
    return pd.DataFrame([{k: safe(v) for k, v in row.items()} for row in rows]).to_csv(index=False)


def search_explorer() -> None:
    conn, sid, cfg = _ctx()
    ui.header(
        "Semantic & Structured Search Explorer",
        "Hybrid retrieval combining local Hugging Face FAISS embeddings with SQLite metadata and temporal filters.",
    )
    videos = tools.list_videos(conn)
    if not videos or not sid:
        return _empty_state()

    vid_sessions = {v["session_id"]: v["filename"] for v in videos if v.get("session_id")}
    selected_sid = st.selectbox(
        "Video Scope",
        list(vid_sessions),
        index=list(vid_sessions).index(sid) if sid in vid_sessions else 0,
        format_func=lambda s: f"{vid_sessions[s]} ({s})",
    )

    nl_query = st.text_input(
        "Natural-language semantic search",
        placeholder="e.g. Did any automobile enter the property? / Show observations involving people after dark / unattended bag",
        max_chars=250,
    )

    zones = [
        r["zone"]
        for r in query(conn, "SELECT DISTINCT zone FROM frames WHERE session_id = ? ORDER BY zone", (selected_sid,))
    ]
    c1, c2, c3, c4 = st.columns(4)
    obj_filter = c1.selectbox("Object", ["Any", "person", "vehicle", "car", "truck", "van", "animal", "bag", "backpack", "package"])
    zone_filter = c2.selectbox("Zone", ["Any", *zones], format_func=pretty_zone)
    event_filter = c3.selectbox(
        "Event Type",
        ["Any", "person_presence", "vehicle_visit", "unattended_object", "animal_sighting"],
        format_func=lambda v: v.replace("_", " "),
    )
    sev_filter = c4.selectbox("Alert Severity", ["Any", "high", "medium", "low"])

    t1, t2, t3 = st.columns([1, 1, 1])
    start_t = t1.time_input("From time", value=None)
    end_t = t2.time_input("To time", value=None)
    top_k = int(t3.slider("Max results", 5, 50, 15))

    pick = lambda v: None if v == "Any" else v
    results = tools.hybrid_search_frames(
        conn,
        selected_sid,
        nl_query.strip() or None,
        vector_store=_vector_store() if nl_query.strip() else None,
        object_type=pick(obj_filter),
        zone=pick(zone_filter),
        event_type=pick(event_filter),
        severity=pick(sev_filter),
        start=start_t.strftime("%H:%M") if start_t else None,
        end=end_t.strftime("%H:%M") if end_t else None,
        top_k=top_k,
    )

    st.markdown(f"**{len(results)}** matching frame(s)")
    if not results:
        st.info("No analysed frames match your search query and filters.")
        return

    ui.frame_table(results)
    st.download_button(
        "Export Matching Frames (CSV)",
        _csv([{k: v for k, v in f.items() if k not in ("image_path", "raw_model_response")} for f in results]),
        "skysentinel_search_results.csv",
        "text/csv",
    )
    chosen = st.selectbox("Inspect Frame Image & Details", [f["frame_id"] for f in results])
    ui.frame_view(next(f for f in results if f["frame_id"] == chosen))


# ---------------------------------------------------------------- H. Settings

def settings() -> None:
    conn, sid, cfg = _ctx()
    data_dir = Path(st.session_state.get("data_dir") or get_data_dir())
    ui.header(
        "Settings & System Health",
        "Verified API integrations, local Hugging Face embeddings, model selection, policy rules, and storage telemetry.",
    )

    st.subheader("1. Integration & Model Status")
    cfg_status = validate_api_config(
        gemini_key=secret("GEMINI_API_KEY"),
        groq_key=secret("GROQ_API_KEY"),
        gemini_model=secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        groq_model=secret("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        embedding_model=secret("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    emb_status = embedding_model_status(cfg_status["embedding_model"])

    col_g, col_q, col_e = st.columns(3)
    with col_g:
        with st.container(border=True):
            st.markdown("**Gemini Vision API**")
            st.caption(f"Model: `{cfg_status['gemini_model']}`")
            if not cfg_status["gemini_configured"]:
                st.error("Not configured (GEMINI_API_KEY missing)")
            else:
                verified_g = st.session_state.get("gemini_verified")
                if verified_g is True:
                    st.success(st.session_state.get("gemini_verify_msg", "Verified connected"))
                elif verified_g is False:
                    st.error(st.session_state.get("gemini_verify_msg", "Verification failed"))
                else:
                    st.info("Key present (not yet verified)")
                if st.button("Verify Gemini Connection", key="btn_verify_gemini"):
                    ok, msg = verify_gemini_connection(secret("GEMINI_API_KEY"), cfg_status["gemini_model"])
                    st.session_state.gemini_verified = ok
                    st.session_state.gemini_verify_msg = msg
                    st.rerun()

    with col_q:
        with st.container(border=True):
            st.markdown("**Groq Security Analyst API**")
            st.caption(f"Model: `{cfg_status['groq_model']}`")
            if not cfg_status["groq_configured"]:
                st.error("Not configured (GROQ_API_KEY missing)")
            else:
                verified_q = st.session_state.get("groq_verified")
                if verified_q is True:
                    st.success(st.session_state.get("groq_verify_msg", "Verified connected"))
                elif verified_q is False:
                    st.error(st.session_state.get("groq_verify_msg", "Verification failed"))
                else:
                    st.info("Key present (not yet verified)")
                if st.button("Verify Groq Connection", key="btn_verify_groq"):
                    ok, msg = verify_groq_connection(secret("GROQ_API_KEY"), cfg_status["groq_model"])
                    st.session_state.groq_verified = ok
                    st.session_state.groq_verify_msg = msg
                    st.rerun()

    with col_e:
        with st.container(border=True):
            st.markdown("**Local Hugging Face Embeddings**")
            st.caption(f"Model: `{emb_status['model_name']}`")
            if emb_status["loaded_in_memory"]:
                st.success("Loaded in memory & ready (local)")
            elif emb_status["cached_on_disk"]:
                st.info("Cached locally on disk (ready to load)")
            else:
                st.warning("Not yet downloaded locally")
            if st.button("Load / Warm Up Local Embeddings", key="btn_load_emb"):
                try:
                    with st.spinner("Loading SentenceTransformer model locally..."):
                        load_embedding_model(emb_status["model_name"])
                    st.success("Local embedding model loaded.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load embedding model: {exc}")

    st.subheader("2. Model & Upload Configuration")
    with st.form("runtime_models_form"):
        m1, m2, m3 = st.columns(3)
        sel_gemini = m1.selectbox(
            "Default Gemini Model",
            GEMINI_MODELS,
            index=GEMINI_MODELS.index(cfg_status["gemini_model"]) if cfg_status["gemini_model"] in GEMINI_MODELS else 0,
        )
        sel_groq = m2.selectbox(
            "Default Groq Model",
            GROQ_MODELS,
            index=GROQ_MODELS.index(cfg_status["groq_model"]) if cfg_status["groq_model"] in GROQ_MODELS else 0,
        )
        sel_emb = m3.selectbox(
            "Local Embedding Model",
            EMBEDDING_MODELS,
            index=EMBEDDING_MODELS.index(cfg_status["embedding_model"]) if cfg_status["embedding_model"] in EMBEDDING_MODELS else 0,
        )
        if st.form_submit_button("Apply Model Selection"):
            overrides = st.session_state.setdefault("runtime_settings", {})
            overrides["GEMINI_MODEL"] = sel_gemini
            overrides["GROQ_MODEL"] = sel_groq
            overrides["EMBEDDING_MODEL"] = sel_emb
            st.session_state.gemini_verified = None
            st.session_state.groq_verified = None
            _flash("Runtime model selection updated.")
            st.rerun()

    st.subheader("3. Security Site Policy & Rules")
    with st.form("policy_form"):
        zones_text = st.text_input("Monitored Zones (comma separated)", ", ".join(cfg.zones))
        z1, z2, z3 = st.columns(3)
        restricted = z1.multiselect("Restricted Zones", cfg.zones, cfg.restricted_zones)
        sensitive = z2.multiselect("Sensitive After-Hours Zones", cfg.zones, cfg.sensitive_zones)
        loiter_zones = z3.multiselect("Watched for Prolonged Presence", cfg.zones, cfg.loiter_zones)

        t1, t2, t3 = st.columns(3)
        after_start = t1.text_input("After-hours start (HH:MM)", cfg.after_hours_start)
        after_end = t2.text_input("After-hours end (HH:MM)", cfg.after_hours_end)
        min_conf = t3.slider("Minimum confidence threshold", 0.0, 1.0, cfg.min_confidence, 0.05)

        n1, n2, n3, n4 = st.columns(4)
        loiter_s = n1.number_input("Loiter threshold (s)", 10, 3600, cfg.loiter_seconds, 10)
        unatt_s = n2.number_input("Unattended object (s)", 10, 3600, cfg.unattended_seconds, 10)
        gap_s = n3.number_input("Event silence gap (s)", 10, 3600, cfg.max_gap_seconds, 10)
        samp_s = n4.number_input("Default sampling (s)", 0.5, 300.0, float(cfg.default_sampling_interval_s), 0.5)

        rules = st.multiselect("Active Alert Rules", list(RULE_NAMES), cfg.enabled_rules, format_func=RULE_NAMES.get)
        save_policy = st.form_submit_button("Save Policy & Re-evaluate", type="primary")

    if save_policy:
        zones = list(dict.fromkeys(z.strip().lower().replace(" ", "_") for z in zones_text.split(",") if z.strip()))
        new_cfg = Config(
            zones=zones,
            restricted_zones=[z for z in restricted if z in zones],
            sensitive_zones=[z for z in sensitive if z in zones],
            loiter_zones=[z for z in loiter_zones if z in zones],
            after_hours_start=after_start.strip(),
            after_hours_end=after_end.strip(),
            loiter_seconds=int(loiter_s),
            unattended_seconds=int(unatt_s),
            max_gap_seconds=int(gap_s),
            min_confidence=float(min_conf),
            default_sampling_interval_s=float(samp_s),
            enabled_rules=rules,
        )
        problems = new_cfg.validate()
        if problems:
            st.error("\n\n".join(problems))
        else:
            st.session_state.cfg = new_cfg
            vs = _vector_store()
            for row in query(conn, "SELECT session_id FROM sessions"):
                rebuild(conn, row["session_id"], new_cfg, vector_store=vs)
            _flash("Security policy saved and all sessions re-evaluated.")
            st.rerun()

    st.subheader("4. Storage, FAISS Vector Index & API Usage")
    storage = tools.get_storage_usage(data_dir)
    usage = tools.get_usage_summary(conn)
    ui.cards([
        ("Total Storage Used", ui.format_bytes(storage["total_bytes"]), f"Limit: {get_max_upload_gb():.1f} GB/video"),
        ("Videos & Frames", ui.format_bytes(storage["videos_bytes"] + storage["frames_bytes"]), "Persisted on disk"),
        ("FAISS Indexes", ui.format_bytes(storage["faiss_bytes"]), f"OpenCV ready: {'Yes' if find_spec('cv2') else 'No'}"),
        ("API Calls Logged", usage["total_calls"], f"{usage['total_tokens']} total tokens"),
    ])

    a1, a2 = st.columns(2)
    if a1.button("Rebuild All FAISS Vector Indexes"):
        vs = _vector_store()
        rebuilt = 0
        for row in query(conn, "SELECT session_id FROM sessions"):
            rebuilt += vs.rebuild_session_index(conn, row["session_id"])
        st.success(f"Rebuilt FAISS vector indexes for {rebuilt} analysed frame(s).")
    if a2.button("Clean Up Stale Temporary Upload Chunks"):
        removed = cleanup_stale_uploads(conn, data_dir, ttl_s=0)
        st.success(f"Cleaned {removed} temporary upload folder(s).")

    if usage["rows"]:
        st.markdown("**API & Cache Usage Breakdown**")
        st.dataframe(usage["rows"], hide_index=True, width="stretch")


PAGES = {
    "Dashboard": dashboard,
    "Video Upload": video_upload,
    "Frame Analysis": frame_analysis,
    "Event Timeline": event_timeline,
    "Security Alerts": security_alerts,
    "Ask Security Analyst": ask_analyst,
    "Search Explorer": search_explorer,
    "Settings": settings,
}
