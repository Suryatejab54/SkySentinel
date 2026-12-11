"""SkySentinel entry point:  streamlit run app.py"""
import logging
import os
from pathlib import Path

import streamlit as st

from src import tools, ui
from src.backend import ensure_embedded_backend, get_db_path
from src.config import Config, get_data_dir, get_env
from src.db import connect
from src.views import PAGES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("skysentinel")


def init_app_state() -> None:
    """Initialize persistent SQLite connection and runtime state with zero demo seeding."""
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = get_db_path(data_dir)
    conn = connect(db_path)
    cfg = Config()

    videos = tools.list_videos(conn)
    first_sid = videos[0]["session_id"] if videos and videos[0].get("session_id") else None

    st.session_state.update(
        data_dir=data_dir,
        db_path=db_path,
        conn=conn,
        cfg=cfg,
        session_id=first_sid,
        runtime_settings=st.session_state.get("runtime_settings", {}),
    )
    if get_env("SKYSENTINEL_EMBEDDED_BACKEND", "1") != "0":
        try:
            ensure_embedded_backend()
        except Exception as exc:
            log.warning("Could not start embedded FastAPI backend: %s", exc)


st.set_page_config(page_title="SkySentinel · AI Security Analyst", page_icon="🛡️", layout="wide")
ui.apply_theme()

try:
    current_dir = get_data_dir()
    if (
        "conn" not in st.session_state
        or st.session_state.get("data_dir") != current_dir
        or not Path(st.session_state.get("db_path", "")).exists()
    ):
        init_app_state()
except Exception as error:
    log.exception("Startup failed")
    st.error(
        f"SkySentinel could not initialize storage in `{get_data_dir()}`: {error}. "
        "Set SKYSENTINEL_DATA_DIR to a writable folder and reload."
    )
    st.stop()

if "pending_session" in st.session_state:
    st.session_state.session_id = st.session_state.pop("pending_session")

with st.sidebar:
    st.markdown("## 🛡️ SkySentinel")
    st.caption("Real-Video AI Security Analyst")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()

    videos = tools.list_videos(st.session_state.conn)
    if videos:
        vid_options = {v["session_id"]: v for v in videos if v.get("session_id")}
        if st.session_state.get("session_id") not in vid_options and vid_options:
            st.session_state.session_id = next(iter(vid_options))
        if vid_options:
            st.selectbox(
                "Active Video",
                list(vid_options),
                format_func=lambda s: f"{vid_options[s]['filename']} ({vid_options[s]['analyzed_count'] or 0} frames)",
                key="session_id",
            )
        ui.html(ui.badge(f"{len(videos)} video(s)", "info") + ui.badge("real data", "ok"))
    else:
        st.session_state.session_id = None
        ui.html(ui.badge("empty state", "neutral") + ui.badge("no video", "warn"))

if message := st.session_state.pop("flash", None):
    st.success(message)

PAGES[page]()
