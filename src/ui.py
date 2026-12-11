"""Premium dark-mode UI system, Plotly visualizations, and 2 GB HTML5 chunked uploader."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from .correlation import pretty_zone

OBJECT_COLORS = {
    "person": "#fbbf24",
    "vehicle": "#38bdf8",
    "truck": "#38bdf8",
    "car": "#2dd4bf",
    "van": "#a78bfa",
    "bus": "#818cf8",
    "motorcycle": "#34d399",
    "bicycle": "#a3e635",
    "animal": "#94a3b8",
    "bag": "#f472b6",
    "backpack": "#f472b6",
    "package": "#fb923c",
    "box": "#fb923c",
    "suitcase": "#e879f9",
    "object": "#cbd5e1",
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container {
    padding-top: 2.1rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}
.sk-hero {
    background: linear-gradient(135deg, rgba(17, 27, 48, 0.96) 0%, rgba(12, 20, 38, 0.98) 100%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 16px;
    padding: 36px 32px;
    margin: 1rem 0 1.4rem 0;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.sk-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.45rem;
}
.sk-hero-sub {
    color: #94a3b8;
    font-size: 0.96rem;
    line-height: 1.55;
    max-width: 720px;
}
.sk-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.02em;
    margin-bottom: 0.2rem;
}
.sk-subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 1.35rem;
}
.sk-card {
    background: linear-gradient(180deg, #131f38 0%, #0f182c 100%);
    border: 1px solid #223357;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 0.75rem;
    min-height: 122px;
    box-shadow: 0 4px 18px rgba(2, 6, 23, 0.35);
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.sk-card:hover {
    border-color: #38bdf8;
    transform: translateY(-1px);
}
.sk-label {
    color: #94a3b8;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.sk-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.3;
    margin: 4px 0;
}
.sk-note {
    color: #94a3b8;
    font-size: 0.8rem;
}
.sk-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin-right: 6px;
    text-transform: uppercase;
    vertical-align: middle;
}
.sk-high {background: rgba(153, 27, 27, 0.75); color: #fecaca; border: 1px solid rgba(248, 113, 113, 0.4);}
.sk-medium {background: rgba(133, 77, 14, 0.75); color: #fde68a; border: 1px solid rgba(250, 204, 21, 0.4);}
.sk-low {background: rgba(30, 64, 175, 0.65); color: #bfdbfe; border: 1px solid rgba(96, 165, 250, 0.4);}
.sk-info {background: rgba(12, 74, 110, 0.75); color: #bae6fd; border: 1px solid rgba(56, 189, 248, 0.35);}
.sk-neutral {background: #1e293b; color: #cbd5e1; border: 1px solid #334155;}
.sk-ok {background: rgba(20, 83, 45, 0.75); color: #bbf7d0; border: 1px solid rgba(74, 222, 128, 0.35);}
.sk-warn {background: rgba(124, 45, 18, 0.75); color: #fed7aa; border: 1px solid rgba(251, 146, 60, 0.4);}
.sk-row {
    border-left: 3px solid #334155;
    background: #111b30;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 0.55rem;
    border-top: 1px solid #1e2d4d;
    border-right: 1px solid #1e2d4d;
    border-bottom: 1px solid #1e2d4d;
}
.sk-row.high {border-left-color: #ef4444;}
.sk-row.medium {border-left-color: #eab308;}
.sk-row.low {border-left-color: #38bdf8;}
.sk-panel {
    background: #111b30;
    border: 1px solid #1e2d4d;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 0.8rem;
}
[data-testid="stSidebar"] {
    background: #070c18;
    border-right: 1px solid #1a2540;
}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
"""


def apply_theme() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def header(title: str, subtitle: str) -> None:
    html(
        f"<div class='sk-title'>{escape(title)}</div>"
        f"<div class='sk-subtitle'>{escape(subtitle)}</div>"
    )


def cards(items: list[tuple[str, object, str]]) -> None:
    cols = st.columns(len(items))
    for column, (label, value, note) in zip(cols, items):
        column.markdown(
            f"<div class='sk-card'><div class='sk-label'>{escape(label)}</div>"
            f"<div class='sk-value'>{escape(str(value))}</div>"
            f"<div class='sk-note'>{escape(note)}</div></div>",
            unsafe_allow_html=True,
        )


def badge(text: str, tone: str = "neutral") -> str:
    return f"<span class='sk-badge sk-{tone}'>{escape(text)}</span>"


def source_badge(source: str) -> str:
    if source.startswith("model:"):
        return badge(f"Gemini Vision · {source[6:]}", "ok")
    if source == "groq_analyst":
        return badge("Groq Analyst", "info")
    if source == "rule_engine":
        return badge("Rule Engine", "neutral")
    return "".join(badge(s.replace("_", " "), "neutral") for s in source.split(", "))


def format_bytes(num_bytes: int | float) -> str:
    val = float(num_bytes or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024 or unit == "TB":
            return f"{val:.2f} {unit}" if unit in ("GB", "TB") else f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} B"


def frame_view(frame: dict) -> None:
    """Display the extracted frame image and key metadata."""
    image = frame.get("image_path")
    if image and Path(image).is_file():
        st.image(image, caption=f"{frame['frame_id']} · {frame['ts'][11:19]} · {frame['description']}", width="stretch")
    else:
        st.warning(
            f"Image file missing on disk for {frame['frame_id']} ({frame['ts'][11:19]}): "
            f"{frame['description']}"
        )


def frame_table(frames: list[dict]) -> None:
    if not frames:
        return
    rows = []
    for f in frames:
        row = {
            "Frame ID": f["frame_id"],
            "Timestamp": f["ts"][11:19] if len(f["ts"]) >= 19 else f["ts"],
            "Offset (s)": round(float(f.get("offset_s") or 0.0), 1),
            "Zone": pretty_zone(f["zone"]),
            "Description": f["description"],
            "Objects": f.get("objects") or "none",
            "Source": f["source"],
        }
        if f.get("hybrid_score") is not None:
            row["Relevance"] = f"{f['hybrid_score']:.3f}"
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")


def plotly_timeline(events: list[dict], alerts: list[dict]) -> None:
    """Interactive Plotly timeline of correlated multi-frame events and security alerts."""
    if not events:
        return
    df = pd.DataFrame([
        {
            "Start": e["start_ts"],
            "End": e["end_ts"],
            "Zone": pretty_zone(e["zone"]).title(),
            "Object": e["object_type"],
            "Event": f"{e['event_id']}: {e['label']}",
            "Summary": e["summary"],
            "Frames": len(e["frame_ids"]),
            "Quality": e["quality"],
            "Confidence": f"{e['confidence']:.0%}",
            "MarkerSize": max(14, min(38, 10 + len(e["frame_ids"]) * 4)),
        }
        for e in events
    ])
    fig = px.scatter(
        df,
        x="Start",
        y="Zone",
        color="Object",
        size="MarkerSize",
        color_discrete_map=OBJECT_COLORS,
        hover_data={"Event": True, "Summary": True, "Frames": True, "Quality": True, "Confidence": True, "MarkerSize": False},
        title="Event & Alert Timeline",
    )
    for alert in alerts:
        if alert.get("kind") != "alert":
            continue
        fig.add_vline(x=alert["ts"], line_dash="dash", line_color="#f87171", line_width=1.6)
        fig.add_annotation(
            x=alert["ts"],
            y=1.04,
            yref="paper",
            text=f"{alert['alert_id']} ({alert['severity']})",
            showarrow=False,
            font=dict(color="#fecaca", size=11),
            bgcolor="rgba(127, 29, 29, 0.85)",
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17,27,48,0.0)",
        plot_bgcolor="rgba(17,27,48,0.65)",
        height=310,
        margin=dict(l=15, r=15, t=42, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title=None,
        yaxis_title=None,
    )
    st.plotly_chart(fig, width="stretch")


def plotly_object_distribution(object_counts: dict[str, int]) -> None:
    """Plotly horizontal bar chart of actual observed objects across frames."""
    if not object_counts:
        return
    items = sorted(object_counts.items(), key=lambda x: x[1])
    labels = [k.replace("_", " ").title() for k, _ in items]
    values = [v for _, v in items]
    colors = [OBJECT_COLORS.get(k, "#38bdf8") for k, _ in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=values,
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Detected Objects Across Analysed Frames",
        template="plotly_dark",
        paper_bgcolor="rgba(17,27,48,0.0)",
        plot_bgcolor="rgba(17,27,48,0.65)",
        height=270,
        margin=dict(l=15, r=15, t=42, b=15),
        xaxis_title="Observations",
        yaxis_title=None,
    )
    st.plotly_chart(fig, width="stretch")


def plotly_zone_activity(frames: list[dict]) -> None:
    """Plotly stacked breakdown of frames with vs without detections by zone."""
    if not frames:
        return
    df = pd.DataFrame([
        {
            "Zone": pretty_zone(f["zone"]).title(),
            "Status": "With Objects" if f.get("objects") else "Clear / No Objects",
        }
        for f in frames
    ])
    grouped = df.groupby(["Zone", "Status"]).size().reset_index(name="Frames")
    fig = px.bar(
        grouped,
        x="Zone",
        y="Frames",
        color="Status",
        barmode="stack",
        color_discrete_map={"With Objects": "#38bdf8", "Clear / No Objects": "#334155"},
        title="Frame Observations by Zone",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17,27,48,0.0)",
        plot_bgcolor="rgba(17,27,48,0.65)",
        height=270,
        margin=dict(l=15, r=15, t=42, b=15),
        xaxis_title=None,
        yaxis_title="Frames",
    )
    st.plotly_chart(fig, width="stretch")


def render_chunked_uploader(backend_url: str, zone: str, max_upload_gb: float) -> None:
    """Render an HTML5/JS chunked uploader that streams up to 2 GB directly to FastAPI in 5 MB slices."""
    payload = {
        "backendUrl": backend_url.rstrip("/"),
        "zone": zone,
        "maxBytes": int(max_upload_gb * 1024 * 1024 * 1024),
        "maxGb": max_upload_gb,
        "chunkSize": 5 * 1024 * 1024,
    }
    html_code = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  body {{
    margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    background: transparent; color: #f1f5f9;
  }}
  .box {{
    border: 1.5px dashed #38bdf8;
    border-radius: 14px;
    background: linear-gradient(180deg, #111b30 0%, #0b1324 100%);
    padding: 20px 22px;
  }}
  .row {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
  .title {{ font-size: 15px; font-weight: 600; color: #f8fafc; margin-bottom: 4px; }}
  .sub {{ font-size: 12.5px; color: #94a3b8; margin-bottom: 14px; }}
  input[type=file] {{
    color: #cbd5e1; font-size: 13px;
    background: #0f172a; padding: 8px 10px; border-radius: 8px; border: 1px solid #334155;
  }}
  button {{
    background: #0284c7; color: #fff; border: none; border-radius: 8px;
    padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  button.secondary {{ background: #1e293b; border: 1px solid #334155; }}
  .bar-wrap {{
    margin-top: 14px; width: 100%; height: 10px;
    background: #1e293b; border-radius: 999px; overflow: hidden;
  }}
  .bar {{
    height: 100%; width: 0%;
    background: linear-gradient(90deg, #38bdf8, #2dd4bf);
    transition: width 0.2s ease;
  }}
  .status {{ margin-top: 9px; font-size: 12.5px; color: #cbd5e1; min-height: 18px; }}
  .ok {{ color: #4ade80; }}
  .err {{ color: #f87171; }}
</style>
</head>
<body>
<div class="box">
  <div class="title">Chunked Video Uploader (up to {max_upload_gb:.1f} GB · MP4, MOV, AVI, MKV)</div>
  <div class="sub">Streams 5 MB chunks directly to disk via FastAPI without buffering the video in browser/Streamlit RAM.</div>
  <div class="row">
    <input type="file" id="fileInput" accept=".mp4,.mov,.avi,.mkv,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska" />
    <button id="uploadBtn">Start Chunked Upload</button>
    <button id="pauseBtn" class="secondary" disabled>Pause</button>
  </div>
  <div class="bar-wrap"><div class="bar" id="bar"></div></div>
  <div class="status" id="status">Select a security video file to upload.</div>
</div>
<script>
const CFG = {json.dumps(payload)};
let paused = false;
let currentUploadId = null;

const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const pauseBtn = document.getElementById('pauseBtn');
const bar = document.getElementById('bar');
const statusEl = document.getElementById('status');

function setStatus(msg, cls='') {{
  statusEl.className = 'status ' + cls;
  statusEl.textContent = msg;
}}

pauseBtn.onclick = () => {{
  paused = !paused;
  pauseBtn.textContent = paused ? 'Resume' : 'Pause';
  if (!paused) startUpload(true);
}};

uploadBtn.onclick = () => startUpload(false);

async function startUpload(resuming) {{
  const file = fileInput.files[0];
  if (!file) {{ setStatus('Please select a video file first.', 'err'); return; }}
  if (file.size > CFG.maxBytes) {{
    setStatus(`File exceeds limit (${{CFG.maxGb}} GB).`, 'err');
    return;
  }}

  uploadBtn.disabled = true;
  pauseBtn.disabled = false;
  const totalChunks = Math.max(1, Math.ceil(file.size / CFG.chunkSize));

  try {{
    if (!resuming || !currentUploadId) {{
      setStatus('Initializing chunked upload session...');
      const initResp = await fetch(`${{CFG.backendUrl}}/api/uploads/init`, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          filename: file.name,
          file_size_bytes: file.size,
          mime_type: file.type || 'application/octet-stream',
          zone: CFG.zone,
          chunk_size: CFG.chunkSize
        }})
      }});
      const initData = await initResp.json();
      if (!initResp.ok) throw new Error(initData.detail || 'Upload initialization failed');
      currentUploadId = initData.upload_id;
    }}

    const stResp = await fetch(`${{CFG.backendUrl}}/api/uploads/${{currentUploadId}}/status`);
    const stData = await stResp.json();
    const missing = stData.missing_chunks || [];
    let uploadedCount = totalChunks - missing.length;
    const t0 = performance.now();

    for (const idx of missing) {{
      if (paused) {{
        setStatus(`Paused at chunk ${{uploadedCount}}/${{totalChunks}}. Click Resume to continue.`);
        return;
      }}
      const start = idx * CFG.chunkSize;
      const end = Math.min(file.size, start + CFG.chunkSize);
      const blob = file.slice(start, end);

      let attempt = 0;
      while (true) {{
        try {{
          const putResp = await fetch(`${{CFG.backendUrl}}/api/uploads/${{currentUploadId}}/chunk/${{idx}}`, {{
            method: 'PUT',
            body: blob
          }});
          if (!putResp.ok) {{
            const errJson = await putResp.json().catch(() => ({{}}));
            throw new Error(errJson.detail || `Chunk ${{idx}} failed`);
          }}
          break;
        }} catch (err) {{
          attempt++;
          if (attempt >= 3) throw err;
          await new Promise(r => setTimeout(r, 800 * attempt));
        }}
      }}
      uploadedCount++;
      const pct = Math.min(100, (uploadedCount / totalChunks) * 100);
      bar.style.width = pct.toFixed(1) + '%';
      const elapsedS = Math.max(0.1, (performance.now() - t0) / 1000);
      const mbps = ((uploadedCount * CFG.chunkSize) / (1024 * 1024)) / elapsedS;
      setStatus(`Uploading chunk ${{uploadedCount}}/${{totalChunks}} (${{pct.toFixed(1)}}%) · ~${{mbps.toFixed(1)}} MB/s`);
    }}

    setStatus('Validating video integrity & computing SHA-256...');
    const doneResp = await fetch(`${{CFG.backendUrl}}/api/uploads/${{currentUploadId}}/complete`, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ allow_duplicate: false }})
    }});
    const doneData = await doneResp.json();
    if (!doneResp.ok) throw new Error(doneData.detail || 'Upload verification failed');

    bar.style.width = '100%';
    pauseBtn.disabled = true;
    uploadBtn.disabled = false;
    currentUploadId = null;
    if (doneData.duplicate) {{
      setStatus(`Duplicate video detected (${{doneData.video.filename}}). Click "Refresh Video Library" below.`, 'ok');
    }} else {{
      setStatus(`Upload complete & verified: ${{doneData.video.filename}} (${{doneData.video.width}}x${{doneData.video.height}}, ${{doneData.video.duration_s}}s). Click "Refresh Video Library" below.`, 'ok');
    }}
  }} catch (err) {{
    setStatus('Error: ' + err.message, 'err');
    uploadBtn.disabled = false;
    pauseBtn.disabled = true;
  }}
}}
</script>
</body>
</html>
"""
    components.html(html_code, height=215)
