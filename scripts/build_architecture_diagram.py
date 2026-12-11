"""Generate crisp high-resolution architecture diagram at docs/images/pipeline.png."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "docs" / "images" / "pipeline.png"


def _font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_box(draw, xy, title, lines, border="#38bdf8", fill="#111b30", title_color="#f8fafc"):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=14, fill=fill, outline=border, width=3)
    f_title = _font(20, bold=True)
    f_body = _font(15, bold=False)
    draw.text((x1 + 16, y1 + 14), title, font=f_title, fill=title_color)
    y = y1 + 46
    for line in lines:
        draw.text((x1 + 16, y), line, font=f_body, fill="#cbd5e1")
        y += 22


def draw_arrow(draw, start, end, color="#64748b"):
    draw.line([start, end], fill=color, width=3)
    ex, ey = end
    sx, sy = start
    if abs(ex - sx) >= abs(ey - sy):
        direction = 1 if ex > sx else -1
        draw.polygon([(ex, ey), (ex - 11 * direction, ey - 6), (ex - 11 * direction, ey + 6)], fill=color)
    else:
        direction = 1 if ey > sy else -1
        draw.polygon([(ex, ey), (ex - 6, ey - 11 * direction), (ex + 6, ey - 11 * direction)], fill=color)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1500, 820
    img = Image.new("RGB", (w, h), "#090f1e")
    draw = ImageDraw.Draw(img)

    f_hdr = _font(30, bold=True)
    f_sub = _font(17)
    draw.text((40, 28), "SkySentinel v2.0 — Real-Video AI Security Analyst Architecture", font=f_hdr, fill="#f8fafc")
    draw.text((40, 68), "End-to-end 2 GB chunked ingest, OpenCV sampling, Gemini Vision, local HF+FAISS RAG, and Groq Tool-Calling Agent", font=f_sub, fill="#94a3b8")

    # Row 1: Ingest -> Video -> Vision -> Storage
    draw_box(draw, (40, 125, 340, 280), "1. 2 GB Chunked Upload",
             ["FastAPI + HTML5 5 MB slicer", "MP4 / MOV / AVI / MKV", "Streaming SHA-256 dedupe", "Resume & temp cleanup"], border="#38bdf8")
    draw_box(draw, (390, 125, 690, 280), "2. OpenCV Sampling",
             ["Metadata & integrity check", "1s / 2s / 5s / 10s / custom", "Saves real frame JPEGs", "Batch checkpoint & resume"], border="#2dd4bf")
    draw_box(draw, (740, 125, 1080, 280), "3. Gemini Vision API",
             ["Official google-genai SDK", "Structured JSON observations", "Objects, activities, risks,", "uncertainties + SQLite cache"], border="#a78bfa")
    draw_box(draw, (1130, 125, 1460, 280), "4. Local HF + FAISS",
             ["all-MiniLM-L6-v2 (384-d)", "Zero paid embedding API", "IndexFlatIP + IDMap2", "Rebuildable from SQLite"], border="#fbbf24")

    draw_arrow(draw, (340, 202), (390, 202), "#38bdf8")
    draw_arrow(draw, (690, 202), (740, 202), "#2dd4bf")
    draw_arrow(draw, (1080, 202), (1130, 202), "#a78bfa")

    # Row 2: Persistence & Reasoning
    draw_box(draw, (40, 355, 470, 535), "5. Persistent SQLite Store",
             ["videos, upload_sessions, processing_jobs", "frames, detections, events, alerts", "vision_cache, embedding_cache", "agent_memory & usage_stats"], border="#64748b")
    draw_box(draw, (520, 355, 970, 535), "6. Correlation & Hybrid Alerts",
             ["Multi-frame event grouping (no fake ID)", "Layer 1: Deterministic security rules", "Layer 2: Groq contextual review", "Suppressed audit log + frame checks"], border="#ef4444")
    draw_box(draw, (1020, 355, 1460, 535), "7. Groq Security Analyst Agent",
             ["Official groq SDK (tool_choice=auto)", "8 tools + Hybrid FAISS/SQL RAG", "Anti-hallucination frame citation guard", "Persistent memory + graceful fallback"], border="#4ade80")

    draw_arrow(draw, (910, 280), (260, 355), "#a78bfa")
    draw_arrow(draw, (1295, 280), (1240, 355), "#fbbf24")
    draw_arrow(draw, (470, 445), (520, 445), "#64748b")
    draw_arrow(draw, (970, 445), (1020, 445), "#ef4444")

    # Row 3: Streamlit Frontend
    draw_box(draw, (40, 600, 1460, 775), "8. Redesigned Real-Data-First Streamlit + Plotly Dashboard",
             [
                 "Dashboard (Empty State until real upload)  |  Video Upload (2 GB Chunked + Resume)  |  Frame Analysis (Actual JPEGs + JSON)",
                 "Event Timeline (Plotly)  |  Security Alerts (Acknowledge & Resolve)  |  Ask Security Analyst (Groq + Evidence)",
                 "Search Explorer (Natural-Language Semantic + SQL Filters + CSV)  |  Settings (Verified API Health, Policy, Storage)",
             ], border="#38bdf8", fill="#0f172a")

    draw_arrow(draw, (260, 535), (260, 600), "#38bdf8")
    draw_arrow(draw, (745, 535), (745, 600), "#38bdf8")
    draw_arrow(draw, (1240, 535), (1240, 600), "#38bdf8")

    img.save(OUT, format="PNG")
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
