# AI Tool Usage Log

## Upgrade Summary (SkySentinel v1 -> v2 Real-Video AI Security Analyst)

1. **Codebase Inspection & Audit:** Audited the existing prototype (`app.py`, `src/scenario.py`, `src/views.py`, `src/video.py`, `src/llm.py`, `src/analyst.py`) and identified all synthetic demo patrols, hardcoded drone telemetry, and 100 MB / 60-frame limits.
2. **Real-Data Refactoring:**
   - Removed `src/scenario.py` and `scripts/seed_demo.py` so the application opens in a clean empty state with zero fabricated detections or alerts.
   - Added FastAPI chunked/resumable upload backend (`src/backend.py`, `src/uploads.py`) supporting up to 2 GB MP4/MOV/AVI/MKV uploads without RAM buffering.
   - Upgraded `src/video.py` and `src/llm.py` to use `google-genai` for Gemini Vision structured JSON analysis with batch checkpoints, job resume, retries, throttling, and SHA-256 response caching.
   - Implemented local Hugging Face Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) + FAISS (`IndexFlatIP` / `IndexIDMap2`) in `src/embeddings.py` and `src/vector_store.py`.
   - Built `SecurityAnalystAgent` in `src/analyst.py` using Groq tool calling across 8 tools, hybrid RAG, SQLite `agent_memory`, and anti-hallucination frame-citation guards.
   - Upgraded `src/rules.py` and `src/pipeline.py` to remove drone battery telemetry and implement Layer 1 deterministic rules + Layer 2 Groq contextual review with strict evidence validation.
   - Redesigned all 8 Streamlit pages (`src/ui.py`, `src/views.py`, `app.py`) with Plotly charts and live API verification controls.
3. **Verification:** Ran `pytest -v` (37/37 passing), `python scripts/evaluate.py` (real local FAISS + Hugging Face semantic retrieval Recall@3 = 1.000, Precision@3 = 0.533), and rebuilt `docs/SkySentinel_Report.pdf`.
