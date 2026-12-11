# Architecture

## System Pipeline

![SkySentinel Architecture](images/pipeline.png)

```mermaid
flowchart LR
    U[Browser / Client] -->|5 MB Chunks via FastAPI| UP[src/uploads.py<br/>Disk Assembly + SHA-256]
    UP -->|OpenCV Integrity Check| VID[(Local Video Storage)]
    VID -->|OpenCV Sampling 1s/2s/5s/10s/Custom| FR[(Extracted Frame JPEGs)]
    FR -->|Batch + Cache Check| GV[Gemini Vision API<br/>google-genai SDK]
    GV -->|Validated JSON + Raw Response| DB[(SQLite Store)]
    DB -->|Frame Descriptions + Objects + Activities| EMB[Local Hugging Face<br/>all-MiniLM-L6-v2]
    EMB --> FAISS[(FAISS IndexFlatIP)]
    DB --> CORR[Contextual Event Correlation]
    CORR --> R1[Layer 1 Deterministic Rules]
    R1 --> DB
    CORR --> R2[Layer 2 Groq Alert Review]
    R2 -->|Evidence Validated| DB
    DB --> HYB[Hybrid Retrieval<br/>SQL + FAISS]
    FAISS --> HYB
    HYB --> AGENT[Groq Security Analyst Agent<br/>8 Tools + SQLite Memory]
    AGENT --> UI[Streamlit + Plotly Dashboard]
```

## Module Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit entrypoint; initializes persistent SQLite DB, starts embedded FastAPI server, opens in empty state when no videos exist |
| `src/config.py` | Environment variable loading, API config validation, site security policy (`Config`), allowed formats & limits |
| `src/db.py` | Idempotent SQLite schema (`videos`, `upload_sessions`, `processing_jobs`, `sessions`, `frames`, `detections`, `events`, `alerts`, `agent_memory`, `vision_cache`, `embedding_cache`, `usage_stats`) |
| `src/uploads.py` | Streaming 2 GB chunked upload lifecycle, extension/MIME/size checks, SHA-256 deduplication, interrupted recovery, temp cleanup |
| `src/backend.py` | FastAPI endpoints for chunked upload (`/api/uploads/...`), video listing, and background processing jobs |
| `src/video.py` | OpenCV metadata extraction, integrity verification, configurable frame sampling without arbitrary cap, batch Gemini analysis & checkpoint resume |
| `src/llm.py` | `GeminiVisionClient` (`google-genai`), `GroqAgentClient` (`groq`), JSON validation/repair, caching, throttling, exponential backoff retries, live connection checks |
| `src/embeddings.py` | Local Sentence Transformers embedding generator (`sentence-transformers/all-MiniLM-L6-v2` / `BAAI/bge-small-en-v1.5`) with SQLite vector cache |
| `src/vector_store.py` | Per-session FAISS `IndexFlatIP` (`IndexIDMap2`) linked to SQLite frame IDs; supports full index rebuild from SQLite |
| `src/correlation.py` | Multi-frame temporal grouping into events (`person_presence`, `vehicle_visit`, `unattended_object`, `animal_sighting`) |
| `src/rules.py` | Layer 1 deterministic rules (`loitering`, `restricted_zone`, `after_hours_person`, `unattended_object`, `repeated_presence`, `repeat_vehicle`) + suppressed candidate audit |
| `src/pipeline.py` | Transactional ingest/rebuild, Layer 2 Groq contextual alert evaluation with strict frame-ID validation, alert acknowledgement & resolution |
| `src/tools.py` | Parameterized SQLite queries, hybrid FAISS+SQL search (`hybrid_search_frames`), evidence-validated alert creation, storage & usage telemetry |
| `src/analyst.py` | `SecurityAnalystAgent` with Groq tool calling across 8 tools, persistent SQLite `agent_memory`, citation guard, and hybrid retrieval fallback |
| `src/ui.py` & `src/views.py` | Dark-mode Streamlit UI, Plotly charts, HTML5 5 MB chunked uploader component, and all 8 application pages |

## 2 GB Upload Architecture

1. The HTML5/JS uploader component inside **Video Upload** slices the selected video in the browser via `File.slice(start, end)` in 5 MB chunks.
2. Each chunk is sent directly to FastAPI (`PUT /api/uploads/{upload_id}/chunk/{chunk_index}`), bypassing Streamlit's Python process memory.
3. FastAPI streams each chunk directly to `<SKYSENTINEL_DATA_DIR>/uploads/tmp/{upload_id}/chunk_*.part`.
4. `GET /api/uploads/{upload_id}/status` reports missing chunks for interrupted-upload recovery.
5. On completion (`POST /api/uploads/{upload_id}/complete`), chunks are concatenated in 4 MB streaming buffers while computing SHA-256, checked for duplicates, validated via OpenCV (`extract_video_metadata`), and temp chunks are deleted.

## Hybrid Retrieval & Evidence Grounding

- **Hybrid RAG:** Queries combine local FAISS cosine similarity (`0.72` weight) with SQL metadata/temporal filtering and keyword overlap (`0.28` weight).
- **Evidence Guarantee:** Both deterministic rules and Groq Layer 2 / Agent alerts must pass `create_evidence_alert()`, which rejects any alert referencing non-existent `frame_id`s or `event_id`s.
- **Anti-Hallucination Guard:** Any Groq Analyst response citing frame IDs outside the active session's real database records is discarded and replaced with verified hybrid retrieval output.
