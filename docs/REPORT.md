# SkySentinel: Real-Video AI Security Analyst

*Project report for the FlytBase Agentic AI Engineer assignment*

## 1. Summary

SkySentinel v2.0 is a real-data-first AI video security analysis application. Instead of relying on preloaded synthetic demo patrols or fabricated drone telemetry, the application starts in a clean empty state and analyzes real uploaded security videos (MP4, MOV, AVI, MKV up to 2 GB).

The end-to-end system combines chunked disk-backed uploads via **FastAPI**, frame extraction and video integrity verification via **OpenCV**, visual scene understanding via **Gemini Vision** (`google-genai`), free local semantic embeddings via **Hugging Face Sentence Transformers + FAISS**, contextual multi-frame event correlation, a two-layer **hybrid deterministic + Groq LLM** alert engine, and a **Groq-powered Security Analyst Agent** equipped with 8 retrieval/escalation tools and persistent **SQLite** memory.

![SkySentinel Architecture](images/pipeline.png)

## 2. Core Design & Technology Choices

| Component | Technology | Why It Was Chosen |
|---|---|---|
| Frontend | Streamlit + Plotly | Rapid, interactive security operations UI with responsive charts and clean dark-mode ergonomics |
| 2 GB Upload & Jobs | FastAPI + HTML5 5 MB Chunked Slicer | Bypasses Streamlit RAM buffering by streaming 5 MB chunks directly to disk with pause/resume and SHA-256 dedupe |
| Video Processing | OpenCV (`opencv-python-headless`) | Reliable container decoding, metadata extraction (FPS, resolution, duration), and timestamp-preserving frame sampling |
| Vision Model | Gemini Vision (`google-genai`, `gemini-2.5-flash`) | Structured JSON extraction of objects, attributes, activities, spatial relations, risks, and uncertainties |
| Local Embeddings | `sentence-transformers/all-MiniLM-L6-v2` + FAISS | Zero-cost local 384-d semantic search (`IndexFlatIP` + `IndexIDMap2`), cached in SQLite and rebuildable from SQLite |
| Reasoning Agent | Groq (`groq`, `llama-3.3-70b-versatile`) | Low-latency tool-calling agent for multi-step evidence retrieval, contextual alert review, and grounded Q&A |
| Persistence | SQLite (WAL mode) | Zero-server transactional storage for videos, frames, detections, events, alerts, caches, usage stats, and agent memory |

## 3. Pipeline & Key Mechanisms

### 3.1 Real Video Upload (Up to 2 GB)
Uploads are handled by `src/uploads.py` and `src/backend.py`. The browser slices files into 5 MB chunks and streams them directly to disk (`PUT /api/uploads/{upload_id}/chunk/{chunk_index}`). On completion, chunks are concatenated in 4 MB buffers while computing SHA-256 for duplicate detection, validated by OpenCV (`extract_video_metadata`), and cleaned of temporary files. Note: application-level 2 GB support is implemented and verified on chunked streams; production deployment limits depend on the hosting infrastructure's disk and proxy configuration.

### 3.2 OpenCV Sampling & Batch Checkpointing
`src/video.py` extracts frames at configurable intervals (1s, 2s, 5s, 10s, or custom) with no arbitrary permanent frame cap. Frames are analyzed in batches with Gemini Vision; each successfully analyzed frame is checkpointed to SQLite immediately (`upsert_frame_checkpoint`) and cached by image SHA-256 (`vision_cache`). Failed jobs can resume from the last checkpoint without re-analyzing completed frames.

### 3.3 Gemini Vision Structured Frame Understanding
Every sampled frame image is sent to `GeminiVisionClient.analyze_frame()` requesting factual descriptions, visible objects (people, vehicles, animals, bags/packages), attributes (color, visible type, state, position), activities, spatial relationships, environmental conditions, potential risks, and uncertainties. The prompt explicitly prohibits inventing vehicle makes, personal identities, or criminal intent, and raw model responses are persisted alongside parsed JSON.

### 3.4 Local Hugging Face Embeddings & Hybrid RAG
`src/embeddings.py` and `src/vector_store.py` compose rich frame documents (description + objects + activities + zone + event summaries), compute L2-normalized 384-d vectors locally using `sentence-transformers/all-MiniLM-L6-v2`, cache vectors in SQLite `embedding_cache`, and index them in per-session FAISS `IndexFlatIP` (`IndexIDMap2`) files. `hybrid_search_frames()` combines FAISS cosine similarity (`0.72` weight) with SQLite metadata/temporal filters and keyword overlap (`0.28` weight).

### 3.5 Contextual Event Correlation & Hybrid Alerts
`src/correlation.py` groups consecutive detections by object type, zone, temporal proximity (`max_gap_seconds`), non-conflicting color/track ID, and exit state into `person_presence`, `vehicle_visit`, `unattended_object`, and `animal_sighting` events without claiming unverified physical identity across separate visits.

The hybrid alert engine combines:
- **Layer 1 (`src/rules.py`):** Deterministic rules (`loitering`, `restricted_zone`, `after_hours_person`, `unattended_object`, `repeated_presence`, `repeat_vehicle`) plus an auditable log of suppressed near-miss candidates.
- **Layer 2 (`src/pipeline.py`):** Groq Security Analyst contextual evaluation of correlated events and frame uncertainties. Every alert (rule-based or LLM-proposed) must pass `create_evidence_alert()`, which rejects any proposal lacking valid existing `frame_id`s.

### 3.6 Groq Security Analyst Agent
`src/analyst.py` implements `SecurityAnalystAgent` using Groq tool calling across 8 functions (`search_frames`, `get_frame_details`, `get_event_history`, `get_object_observations`, `get_activity_timeline`, `get_existing_alerts`, `create_alert`, `recommend_action`). Conversation turns are stored in SQLite `agent_memory`. Any LLM answer citing non-existent frame IDs is discarded in favor of verified hybrid retrieval, and unrecorded personal/identity queries are refused honestly.

## 4. Testing & Experimental Results

All results below were measured directly by running `pytest -v` and `python scripts/evaluate.py`:

### 4.1 Automated Test Suite
**37 of 37 automated tests pass** (`tests/test_app.py`: 11, `tests/test_rag_and_analyst.py`: 10, `tests/test_uploads_and_video.py`: 9, `tests/test_vision_and_pipeline.py`: 7). These cover empty application state, 2 GB validation & chunked recovery, FastAPI endpoints, OpenCV extraction >60 frames, Gemini JSON parsing & failure checkpoint resume, local embeddings & FAISS rebuild, Groq tool calling & hallucination rejection, session isolation, and all 8 Streamlit pages via `AppTest`. External Gemini/Groq API calls are mocked in the automated suite.

### 4.2 Real Local Semantic Retrieval Evaluation
Evaluated using the actual `sentence-transformers/all-MiniLM-L6-v2` model and FAISS `IndexFlatIP` over the 8-frame labelled retrieval benchmark (`tests/fixtures.py`, `top_k=3`):

- **Mean Precision@3:** `0.533` (maximum theoretical precision at `k=3` for 1-2 relevant frames per query is `0.533`)
- **Mean Recall@3:** `1.000` (100% of ground-truth relevant frames retrieved in Top-3 across all 5 queries)

| Query | Expected Frames | Retrieved Top-3 | Precision@3 | Recall@3 |
|---|---|---|---|---|
| Did any automobile enter the property? | frame_0003, frame_0004 | frame_0003, frame_0004, frame_0008 | 0.667 | 1.000 |
| Show observations involving people after dark | frame_0001, frame_0002 | frame_0001, frame_0002, frame_0004 | 0.667 | 1.000 |
| Find frames showing unattended bags or luggage | frame_0005, frame_0006 | frame_0006, frame_0005, frame_0008 | 0.667 | 1.000 |
| What happened inside the fenced restricted area? | frame_0007 | frame_0007, frame_0002, frame_0001 | 0.333 | 1.000 |
| Were any delivery vehicles parked on site? | frame_0008 | frame_0008, frame_0005, frame_0007 | 0.333 | 1.000 |

## 5. Limitations & Future Improvements

- **Live API Verification:** `GEMINI_API_KEY` and `GROQ_API_KEY` were not provided in the offline build environment; live cloud Vision accuracy on multi-hour CCTV recordings requires configuring keys in `.env` and clicking **Verify Connection** in Settings.
- **Multi-Object Tracking:** Without an explicit pixel-level Re-ID tracker (e.g., ByteTrack), consecutive observations of different people in the same zone within `max_gap_seconds` group by appearance compatibility and temporal proximity.
- **Infrastructure Limits:** While the application supports 2 GB chunked uploads to local disk, cloud PaaS deployments require sufficient persistent volume space and proxy timeout limits.
- **Future Work:** Add multi-object tracking IDs from frame-to-frame bounding boxes, multi-camera cross-zone correlation, and live evaluation benchmarks on public surveillance datasets (e.g., VIRAT / UCF-Crime) with live Gemini Vision keys.
