# Feature Specification: SkySentinel v2.0

## Product Vision

SkySentinel is an AI-powered real-video security analyst. It eliminates synthetic/demo data from the user experience and operates strictly on uploaded security footage (MP4, MOV, AVI, MKV up to 2 GB).

## Core Requirements

### 1. Real-Data-First Application State
- Opens cleanly with zero preloaded scenarios, zero synthetic detections, and zero fabricated alerts.
- Displays `"No video uploaded. Upload a security video to begin analysis."` when no video has been uploaded.
- All drone hardware integrations, live telemetry, and simulated patrol workflows are removed.

### 2. Chunked Real Video Upload (up to 2 GB)
- Supports MP4, MOV, AVI, and MKV up to `MAX_UPLOAD_SIZE_GB` (default 2 GB).
- Chunked/resumable disk-based upload via FastAPI without loading the video into RAM.
- Validates extension, MIME type, size, SHA-256 duplicates, and OpenCV frame decodability.
- Extracts and displays filename, file size, duration, resolution, FPS, total frames, and upload status.

### 3. OpenCV Sampling & Gemini Vision Understanding
- Sampling presets: 1s, 2s, 5s, 10s, or custom interval with no arbitrary permanent frame cap.
- Sends actual extracted JPEG frames to Gemini Vision (`google-genai` SDK) in manageable batches with checkpoint persistence and job resume.
- Stores validated JSON observations (description, objects, attributes, activities, spatial relationships, environmental conditions, potential risks, uncertainties) plus the raw model response and caches by frame hash.

### 4. Local Hugging Face Embeddings & FAISS Semantic RAG
- Runs `sentence-transformers/all-MiniLM-L6-v2` (or `BAAI/bge-small-en-v1.5`) locally without paid embedding APIs.
- Indexes frame descriptions, objects, activities, and event context in FAISS with full index rebuild capability from SQLite.
- Supports hybrid semantic + SQL metadata/temporal retrieval.

### 5. Groq Security Analyst Agent & Hybrid Alerts
- Uses Groq tool calling (`groq` SDK) with 8 explicit tools (`search_frames`, `get_frame_details`, `get_event_history`, `get_object_observations`, `get_activity_timeline`, `get_existing_alerts`, `create_alert`, `recommend_action`).
- Persistent conversation memory in SQLite (`agent_memory`).
- Layer 1 deterministic rules (`loitering`, `restricted_zone`, `after_hours_person`, `unattended_object`, `repeated_presence`, `repeat_vehicle`) + Layer 2 Groq contextual review, with suppressed near-misses logged for auditability.
- Every alert and answer is validated against real stored frames; fabricated citations are rejected.

### 6. Out of Scope
- Live drone flight control, drone SDKs, RTSP drone telemetry streams, biometric facial recognition, license-plate OCR identity claims, and autonomous physical actions.
