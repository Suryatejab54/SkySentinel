# SkySentinel: Real-Video AI Security Analyst

SkySentinel is an evidence-first, real-data-first AI video security analysis application. Users upload real security videos (up to **2 GB** via chunked disk-backed uploads), extract timestamped frames with **OpenCV**, generate structured scene/object/activity observations using **Gemini Vision** (`google-genai`), index observations locally with **Hugging Face Sentence Transformers + FAISS**, correlate multi-frame events, evaluate hybrid **deterministic + Groq LLM** security alerts, and investigate incidents via a **Groq-powered Security Analyst Agent** with tool calling and persistent SQLite memory.

**Zero simulated data:** The application opens in an empty state (`"No video uploaded. Upload a security video to begin analysis."`) with no preloaded demo scenarios, no synthetic telemetry, and no fabricated detections or alerts.

## Architecture Overview

- **Frontend:** Streamlit (8-page redesigned security operations UI) + Plotly interactive visualizations + HTML5/JS 5 MB chunked uploader.
- **Backend:** FastAPI chunked/resumable upload & background processing API (`src/backend.py`, `src/uploads.py`) + OpenCV (`src/video.py`).
- **Vision Understanding:** Google GenAI Python SDK (`google-genai`) with `gemini-2.5-flash` (configurable), strict JSON schema validation, SQLite response caching, retries, and throttling (`src/llm.py`).
- **Local Semantic RAG:** Local `sentence-transformers/all-MiniLM-L6-v2` (or `BAAI/bge-small-en-v1.5`) embeddings + FAISS `IndexFlatIP` (`IndexIDMap2`) + SQLite structured hybrid retrieval (`src/embeddings.py`, `src/vector_store.py`, `src/tools.py`).
- **Security Analyst Agent:** Groq SDK (`llama-3.3-70b-versatile`) with 8 controlled retrieval/escalation tools, persistent `agent_memory` in SQLite, anti-hallucination frame-ID verification, and hybrid retrieval fallback (`src/analyst.py`).
- **Storage:** SQLite (`skysentinel.db`), FAISS index files, and local disk storage for videos and extracted JPEG frames.

## Installation

Python 3.11+ is required (tested on Python 3.12.13).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For development, tests, and PDF report generation:

```bash
pip install -r requirements-dev.txt
```

## Environment Configuration

Copy `.env.example` to `.env` and configure your keys:

```bash
cp .env.example .env
```

| Variable | Description | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key for frame visual understanding | *(required for Vision)* |
| `GEMINI_MODEL` | Gemini Vision model | `gemini-2.5-flash` |
| `GROQ_API_KEY` | Groq API key for Security Analyst Agent & Layer 2 review | *(required for Groq Agent)* |
| `GROQ_MODEL` | Groq text model | `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | Local Hugging Face SentenceTransformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `MAX_UPLOAD_SIZE_GB` | Application-level max video upload size (GB) | `2` |
| `SKYSENTINEL_DATA_DIR` | Persistent directory for SQLite DB, videos, frames, FAISS | `./data` |
| `BACKEND_HOST` / `BACKEND_PORT` | FastAPI chunked upload server host & port | `127.0.0.1` / `8000` |

Never commit `.env` or hardcode API keys.

## Running the Application

Start Streamlit (which automatically launches the embedded FastAPI chunked-upload server on `127.0.0.1:8000` if not already running):

```bash
streamlit run app.py
```

Or run FastAPI and Streamlit separately:

```bash
uvicorn src.backend:app --host 127.0.0.1 --port 8000
streamlit run app.py
```

Open `http://localhost:8501`.

## Dashboard Pages

| Page | Capabilities |
|---|---|
| **Dashboard** | Empty state until real upload; video count, frames analysed, objects, events, alerts, jobs, Plotly charts |
| **Video Upload** | 2 GB chunked upload (MP4/MOV/AVI/MKV), OpenCV metadata & integrity check, sampling config, batch processing & checkpoint resume |
| **Frame Analysis** | Extracted frame JPEG viewer, timestamp, Gemini description, objects/attributes, activities, risks, uncertainties, raw JSON |
| **Event Timeline** | Multi-frame contextual correlation, Plotly event & alert timeline, evidence quality & frame thumbnails |
| **Security Alerts** | Hybrid Layer 1 rules + Layer 2 Groq reasoning, suppressed audit log, insights, acknowledge & resolve with notes |
| **Ask Security Analyst** | Conversational Groq Agent with 8 tools, persistent SQLite memory, tool trace & frame evidence |
| **Search Explorer** | Natural-language semantic search (FAISS + Hugging Face), SQL object/zone/time/severity filters, CSV export |
| **Settings** | Live Gemini/Groq connection verification, local embedding status, model selection, site rules, storage & API stats |

## Running Tests & Evaluation

```bash
pytest -v
python scripts/evaluate.py
python scripts/build_report_pdf.py
```

## Upload Limits & Infrastructure Note

Application-level chunked upload supports up to **2 GB** per video (`MAX_UPLOAD_SIZE_GB=2`) via 5 MB disk-streamed chunks through FastAPI without loading the video into RAM. Note that public cloud hosting tiers (such as free-tier reverse proxies or ephemeral containers) impose their own request/storage limits unless deployed on infrastructure configured for 2 GB persistent storage.

## Project Layout

```
app.py                  Streamlit entrypoint
src/
  backend.py            FastAPI 2 GB chunked upload & background job endpoints
  uploads.py            Disk-streaming chunk manager, SHA-256 dedupe, recovery
  video.py              OpenCV metadata, frame sampling, batch checkpoints
  llm.py                Gemini Vision (google-genai) & Groq (groq) wrappers + cache
  embeddings.py         Local SentenceTransformer pipeline + SQLite cache
  vector_store.py       FAISS IndexFlatIP/IndexIDMap2 persistence & rebuild
  correlation.py        Multi-frame contextual event grouping
  rules.py              Layer 1 deterministic security rules + suppressed log
  pipeline.py           Transactional ingest, rebuild, Layer 2 Groq evaluation
  tools.py              SQLite + hybrid FAISS retrieval & alert CRUD
  analyst.py            Groq Security Analyst Agent (8 tools, SQLite memory, guardrails)
  ui.py, views.py       Redesigned 8-page UI, Plotly charts, chunked uploader
  config.py, db.py      Policy configuration, env validation, SQLite schema
tests/                  Automated pytest suite (mocked external APIs + real local stack)
scripts/                Evaluation, architecture diagram, PDF report, submission ZIP
docs/                   Architecture, feature spec, evaluation, report, walkthrough
```
