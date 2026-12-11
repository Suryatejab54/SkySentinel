# Walkthrough Plan: SkySentinel Real-Video AI Security Analyst

1. **Empty State & Clean Startup (0:00–0:30)**
   - Launch `streamlit run app.py` with no prior uploads.
   - Show the **Dashboard** displaying `"No video uploaded. Upload a security video to begin analysis."` — confirming zero synthetic data, zero fake alerts, and zero drone telemetry.
2. **2 GB Chunked Video Upload & OpenCV Metadata (0:30–1:30)**
   - Open **Video Upload**, select a zone (e.g. `entrance`), and upload a real MP4/MOV/AVI/MKV video using the 5 MB chunked FastAPI uploader.
   - Point out extracted metadata (filename, file size, duration, resolution, FPS, total frames) and configurable sampling interval (1s, 2s, 5s, 10s, custom).
3. **Gemini Vision Analysis & Frame Inspection (1:30–2:30)**
   - Run **Analyse Video with Gemini Vision**, showing batch progress and checkpointing.
   - Open **Frame Analysis** to inspect real extracted JPEGs, timestamps, Gemini descriptions, detected objects/attributes, activities, risks, uncertainties, and raw JSON.
4. **Contextual Event Timeline & Hybrid Security Alerts (2:30–3:30)**
   - Open **Event Timeline** to show the interactive Plotly timeline and correlated events with supporting frame thumbnails.
   - Open **Security Alerts** to show Layer 1 deterministic rules + Layer 2 Groq contextual alerts, suppressed audit candidates, and Acknowledge / Resolve actions.
5. **Semantic Search & Groq Security Analyst Agent (3:30–4:30)**
   - Open **Search Explorer** and run a natural-language semantic query (e.g., *"Did any automobile enter the property?"*) powered by local `all-MiniLM-L6-v2` + FAISS.
   - Open **Ask Security Analyst**, ask a follow-up question, inspect tool calls executed, cited frame evidence, and persistent SQLite memory.
6. **Settings & Live Verification (4:30–5:00)**
   - Open **Settings** to demonstrate live Gemini/Groq connection verification, local embedding status, configurable site policy rules, and storage/API usage stats.
