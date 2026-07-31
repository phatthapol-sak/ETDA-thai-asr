# 🇹🇭 Thai ASR & Speaker Diarization Pipeline

## Project Overview

This repository contains the **Thai ASR & Speaker Diarization Pipeline**, an enterprise-grade system designed to process audio files, perform speaker diarization, transcribe speech to text, and generate AI-powered summaries. 

The project has transitioned from running heavy machine learning models locally to a **remote DGX supercomputer architecture**. It connects to remote NVIDIA DGX APIs to offload GPU-intensive tasks:
- **Speech-to-Text (ASR):** Connects to a remote vLLM endpoint running `nectec/Pathumma-whisper-th-large-v3` on Port `7898` using the official `openai` Python SDK.
- **Speaker Diarization:** Connects to a remote Pyannote.audio service on Port `7899` via HTTP POST requests. 

The core services operating within this environment are:
- **Web UI:** Gradio application (`app.py`), running on port `7860`.
- **AI Agent Connector:** Model Context Protocol (MCP) server (`mcp_server.py`), running on port `8000`.
- **Model API Gateway:** FastAPI microservice (`model_api.py`), running on port `8002`.

This system is containerized on `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` with Python 3.10 and FFmpeg, executing safely under a non-root user (`appuser`).

---

## Directory Structure

```text
.
├── app.py                     # Web UI (Gradio) - Port 7860
├── mcp_server.py              # MCP server for AI Agents - Port 8000
├── model_api.py               # Model API Gateway (FastAPI) - Port 8002
├── pipeline_runner.py         # Background Thread Executor
├── s3_uploader.py             # S3 Object Storage Engine (SSOT integration)
├── summarizer.py              # LLM post-processing (Summaries, MoM, Action Items)
├── downloader.py              # Universal Media Downloader (YouTube, GDrive, Direct URL)
├── job_state.py               # Thread-safe State Management (IPC)
├── utils.py                   # Centralized Input Validation & Security Utilities
├── tests/                     # Verification and test scripts
│   └── test_remote_pipeline.py # Script to test DGX model connectivity
├── archive/                   # Deprecated, experimental, and sandbox scripts
├── docker-compose.yml         # Docker orchestration (3 services)
├── Dockerfile                 # Container definition (CUDA 12.4)
├── requirements.txt           # Python dependencies
├── handover_document.md       # Project handover document for ETDA team
└── output/                    # Operational I/O (Restricted to runs/ and uploads/)
```

**Key Folder Roles:**
- **`tests/`**: Dedicated for system verification scripts. Crucial for verifying connectivity to the DGX supercomputer.
- **`archive/`**: Contains legacy code and deprecated scripts to prevent confusion for future developers. Do not use for production.

---

## Quick Start Guide

### 1. Environment Variables Setup
Ensure you have copied `.env.example` to `.env` and populated the required DGX and LLM credentials.
For the **Stateless Cloud-Native Architecture**, configure the following S3 object storage variables:
- `S3_ENDPOINT_URL`: The API endpoint of your S3-compatible storage (e.g., DigitalOcean Spaces, AWS S3).
- `S3_REGION`: The region of your bucket.
- `S3_BUCKET`: The name of the bucket used as the Single Source of Truth.
- `S3_ACCESS_KEY`: Access Key ID.
- `S3_SECRET_KEY`: Secret Access Key.

Optional authentication for the Web UI:
- `GRADIO_USERNAME`: Set to enable login protection.
- `GRADIO_PASSWORD`: Set to enable login protection.

### 2. Local Execution
You can run the core components locally (assuming you have dependencies installed):
```bash
# Start the Model API Gateway
python model_api.py

# Start the Web UI
python app.py
```

### 3. Health Checks
Verify the remote DGX connection and pipeline integrity using the test suite:
```bash
python tests/test_remote_pipeline.py --models
```

### 4. Docker Deployment
The recommended way to deploy the entire pipeline on a VM:
```bash
docker compose up -d --build
```
This maps `web-ui` on 7860, `mcp-server` on 8000, and `model-api` on 8002 (internal only).

---

## Security

The codebase includes the following security hardening measures:

- **Input Validation:** Centralized `utils.py` module with `validate_run_id()` and `safe_run_dir()` to prevent Path Traversal attacks across MCP Server endpoints.
- **XSS Prevention:** HTML metadata (job IDs, filenames, source URLs) are escaped before rendering in the Gradio UI.
- **S3 Key Injection Protection:** Regex validation and `..` traversal checks on S3 object keys in `s3_uploader.py`.
- **Presigned URL Expiry Cap:** Maximum TTL of 3600 seconds enforced on all S3 presigned URLs.
- **Atomic State Writes:** `job_state.py` uses `os.replace()` for atomic file writes to prevent race conditions on shared Docker volumes.
- **Non-Daemon Pipeline Thread:** Background pipeline thread uses `daemon=False` with an `atexit` handler to guarantee S3 uploads complete during shutdown.
- **No Internal Path Leakage:** API endpoints in `model_api.py` do not accept or expose internal server paths (`run_dir` removed from all Form parameters).
- **Optional Authentication:** Web UI supports login protection via `GRADIO_USERNAME` / `GRADIO_PASSWORD` environment variables.
- **Non-Root Container:** Docker containers run under `appuser` (UID 1000).

> ⚠️ **Note:** These security measures have been implemented but require integration testing on production. See `handover_document.md` Section 6.1 for details.

---

## Important System Notes

1. **ASR Integration:** The Whisper implementation connects to the DGX server using the official **`openai` Python SDK** (configured to point to the remote vLLM endpoint). 
2. **Diarization Payload:** The Pyannote.audio service on the remote DGX requires HTTP POST requests. The payload file key **must be strictly named `"audio"`**. DO NOT modify this payload key.
3. **Stateless VM Architecture:** The Virtual Machine acts strictly as an ephemeral processing gateway. To guarantee a zero disk footprint on the VM, all job logs, metadata (`metadata.json`), transcripts, and audio/video files are automatically uploaded to S3 after completion. Immediately after a successful upload, the local directories are purged.
4. **S3 Single Source of Truth (SSOT):** The Web UI (`app.py`) and Agent Connector (`mcp_server.py`) fetch job history and display details directly from S3. Media playback and downloads utilize **Boto3 Presigned URLs** to stream securely and directly from S3.
5. **Data Retention & Lifecycle (Admin Note):** All S3 objects are structurally organized into `runs/{run_id}/media/` and `runs/{run_id}/transcripts/`. Administrators should configure an **S3 Lifecycle Rule** on their cloud provider to automatically expire and delete files under the `*/media/*` prefix after **30 days** to manage storage costs while preserving transcript metadata indefinitely.
6. **State Management:** Thread-safe Inter-Process Communication (IPC) is managed via `output/job_state.json` with atomic writes (`os.replace`) and FileLock for cross-container safety.
7. **Downloads:** To securely download generated assets, users must use the Web UI dashboard (`app.py`) on Port 7860 from the specific Run ID folder (or using S3 Presigned URLs). Agent output will guide users there rather than providing raw paths.
8. **Edge Case Recovery:** The AI Summarizer (`summarizer.py`) automatically fetches missing transcripts directly from S3 if the local run directory has already been garbage collected by the stateless execution flow.

---

## Documentation

| Document | Description |
|----------|-------------|
| `README.md` | This file — Quick start guide and system notes |
| `handover_document.md` | Comprehensive project handover document for the ETDA engineering team |
| `.env.example` | Template for environment variables (no real secrets) |
