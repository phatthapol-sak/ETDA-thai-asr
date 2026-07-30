# 🇹🇭 Thai ASR & Speaker Diarization Pipeline - Handover Manual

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
├── tests/                     # Verification and test scripts
│   └── test_remote_pipeline.py # Script to test DGX model connectivity
├── archive/                   # Deprecated, experimental, and sandbox scripts
├── docker-compose.yml         # Docker orchestration
├── Dockerfile                 # Container definition
├── requirements.txt           # Python dependencies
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
docker-compose up -d
```
This maps `web-ui` on 7860, `mcp-server` on 8000, and `model-api` on 8002.

---

## Important System Notes

1. **ASR Integration:** The Whisper implementation connects to the DGX server using the official **`openai` Python SDK** (configured to point to the remote vLLM endpoint). 
2. **Diarization Payload:** The Pyannote.audio service on the remote DGX requires HTTP POST requests. The payload file key **must be strictly named `"audio"`**. DO NOT modify this payload key.
3. **Stateless VM Architecture:** The Virtual Machine acts strictly as an ephemeral processing gateway. To guarantee a zero disk footprint on the VM, all job logs, metadata (`metadata.json`), transcripts, and audio/video files are automatically uploaded to S3 after completion. Immediately after a successful upload, the local directories are purged.
4. **S3 Single Source of Truth (SSOT):** The Web UI (`app.py`) and Agent Connector (`mcp_server.py`) fetch job history and display details directly from S3. Media playback and downloads utilize **Boto3 Presigned URLs** to stream securely and directly from S3.
5. **Data Retention & Lifecycle (Admin Note):** All S3 objects are structurally organized into `runs/{run_id}/media/` and `runs/{run_id}/transcripts/`. Administrators should configure an **S3 Lifecycle Rule** on their cloud provider to automatically expire and delete files under the `*/media/*` prefix after **30 days** to manage storage costs while preserving transcript metadata indefinitely.
6. **State Management:** Thread-safe Inter-Process Communication (IPC) is managed via `output/job_state.json`.
7. **Downloads:** To securely download generated assets, users must use the Web UI dashboard (`app.py`) on Port 7860 from the specific Run ID folder (or using S3 Presigned URLs). Agent output will guide users there rather than providing raw paths.
8. **Edge Case Recovery:** The AI Summarizer (`summarizer.py`) automatically fetches missing transcripts directly from S3 if the local run directory has already been garbage collected by the stateless execution flow.
