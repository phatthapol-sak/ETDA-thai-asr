# 🇹🇭 Thai ASR & Speaker Diarization Pipeline

End-to-end pipeline that takes a raw audio file and produces a **speaker-attributed Thai transcript** (JSON + SRT), then optionally generates **AI-powered meeting artifacts** in professional formats (.xlsx, .docx, .pptx, .canvas).

## Pipeline Overview

```
  Audio File ──▶ main.py ──▶ transcript.json + transcript.srt
                   │                │
                   │                ▼
                   │        summarizer.py ──▶ Meeting Artifacts
                   │         --tasks ...      .xlsx .docx .pptx .canvas .md
                   │
              job_state.json  ◀── shared IPC ──▶  output/runs/run_*/
                   │
          ┌────────┴────────┐
          ▼                 ▼
      app.py           mcp_server.py
    (Gradio UI)        (MCP SSE :8000)
    port 7860          AI agent tools
```

| Phase | What it does | Library / Model |
|-------|-------------|-----------------|
| **1 – Preprocessing** | Dereverberation → Noise reduction → 16 kHz mono WAV | `nara_wpe`, `noisereduce` |
| **2 – Diarization** | "Who spoke when?" + VRAM cleanup | `pyannote/speaker-diarization-3.1` |
| **3 – Thai ASR** | Per-segment transcription (bfloat16, CUDA) | `nectec/Pathumma-whisper-th-large-v3` |
| **4 – Output** | Structured transcript | JSON + SRT |
| **5 – Summarizer** | Modular, task-selective artifact generation | OpenAI GPT (`gpt-4o-mini`) |

Optimised for **NVIDIA GPUs** with CUDA support (RTX 30/40/50 series, CUDA 12.x, bfloat16).

---

## Project Structure

```
.
├── main.py              # ASR + Diarization pipeline (Phases 1–4)
├── app.py               # Gradio Web UI (with history tab)
├── mcp_server.py        # MCP server for AI agents (SSE, port 8000)
├── pipeline_runner.py   # Shared background pipeline executor
├── job_state.py         # File-based IPC state manager
├── summarizer.py        # LLM post-processing (Phase 5, modular --tasks)
├── download_yt.py       # Helper: download YouTube audio as 16 kHz WAV
├── requirements.txt     # Pinned Python dependencies
├── SPEC.txt             # Technical specification document
├── README.md            # This file
└── output/
    ├── job_state.json   #   Shared state (IPC between UI/MCP/pipeline)
    ├── uploads/         #   Uploaded audio files from Web UI
    ├── runs/            #   Timestamped run directories
    │   └── run_YYYYMMDD_HHMMSS/
    │       ├── preprocessed.wav
    │       ├── transcript.json
    │       └── transcript.srt
    └── summaries/       #   LLM-generated meeting artifacts
        ├── action_items.xlsx
        ├── backlogs.xlsx
        ├── kanban.xlsx
        ├── executive_summary.docx
        ├── minutes_of_meeting.docx
        ├── sop_manual.docx
        ├── presentation.pptx
        ├── standup_notes.md
        ├── followup_email.md
        ├── next_meeting_agenda.md
        ├── faq.md
        ├── mindmap.canvas
        └── mindmap_flowchart.png
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **Python** | 3.10 or 3.11 recommended |
| **CUDA** | 12.x with matching driver (RTX 30/40/50 series) |
| **FFmpeg** | Required for non-WAV inputs — `apt install ffmpeg` |
| **Hugging Face token** | For gated pyannote model — <https://huggingface.co/settings/tokens> |
| **OpenAI API key** | For summarizer.py — <https://platform.openai.com/api-keys> |

### Accept model licences (required once)

Before first use, visit and accept the terms on Hugging Face:

1. <https://huggingface.co/pyannote/speaker-diarization-3.1>
2. <https://huggingface.co/pyannote/segmentation-3.0>

---

## Installation

```bash
# 1. Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch with CUDA 12.8 support (required for Blackwell/RTX 50 series)
#    For older GPUs (RTX 30/40), cu124 also works: .../whl/cu124
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Install all other dependencies
pip install -r requirements.txt

# 4. Install FFmpeg (if not already available)
sudo apt update && sudo apt install -y ffmpeg
```

> **⚠️ Important:** Install PyTorch **before** `pip install -r requirements.txt`.
> The requirements file deliberately excludes torch to prevent pip from pulling
> a CPU-only wheel from PyPI.

### Dependency version pinning

The following version constraints are critical for compatibility:

| Package | Pinned Range | Reason |
|---------|-------------|--------|
| `huggingface-hub` | `>=0.20, <0.27` | ≥0.27 removed `use_auth_token` |
| `transformers` | `>=4.44, <4.50` | 5.x breaks pyannote 3.x |
| `pyannote.audio` | `>=3.3.1, <4.0` | v4 has different API |
| `numpy` | `>=1.26, <2.0` | 2.x breaks scipy/librosa |

---

## Usage

### Step 1 — Set environment variables

```bash
export HF_TOKEN="hf_YourTokenHere"
export OPENAI_API_KEY="sk-YourKeyHere"     # only needed for summarizer.py
```

### Step 2 — Run the ASR pipeline

```bash
python main.py path/to/meeting.wav
```

### Step 3 — Generate meeting artifacts (optional)

```bash
python summarizer.py --run-dir output/runs/run_YYYYMMDD_HHMMSS/
python summarizer.py --run-dir output/runs/run_YYYYMMDD_HHMMSS/ --tasks action_items,mom,kanban
```

### Web UI (Enterprise Mode)

Provides a clean, centralized web form layout with multi-user authentication, history tracking, and restricted job access.

```bash
python app.py
# Opens at http://localhost:7860 with a public gradio.live link
# Default login credentials:
# - admin / admin
# - user1 / pass1
# - user2 / pass2
```

### MCP Server (for AI agents)

```bash
python mcp_server.py
# SSE endpoint at http://0.0.0.0:8000/sse
# Tools: start_transcription, check_status, cancel_job, get_results, list_history
```

### Full CLI reference

#### `main.py`

```
usage: main.py [-h] [-o OUTPUT_DIR] [--batch-size N] [--skip-preprocess] input_audio

positional arguments:
  input_audio           Path to the input audio file (WAV, MP3, FLAC, M4A, …).

options:
  -o, --output-dir DIR  Output directory for all artefacts (default: ./output).
  --batch-size N        ASR batch size — increase if VRAM allows (default: 1).
  --skip-preprocess     Skip dereverberation & noise reduction.
```

#### `summarizer.py`

```
usage: summarizer.py [-h] -r RUN_DIR [-l LANGUAGE] [-m MODEL] [-t TASKS]

options:
  -r, --run-dir DIR     Path to the timestamped run directory containing transcript.json.
  -l, --language LANG   Target language for ALL output (default: Thai).
  -m, --model MODEL     OpenAI model name (default: gpt-4o-mini).
  -t, --tasks TASKS     Comma-separated task names (default: all).

Available tasks:
  action_items (.xlsx)    backlogs (.xlsx)        kanban (.xlsx)
  executive_summary (.docx)  mom (.docx)          sop (.docx)
  slides (.pptx)          standup (.md)           followup_email (.md)
  next_agenda (.md)       faq (.md)               mindmap (.canvas+.png)
```

#### `download_yt.py`

```
usage: download_yt.py [-h] [-o OUTPUT] url

positional arguments:
  url                   YouTube video URL.

options:
  -o, --output FILE     Output WAV filename (default: test_audio.wav).
```

### Examples

```bash
# Download audio from YouTube
python download_yt.py "https://youtube.com/watch?v=XXXX"

# Full pipeline (CLI)
python main.py test_audio.wav -o output/ --batch-size 4

# Web UI (browser-based, with public link)
python app.py

# MCP Server (for AI agents like Claude)
python mcp_server.py

# Generate only specific summarizer tasks
python summarizer.py --run-dir output/runs/run_... --tasks action_items,mom,kanban

# Use GPT-4o for higher quality
python summarizer.py --run-dir output/runs/run_... --tasks all --model gpt-4o

# Generate in English instead of Thai
python summarizer.py --run-dir output/runs/run_... --tasks executive_summary,slides --language English

# Just the mind map
python summarizer.py --run-dir output/runs/run_... --tasks mindmap
```

---

## Output

### ASR Output (`output/runs/run_YYYYMMDD_HHMMSS/`)

| File | Format | Description |
|------|--------|-------------|
| `preprocessed.wav` | WAV 16 kHz mono | Cleaned audio after preprocessing |
| `transcript.json` | JSON | `[{speaker, start, end, text}, …]` |
| `transcript.srt` | SRT | Subtitle file with speaker labels |

### IPC State (`output/job_state.json`)

| Field | Values | Description |
|-------|--------|-------------|
| `status` | `idle` `processing` `completed` `canceled` `error` | Current job lifecycle state |
| `phase` | `Preprocessing` `Diarization` `ASR` `Output` `Done` | Active pipeline phase |
| `progress_pct` | `0`–`100` | Real-time completion percentage (updated per-chunk and per-segment) |
| `progress_message` | string | Human-readable status text (e.g. "Dereverberation: chunk 3/10") |
| `output_dir` | path | Run directory for this job |

> **Real-time updates:** The core loops in `main.py` (`_process_chunked`, `transcribe_segments`) are instrumented with a `state_callback` that updates `job_state.json` on every chunk/segment. Both Web UI and MCP read this same file for live progress.

### Advanced Settings

Available via Web UI accordion or MCP `start_transcription` parameters:

| Category | Setting | Default | Description |
|----------|---------|---------|-------------|
| **Audio** | `prop_decrease` | `0.6` | Noise reduction strength (0.1=mild, 1.0=aggressive) |
| **Audio** | `stationary_noise` | `True` | Use stationary noise mode (constant background like fan/AC) |
| **Audio** | `skip_preprocess` | `False` | Skip dereverberation & noise reduction entirely |
| **Diarization** | `min_speakers` | `0` (auto) | Minimum expected number of speakers |
| **Diarization** | `max_speakers` | `0` (auto) | Maximum expected number of speakers |
| **ASR** | `batch_size` | `1` | Whisper batch size (increase with more VRAM) |

### Summarizer Output (`output/summaries/`)

| Task | Output File | Format |
|------|------------|--------|
| `action_items` | `action_items.xlsx` | Excel (pandas + openpyxl) |
| `backlogs` | `backlogs.xlsx` | Excel |
| `kanban` | `kanban.xlsx` | Excel (3 sheets: Todo/In Progress/Done) |
| `executive_summary` | `executive_summary.docx` | Word (python-docx) |
| `mom` | `minutes_of_meeting.docx` | Word |
| `sop` | `sop_manual.docx` | Word |
| `slides` | `presentation.pptx` | PowerPoint (python-pptx) |
| `standup` | `standup_notes.md` | Markdown |
| `followup_email` | `followup_email.md` | Markdown |
| `next_agenda` | `next_meeting_agenda.md` | Markdown |
| `faq` | `faq.md` | Markdown |
| `mindmap` | `mindmap.canvas` + `mindmap_flowchart.png` | Obsidian Canvas + PNG |

### JSON sample

```json
[
  {
    "speaker": "SPEAKER_00",
    "start": 0.512,
    "end": 3.841,
    "text": "สวัสดีครับ วันนี้เราจะมาพูดคุยกันเรื่อง…"
  },
  {
    "speaker": "SPEAKER_01",
    "start": 4.102,
    "end": 7.650,
    "text": "ครับ ขอบคุณที่เชิญมาวันนี้"
  }
]
```

---

## Architecture

```
┌────────────┐    ┌──────────────────────────┐    ┌─────────────┐
│ Raw Audio  │───▶│  Phase 1: Preprocessing  │───▶│ 16 kHz WAV  │
│ (any fmt)  │    │  • WPE dereverberation   │    └──────┬──────┘
└────────────┘    │  • Spectral noise gate   │           │
                  │  (chunked, 60s windows)  │           │
                  └──────────────────────────┘           │
                                                         ▼
                  ┌──────────────────────────┐    ┌─────────────┐
                  │  Phase 2: Diarization    │◀───│  pyannote   │
                  │  "who spoke when?"       │    │  3.1 (GPU)  │
                  └───────────┬──────────────┘    └─────────────┘
                              │
                       🔥 VRAM cleanup
                       del + gc + empty_cache
                              │
                              ▼
                  ┌──────────────────────────┐    ┌─────────────┐
                  │  Phase 3: Thai ASR       │◀───│  Pathumma   │
                  │  per-segment (≤25s each) │    │  Whisper v3 │
                  │  transcription           │    │  (bf16,GPU) │
                  └───────────┬──────────────┘    └─────────────┘
                              │
                              ▼
                  ┌──────────────────────────┐
                  │  Phase 4: Output         │
                  │  JSON + SRT files        │
                  └───────────┬──────────────┘
                              │
                              ▼
                  ┌──────────────────────────┐    ┌─────────────┐
                  │  Phase 5: Summarizer     │◀───│  OpenAI GPT │
                  │  12 selectable tasks     │    │  (optional) │
                  │  XLSX·DOCX·PPTX·Canvas   │    └─────────────┘
                  └──────────────────────────┘
```

### Web UI & MCP Architecture (IPC via `job_state.json`)

```
          ┌──────────────────────────────────────────────────┐
          │             output/job_state.json                 │
          │   { status, phase, progress_pct, output_dir }    │
          └──────────┬────────────────┬────────────────┬─────┘
                     │                │                │
                read/write        read/write       read/write
                     │                │                │
          ┌──────────┴──────┐  ┌──────┴───────┐  ┌─────┴────────┐
          │ pipeline_runner │  │   app.py      │  │  mcp_server  │
          │  (BG Thread)    │  │   (Gradio)    │  │  (FastMCP)   │
          │ writes state    │  │  polls state  │  │  reads state │
          │ checks cancel   │  │  sets cancel  │  │  sets cancel │
          └─────────────────┘  └──────────────┘  └──────────────┘
                     ▲                │                │
                     └────────────────┴────────────────┘
                           both call start_pipeline_thread()
```

---

## Key Design Decisions

### Chunked Audio Processing
Both dereverberation and noise reduction process audio in **60-second chunks** with 2-second overlap and linear crossfade. This prevents OOM kills on long files (tested with 2+ hour recordings).

### VRAM Memory Management
Diarization and ASR models are never loaded simultaneously. The pipeline:
1. Loads diarization → runs → `del` + `gc.collect()` + `torch.cuda.empty_cache()`
2. Only then loads the ASR model

Peak VRAM stays under **~10 GB** (fits easily in 24 GB RTX 4090).

### Segment Splitting
Diarization segments longer than **25 seconds** are automatically split into equal sub-chunks before ASR. This avoids Whisper's 30-second encoder limit and reduces repetition-loop hallucinations.

### Compatibility Patches
Two runtime patches in `main.py` handle version gaps:
- **`torch.load`**: Forces `weights_only=False` for PyTorch 2.6+ compatibility with pyannote checkpoints.
- **Auth parameter**: Auto-detects `use_auth_token` (v3) vs `token` (v4) via signature introspection.

---

## Performance (RTX 4090)

| Audio Duration | Phase 1 | Phase 2 | Phase 3 | Total |
|---------------|---------|---------|---------|-------|
| ~3 min | ~11s | ~30s | ~2m | ~3m |
| ~60 min | ~1m | ~2m | ~12m | ~15m |
| ~120 min | ~2m | ~4m | ~25m | ~31m |

Real-time factor: **~0.25x** (4 min audio per 1 min wall-clock).

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA out of memory` | Lower `--batch-size` to `1`; ensure no other GPU processes (`nvidia-smi`) |
| `Killed` on large files | Already fixed — chunked preprocessing handles files up to 2+ hours |
| `401 Unauthorized` (pyannote) | Accept model licence on HF **and** ensure `HF_TOKEN` has `read` scope |
| `ffmpeg not found` | `apt install ffmpeg` or `brew install ffmpeg` |
| `weights_only` error | Already patched in `main.py` for PyTorch 2.6+ |
| `use_auth_token` error | Already auto-detected via signature introspection |
| Repetition loops in ASR | Pipeline transcribes per-segment (≤25s); if loops persist, try shorter segments |
| Summarizer fails | Check `OPENAI_API_KEY` is set; try `--model gpt-4o-mini` |
| Web UI won't start | Check `gradio>=6.0.0` installed; try `pip install -U gradio` |
| MCP server connection refused | Ensure port 8000 is free; check `mcp>=1.0.0` installed |
| `share=True` fails | Gradio may need outbound internet access for public link |

---

## License

This project integrates open-source and gated models.
Refer to each model's licence on Hugging Face before commercial use.
OpenAI API usage is subject to [OpenAI's Terms of Use](https://openai.com/terms).
