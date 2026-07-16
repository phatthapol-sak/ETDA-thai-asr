# AI_CONTEXT.md — ETDA Thai ASR & Speaker Diarization Pipeline

> **อ่านไฟล์นี้ไฟล์เดียวก็เข้าใจทั้งโปรเจกต์**
> สร้างเมื่อ: 2026-07-13 | อัปเดตล่าสุด: 2026-07-13

---

## 1. ภาพรวมโปรเจกต์ (Project Overview)

ระบบ **Thai ASR & Speaker Diarization Pipeline** สำหรับถอดเสียงภาษาไทยพร้อมแยกผู้พูด (Speaker Diarization) และสรุปเนื้อหาด้วย LLM

### สิ่งที่ระบบทำได้:
1. **รับ Input** — ไฟล์เสียง (WAV/MP3/MP4) หรือ YouTube URL
2. **Preprocessing** — Resample 16kHz mono → Dereverberation (WPE) → Noise Reduction (Spectral Gating)
3. **Speaker Diarization** — แยกผู้พูดด้วย pyannote 3.1
4. **ASR (Automatic Speech Recognition)** — ถอดเสียงเป็นข้อความด้วย Pathumma-whisper-th-large-v3
5. **Output** — JSON / SRT / VTT / TXT
6. **AI Summarizer** — สรุปเนื้อหา 12 รูปแบบ (Executive Summary, Action Items, MoM, ฯลฯ) → Markdown + DOCX

### Use Cases หลัก:
- ถอดเสียงประชุม / สัมมนา / สัมภาษณ์
- สร้าง Meeting Minutes อัตโนมัติ
- สร้าง Action Items, Backlog, SOP จากบทสนทนา

---

## 2. Technology Stack

| Component | Technology | Version/Detail |
|-----------|-----------|----------------|
| Language | Python | 3.10+ |
| GPU | NVIDIA CUDA | 12.x (รองรับ RTX 30/40/50 series รวมถึง Blackwell) |
| Diarization | pyannote.audio | 3.3.2 (⚠️ ห้ามใช้ 4.x — VRAM >9.5GB) |
| ASR Model | nectec/Pathumma-whisper-th-large-v3 | Whisper Thai via HF Transformers |
| Audio Processing | librosa, noisereduce, nara-wpe, pydub | Resample, denoise, dereverberate |
| Web UI | Gradio | ≥4.27.0, port 7860 |
| MCP Server | FastMCP (SSE) | port 8000 |
| Summarizer LLM | OpenAI API (gpt-4o-mini default) | Compatible กับ OpenAI-compatible APIs |
| Document Gen | python-docx | .md + .docx output |
| Env Management | python-dotenv | โหลด .env อัตโนมัติ |

---

## 3. สถาปัตยกรรม (Architecture)

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACES                          │
│                                                                 │
│   app.py (Gradio Web UI :7860)    mcp_server.py (MCP SSE :8000)│
│         │                                │                      │
│         └──────────┬─────────────────────┘                      │
│                    │                                            │
│         ┌──────────▼──────────┐                                │
│         │  pipeline_runner.py │  ← HTTP Orchestrator           │
│         └──────────┬──────────┘                                │
│                    │ (HTTP POST)                                │
│         ┌──────────▼──────────┐                                │
│         │   model_api.py      │  ← FastAPI GPU Server (:8002)  │
│         │ (Pyannote & Whisper)│                                │
│         └─────────────────────┘                                │
│                                                                 │
│  ┌─────────────┐   ┌───────────────┐   ┌────────────────────┐  │
│  │ job_state.py│   │downloader │   │  summarizer.py     │  │
│  │ (IPC State) │   │  .py (YT DL)  │   │  (LLM Summarize)  │  │
│  └─────────────┘   └───────────────┘   └────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow:
```
Input Audio/YouTube URL
    → downloader.py (Universal Downloader for YouTube, GDrive, Facebook, TikTok)
    → pipeline_runner.py: Sends HTTP POST to model_api.py
    → model_api.py: Preprocess → Diarization → ASR (All on GPU)
    → pipeline_runner.py: Receives JSON → save_json/srt/vtt/txt()
    → summarizer.py (optional, LLM → .md + .docx)
```

---

## 4. ไฟล์ทั้งหมดและหน้าที่ (File Map)

### 4.1 `main.py` — Lightweight HTTP Client

**หน้าที่:** Script สำหรับรันทดสอบ pipeline ผ่าน CLI โดยส่งคำสั่งไปยัง `model_api.py` 

**ฟังก์ชันหลัก:** จัดการ arguments และส่ง HTTP POST `multipart/form-data` พร้อมรับ JSON response มาเซฟลงไฟล์ `transcript.json`, `transcript.srt`, `transcript.vtt`, `transcript.txt`

---

### 4.1.5 `model_api.py` — FastAPI GPU Inference Server (NEW)

**หน้าที่:** โหลด ML Models (Diarization + ASR) ไว้บน GPU ตลอดเวลา แล้วเปิด HTTP endpoints ให้ web-ui / mcp-server เรียกใช้ผ่าน `pipeline_runner.py` (Port 8002)

**Endpoints:**
- `GET /health`
- `POST /preprocess`
- `POST /diarize`
- `POST /transcribe`
- `POST /pipeline` (All-in-one)

---

### 4.2 `pipeline_runner.py` — Background Thread Executor (432 lines)

**หน้าที่:** Orchestrator ที่รันทั้ง pipeline ใน background daemon thread พร้อม progress tracking

**Constants:**
- `RUNS_DIR = output/runs/` — เก็บผลลัพธ์แต่ละ run
- `UPLOADS_DIR = output/uploads/` — เก็บไฟล์ที่อัปโหลด

**Dataclass:**
```python
@dataclass
class PipelineSettings:
    batch_size: int = 1
    skip_preprocess: bool = False
    prop_decrease: float = 0.6        # noise reduction strength
    stationary_noise: bool = True
    min_speakers: int | None = None   # diarization hint
    max_speakers: int | None = None   # diarization hint
```

**Progress Mapping:**
| Phase | Progress % |
|-------|-----------|
| Preprocessing (dereverb + denoise) | 0–15% |
| Diarization (speaker segmentation) | 15–45% |
| ASR (model load + transcribe) | 45–90% |
| Output (save files) | 90–100% |

**Functions หลัก:**

| Function | หน้าที่ |
|----------|---------|
| `ensure_dirs()` | สร้างโฟลเดอร์ output/runs/ และ output/uploads/ |
| `make_run_dir()` | สร้าง timestamped run dir: `run_YYYYMMDD_HHMMSS/` |
| `save_metadata(run_dir, **fields)` | สร้าง/อัปเดต `metadata.json` |
| `load_metadata(run_dir)` | อ่าน `metadata.json` |
| `list_all_jobs()` | สแกน run dirs ทั้งหมด เรียงจากใหม่สุด |
| `_make_state_callback(phase, pct_start, pct_end)` | สร้าง callback สำหรับ map sub-progress → global progress + เช็ค cancellation |
| `run_pipeline(file_path, settings, owner, source_url)` | **ฟังก์ชันหลัก** รัน 4 เฟสเรียง พร้อม error handling และ metadata saving |
| `start_pipeline_thread(file_path, settings, ...)` | Launch `run_pipeline` ใน daemon thread |

**Import Pattern:** `pipeline_runner.py` ตอนนี้เรียกใช้งาน ML ผ่าน HTTP Request ไปที่ `http://localhost:8002/pipeline` (model_api.py) แทนการ import โค้ด ML โดยตรง ป้องกันปัญหา GPU Memory (OOM)

---

### 4.3 `app.py` — Gradio Web UI (622 lines)

**หน้าที่:** Web UI 3 แท็บ รันที่ `0.0.0.0:7860`

**Tab 1: New Transcription**
- อัปโหลดไฟล์ หรือ ใส่ YouTube URL
- Advanced Parameters: noise reduction, diarization, ASR settings
- ปุ่ม Submit / Cancel
- แสดง status + progress bar แบบ real-time (poll ทุก 1 วินาที)
- ผลลัพธ์: JSON / SRT / Audio player

**Tab 2: History (Jobs)**
- ตารางแสดง jobs ทั้งหมด (File Name, Model, Status, Duration, Created At)
- Quick View panel: metadata cards, download buttons (TXT/SRT/VTT/JSON), transcript display

**Tab 3: AI Summarizer**
- เลือก completed run จาก dropdown
- CheckboxGroup: 12 preset tasks (default: executive_summary + action_items)
- Custom prompt textbox
- ผลลัพธ์: ไฟล์ .md + .docx

**Theme:** `gr.themes.Monochrome`, fonts: Inter/Fira Code, max-width: 1300px, `share=True`

**Key Features (UI & Security):**
- **Single-Job Lock**: ป้องกัน Out-of-Memory (OOM) โดยไม่ให้รันงานซ้อนกัน
- **Base64 Downloads**: ปุ่มดาวน์โหลดไฟล์ TXT/SRT/VTT/JSON ฝังแบบ Base64 (Data URI) เพื่อแก้ปัญหาสิทธิ์เข้าถึงไฟล์
- **No Login Required**: เอา Basic Auth ออกเพื่อความสะดวก

**Key Functions:**

| Function | หน้าที่ |
|----------|---------|
| `start_processing(file_input, youtube_url, ...)` | Generator: handle YT download → copy file → start pipeline → poll state |
| `cancel_processing()` | ส่งสัญญาณ cancel ผ่าน job_state |
| `view_job_details(evt)` | แสดง Quick View ของ job ที่เลือก |
| `run_ai_summarizer(run_id, tasks, custom_prompt)` | Generator: รัน summarizer.py subprocess → stream output |
| `build_ui()` | สร้าง Gradio layout ทั้งหมด |

---

### 4.4 `mcp_server.py` — MCP Server (560 lines)

**หน้าที่:** MCP (Model Context Protocol) Server ให้ AI Agent ควบคุม pipeline ผ่าน SSE ที่ port 8000

**Security & Formatting Rules:**
- ซ่อน Absolute Paths จากผลลัพธ์เพื่อป้องกันโครงสร้างเซิร์ฟเวอร์รั่วไหล
- ป้องกันไม่ให้ LLM ใช้ Markdown (Heading/Bold) ตอนแสดง Transcript

**MCP Tools (10 tools):**

| Tool | หน้าที่ |
|------|---------|
| `upload_audio(file_name, file_base64, ...)` | รับไฟล์ base64 → save → start pipeline |
| `start_transcription(file_path, ...)` | เริ่ม pipeline จาก local file path |
| `transcribe_url(url, ...)` | ดาวน์โหลดวิดีโอ/เสียงจาก URL (YouTube, FB, TikTok, IG, Twitter, GDrive) → แปลงเป็น WAV → start pipeline |
| `check_status()` | เช็คสถานะ: status, phase, progress, error |
| `cancel_job()` | ยกเลิก job ที่กำลังรัน |
| `list_history(limit=20)` | แสดงรายการ jobs ทั้งหมด |
| `get_run_details(run_id)` | ดูรายละเอียด run + metadata + files |
| `get_transcript(run_id, format, max_segments)` | ดู transcript ในรูปแบบ srt/txt/json |
| `summarize_run(run_id, tasks, custom_prompt, ...)` | สร้างสรุปด้วย LLM |
| `get_summary_files(run_id)` | ดูไฟล์สรุปทั้งหมด |

---

### 4.5 `job_state.py` — Thread-safe IPC State Manager (192 lines)

**หน้าที่:** จัดการ state ที่ทุก module ใช้ร่วมกัน ผ่าน `output/job_state.json`

**State Schema:**
```json
{
    "status": "idle | processing | completed | error | canceled",
    "phase": "Preprocessing | Diarization | ASR | Output | Done",
    "progress_pct": 0-100,
    "progress_message": "human-readable message",
    "run_dir": "/absolute/path/to/run_YYYYMMDD_HHMMSS",
    "error": "error string or null",
    "updated_at": "ISO timestamp"
}
```

**Thread Safety:** ใช้ `threading.Lock()` ครอบทุก read/write

**Public API:**
- Read: `read_state()`, `is_canceled()`, `list_runs()`
- Write: `update_state()`, `set_started()`, `set_completed()`, `set_error()`, `set_canceled()`, `reset_state()`

---

### 4.6 `downloader.py` — Universal Downloader (180 lines)

**หน้าที่:** ดาวน์โหลดไฟล์วิดีโอหรือเสียงจากหลากหลายแพลตฟอร์มและส่งเข้า Pipeline

**ขั้นตอนและ Routing:**
1. **YouTube (RapidAPI):** ตรวจจับ `youtube.com` / `youtu.be` → ดึง Video ID → เรียก RapidAPI ดาวน์โหลดเป็น .mp3
2. **Google Drive:** ตรวจจับ `drive.google.com` → โหลดผ่านไลบรารี `gdown`
3. **Social Media (FB, TikTok, X, IG):** ใช้ `yt-dlp` (สำหรับ TikTok มีการฟิลเตอร์ `H.264` เพื่อแก้บั๊กเสียงหายใน `H.265` และแปลงเสียงเป็น `AAC` สำหรับรองรับ browser playback)
4. **Direct Link:** ใช้ `requests.get` โหลดตรงลงเครื่องแบบ Streaming

**Environment Variable:**
- `RAPIDAPI_KEY` — อ่านจาก `.env` (ผ่าน `os.environ`) ใช้เฉพาะ YouTube RapidAPI
- `RAPIDAPI_HOST = "youtube-mp4-mp3-downloader.p.rapidapi.com"`

**Output Protocol:** 
พิมพ์ `FINAL_PATH:<path>` และ `META:<json_string>` ใน stdout ให้ `app.py` นำไปใช้งานต่อ

---

### 4.7 `summarizer.py` — LLM Summarizer (388 lines)

**หน้าที่:** ใช้ LLM สร้างเอกสารสรุปจาก transcript — output เป็น Markdown + DOCX

**12 Preset Tasks (ทั้งหมดเป็นภาษาไทย):**

| Task Key | ผลลัพธ์ |
|----------|---------|
| `executive_summary` | สรุปผู้บริหาร |
| `action_items` | รายการสิ่งที่ต้องทำ (ตาราง) |
| `backlogs` | Agile Product Backlog |
| `kanban` | Kanban Board (Todo/In Progress/Done/Blocked) |
| `mom` | รายงานการประชุม (MoM) |
| `sop` | Standard Operating Procedure |
| `slides` | โครงสร้าง Slide Presentation |
| `standup` | Daily Stand-up Report |
| `followup_email` | Email สรุปผลประชุม |
| `next_agenda` | วาระการประชุมครั้งถัดไป |
| `faq` | FAQ จากคำถาม-คำตอบในประชุม |
| `mindmap` | Mind Map (nested bullet) |

**Environment Variables:**
- `OPENAI_API_KEY` — API key ของ OpenAI (required)
- `OPENAI_API_BASE` — Custom endpoint (default: `https://api.openai.com/v1`)

**Output:** `<run_dir>/summaries/<task_name>.md` + `<task_name>.docx`

**CLI:**
```bash
python summarizer.py --run-dir output/runs/run_XXXXXXXX_XXXXXX --tasks all
python summarizer.py --run-dir output/runs/run_XXXXXXXX_XXXXXX --tasks executive_summary,action_items --custom-prompt "สรุปประเด็นสำคัญ"
```

---

## 5. Directory Structure

```
ETDA-thai-asr-pipeline/
├── .env                    # ⚠️ API Keys (NEVER commit) — HF_TOKEN, OPENAI_API_KEY, RAPIDAPI_KEY
├── .env.example            # Template สำหรับ .env
├── .gitignore              # ไม่ commit: .env, output/, downloads/, __pycache__/
├── AI_CONTEXT.md           # 📖 ไฟล์นี้
├── README.md               # Documentation ฉบับเต็ม
├── requirements.txt        # Python dependencies (ไม่รวม PyTorch)
├── install.cmd             # Windows installer สำหรับ Antigravity CLI (ไม่เกี่ยวกับ ASR)
│
├── main.py                 # 🧠 Core ML Pipeline Engine
├── pipeline_runner.py      # 🔄 Background Thread Executor + Orchestrator
├── job_state.py            # 📡 Thread-safe IPC State Manager
├── app.py                  # 🖥️ Gradio Web UI (port 7860)
├── mcp_server.py           # 🤖 MCP Server for AI Agents (port 8000)
├── downloader.py           # 📥 Universal Downloader (YouTube, GDrive, Facebook, TikTok)
├── summarizer.py           # 📝 LLM Summarizer (12 preset tasks)
│
└── output/                 # ผลลัพธ์ทั้งหมด (gitignored)
    ├── job_state.json      # IPC state file
    ├── runs/               # แต่ละ run มีโฟลเดอร์ของตัวเอง
    │   └── run_YYYYMMDD_HHMMSS/
    │       ├── metadata.json       # ข้อมูล run (file, duration, status, model)
    │       ├── preprocessed.wav    # เสียงหลัง preprocessing
    │       ├── transcript.json     # ผลถอดเสียง (JSON)
    │       ├── transcript.srt      # Subtitles (SRT)
    │       ├── transcript.vtt      # Subtitles (WebVTT)
    │       ├── transcript.txt      # Plain text
    │       └── summaries/          # ผลสรุปจาก LLM
    │           ├── executive_summary.md
    │           ├── executive_summary.docx
    │           └── ...
    └── uploads/            # ไฟล์ที่อัปโหลดผ่าน UI
```

---

## 6. Dependency Graph ระหว่างไฟล์

```
main.py ← (runtime import) ← pipeline_runner.py
                                    ↑
                            ┌───────┴────────┐
                            │                │
                         app.py        mcp_server.py
                            │                │
                            ├── subprocess ──┤
                            │                │
                    downloader.py   summarizer.py
                    
job_state.py ← (imported by) ← app.py, mcp_server.py, pipeline_runner.py

.env ← (loaded by python-dotenv) ← ทุก module ที่ต้องการ secrets
```

---

## 7. Environment Variables (.env)

| Variable | ใช้โดย | จำเป็น | คำอธิบาย |
|----------|--------|--------|----------|
| `HF_TOKEN` | pipeline_runner.py, main.py | ✅ ต้องมี | Hugging Face token สำหรับ download pyannote model |
| `OPENAI_API_KEY` | summarizer.py | ✅ ต้องมี (ถ้าใช้ summarizer) | OpenAI API key |
| `OPENAI_API_BASE` | summarizer.py | ❌ optional | Custom LLM endpoint (default: `https://api.openai.com/v1`) |
| `RAPIDAPI_KEY` | downloader.py | ✅ ต้องมี (ถ้าใช้ YouTube download) | RapidAPI key สำหรับ YouTube downloader |

---

## 8. วิธีรันระบบ (How to Run)

### ติดตั้ง:
```bash
# 1. สร้าง venv
python -m venv .venv && source .venv/bin/activate

# 2. ติดตั้ง PyTorch + CUDA (ต้องก่อน requirements.txt)
#    สำหรับ Blackwell/RTX 50 series ใช้ cu128, สำหรับ RTX 30/40 ใช้ cu124 ก็ได้
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. ติดตั้ง dependencies
pip install -r requirements.txt

# 4. ตั้งค่า .env
cp .env.example .env
# แก้ไข .env ใส่ API keys จริง
```

### รัน:
```bash
# Web UI (Gradio)
python app.py                    # → http://localhost:7860

# MCP Server (สำหรับ AI Agent)
python mcp_server.py             # → SSE at http://localhost:8000/sse

# CLI (ถอดเสียงโดยตรง)
python main.py input.wav -o output_dir/

# Summarizer (สร้างสรุป)
python summarizer.py --run-dir output/runs/run_XXXXXXXX_XXXXXX --tasks all

# YouTube Download (standalone)
python downloader.py "https://youtube.com/watch?v=XXXXXXXXXXX" -o output.wav
```

---

## 8.5 System Architecture Update (Phase 2: Persistent Model API)

The system has been refactored from a monolithic script to a **decoupled microservice architecture** to optimize VRAM utilization on Enterprise GPUs (e.g., NVIDIA DGX, A100, RTX 4090).

### Key Architectural Changes:

1. **Decoupled Inference**: Machine learning models (Pyannote for Diarization and Pathumma-Whisper for ASR) are no longer loaded and unloaded dynamically in `main.py`.

2. **Persistent API (`model_api.py`)**: A new FastAPI service runs continuously on port 8002, loading models into VRAM only once at startup (`@app.on_event("startup")`).

3. **HTTP Communication**: The orchestrator (`pipeline_runner.py` / `main.py`) now delegates heavy processing to the API via `requests.post("http://localhost:8002/pipeline", ...)`.

4. **Concurrency**: This allows the pipeline to handle multiple job requests efficiently without crashing the GPU (OOM) by relying on FastAPI's asynchronous request handling.

### Developer Rule:
> **⚠️ IMPORTANT**: When editing the AI pipeline, DO NOT add model loading logic (e.g., `transformers.pipeline` or `torch.load`) to `main.py` or `pipeline_runner.py`. All GPU-bound operations MUST remain isolated within `model_api.py`.

---

## 9. Performance Benchmarks (RTX 4090)

| Audio Duration | Total Time | Realtime Factor |
|---------------|------------|-----------------|
| ~3 min | ~3 min | ~1.0x |
| ~60 min | ~15 min | ~0.25x |

---

## 10. Design Decisions สำคัญ

1. **Chunked Processing** — ประมวลผลเสียงเป็น chunk 60 วินาที + overlap 2 วินาที พร้อม linear crossfade ป้องกัน RAM ล้น
2. **VRAM Cleanup** — หลัง diarization เสร็จ จะ `del model + gc.collect() + cuda.empty_cache() + cuda.synchronize()` เพื่อคืน VRAM ให้ ASR
3. **Segment Splitting** — Segment >25 วินาที ถูกแบ่งเท่าๆ กัน เพราะ Whisper limit ~30 วินาที
4. **PyTorch 2.6+ Patch** — Monkey-patch `torch.load` ใส่ `weights_only=False` เพื่อ compatibility กับ pyannote checkpoints
5. **Runtime Import** — `pipeline_runner.py` import จาก `main.py` ภายใน function เพื่อหลีกเลี่ยง circular dependency + lazy load ML libraries
6. **File-based IPC** — ใช้ `job_state.json` เป็น shared state ระหว่าง thread, process ต่างๆ แทน database
7. **pyannote pinned 3.x** — version 4.x ใช้ VRAM >9.5 GB ทำให้ไม่เหลือ VRAM พอสำหรับ ASR model

---

## 11. Known Issues / Bugs

| Issue | ตำแหน่ง | รายละเอียด |
|-------|---------|------------|
| NameError ใน CLI mode | `main.py` line 771-772 | `json_path`, `srt_path` ไม่ได้ define ใน `main()` — crash ถ้ารัน `python main.py` โดยตรง |
| (Resolved) README mismatch | `README.md` | แก้ไขชื่อไฟล์เป็น `downloader.py` ตรงกันหมดแล้ว |
| README output format overclaim | `README.md` | อ้าง .xlsx, .pptx, .canvas, .png แต่ summarizer จริงสร้างแค่ .md + .docx |
| install.cmd ไม่เกี่ยว | `install.cmd` | เป็น installer ของ Antigravity CLI ไม่เกี่ยวกับ ASR pipeline |

---

## 12. Output Formats

### transcript.json Schema:
```json
[
  {
    "speaker": "SPEAKER_00",
    "start": 0.0,
    "end": 5.5,
    "text": "สวัสดีครับ..."
  }
]
```

### transcript.srt Format:
```
1
00:00:00,000 --> 00:00:05,500
[SPEAKER_00] สวัสดีครับ...
```

### metadata.json Schema:
```json
{
  "file_name": "meeting.wav",
  "source_url": null,
  "audio_duration": 180.5,
  "audio_duration_fmt": "3m 0s",
  "model": "nectec/Pathumma-whisper-th-large-v3",
  "status": "completed",
  "created_at": "2026-07-13T05:00:00",
  "completed_at": "2026-07-13T05:03:00",
  "owner": "webui",
  "error": null
}
```

---

## 13. สำหรับ AI Agent ที่ใช้ MCP

เชื่อมต่อ MCP Server ที่ `http://localhost:8000/sse` (SSE transport)

**Workflow ทั่วไป:**
1. `upload_audio` หรือ `start_transcription` หรือ `transcribe_url` → เริ่ม pipeline
2. `check_status` → poll จนเสร็จ
3. `get_transcript(format="srt")` → อ่าน transcript
4. `summarize_run(tasks=["executive_summary", "action_items"])` → สร้างสรุป
5. `get_summary_files` → ดูผลลัพธ์สรุป

---

*ไฟล์นี้สร้างอัตโนมัติเพื่อให้ AI อ่านแค่ไฟล์เดียวแล้วเข้าใจทั้งโปรเจกต์*
