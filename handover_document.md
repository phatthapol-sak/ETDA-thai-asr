# 📋 เอกสารส่งมอบโครงการ (Handover Document)

## Thai ASR & Speaker Diarization Pipeline

> **หน่วยงาน:** สำนักงานพัฒนาธุรกรรมทางอิเล็กทรอนิกส์ (ETDA)  
> **วันที่ส่งมอบ:** 31 กรกฎาคม 2569  
> **จัดทำโดย:** นักศึกษาฝึกงาน — ฝ่ายพัฒนาระบบ  
> **เวอร์ชัน:** 1.0

---

## สารบัญ

1. [ภาพรวมโครงการ (Project Overview)](#1-ภาพรวมโครงการ-project-overview)
2. [สถาปัตยกรรมระบบ (System Architecture)](#2-สถาปัตยกรรมระบบ-system-architecture)
3. [ทรัพยากรระบบ (System Assets)](#3-ทรัพยากรระบบ-system-assets)
4. [การตั้งค่าที่จำเป็น (Configuration)](#4-การตั้งค่าที่จำเป็น-configuration)
5. [คู่มือการรันระบบ (Operations Guide)](#5-คู่มือการรันระบบ-operations-guide)
6. [ข้อเสนอแนะเพื่อการพัฒนาต่อยอด (Future Work)](#6-ข้อเสนอแนะเพื่อการพัฒนาต่อยอด-future-work)

---

## 1. ภาพรวมโครงการ (Project Overview)

### คำอธิบายโครงการ

**Thai ASR & Speaker Diarization Pipeline** เป็นระบบ Enterprise-grade สำหรับประมวลผลไฟล์เสียง/วิดีโอ โดยมีความสามารถหลัก 3 ด้าน:

| ความสามารถ | รายละเอียด | เทคโนโลยี |
|-----------|-----------|-----------|
| **Speaker Diarization** | แยกแยะผู้พูดแต่ละคนในไฟล์เสียง | Pyannote.audio 3.3.2 (Remote DGX) |
| **Speech-to-Text (ASR)** | ถอดเสียงภาษาไทยเป็นข้อความ | Pathumma-Whisper-th-large-v3 via vLLM (Remote DGX) |
| **AI Summarization** | สรุปเนื้อหา, สร้างรายงาน, Action Items | OpenAI GPT-4o-mini |

ระบบรองรับการ input หลายรูปแบบ: อัปโหลดไฟล์เสียงโดยตรง, URL จาก YouTube / Google Drive / TikTok, และ direct download links

### สถาปัตยกรรมหลักที่ปรับปรุงล่าสุด

โครงการได้รับการอัปเกรดเป็น **Stateless Cloud-Native Architecture** ประกอบด้วย 2 หลักการสำคัญ:

1. **Stateless VM Execution** — เครื่อง VM ทำหน้าที่เป็น **Processing Gateway ชั่วคราว** เท่านั้น ไม่เก็บข้อมูลถาวรบน disk หลังประมวลผลเสร็จ ระบบจะลบไฟล์ทั้งหมดออกจาก VM ทันที (Aggressive Garbage Collection ผ่าน `shutil.rmtree`)
2. **S3 Single Source of Truth (SSOT)** — AWS S3 (หรือ S3-compatible storage เช่น DigitalOcean Spaces) เป็นแหล่งจัดเก็บข้อมูลหลักเพียงแหล่งเดียว ไฟล์ transcript, metadata, และ media ทั้งหมดถูก upload ไปยัง S3 โดยอัตโนมัติ

---

## 2. สถาปัตยกรรมระบบ (System Architecture)

### แผนภาพสถาปัตยกรรม

```mermaid
graph TB
    subgraph VM["VM Server (168.144.96.55)"]
        subgraph Docker["Docker Compose Network"]
            WEB["web-ui<br/>Gradio App<br/>Port 7860"]
            MCP["mcp-server<br/>AI Agent Connector<br/>Port 8000"]
            API["model-api<br/>FastAPI Gateway<br/>Port 8002<br/>(Internal Only)"]
        end
    end

    subgraph DGX["NVIDIA DGX Supercomputer"]
        WHISPER["vLLM Whisper Endpoint<br/>Port 7898"]
        PYANNOTE["Pyannote Diarization<br/>Port 7899"]
    end

    subgraph CLOUD["Cloud Storage (S3)"]
        S3["S3 Bucket<br/>runs/{run_id}/media/<br/>runs/{run_id}/transcripts/"]
    end

    USER["👤 ผู้ใช้งาน"] -->|"HTTP :7860"| WEB
    AGENT["🤖 AI Agent"] -->|"SSE :8000"| MCP

    WEB -->|"HTTP (Internal)"| API
    MCP -->|"HTTP (Internal)"| API
    API -->|"HTTP POST"| WHISPER
    API -->|"HTTP POST"| PYANNOTE

    WEB -->|"Upload & Fetch"| S3
    MCP -->|"Upload & Fetch"| S3
    S3 -->|"Presigned URL<br/>Streaming"| WEB
```

### การทำงานของ Stateless Pipeline

```mermaid
sequenceDiagram
    participant User as ผู้ใช้งาน
    participant WebUI as Web UI (Gradio)
    participant API as Model API Gateway
    participant DGX as DGX Supercomputer
    participant S3 as S3 Cloud Storage

    User->>WebUI: อัปโหลดไฟล์เสียง
    WebUI->>API: 1. Preprocess (Denoise)
    API-->>WebUI: เสียงที่ clean แล้ว

    WebUI->>API: 2. Diarize (แยกผู้พูด)
    API->>DGX: Forward to Pyannote (:7899)
    DGX-->>API: Speaker Segments
    API-->>WebUI: Segments JSON

    WebUI->>API: 3. Transcribe (ถอดเสียง)
    API->>DGX: Forward to vLLM Whisper (:7898)
    DGX-->>API: Transcribed Text
    API-->>WebUI: Results

    WebUI->>S3: 4. Upload ผลลัพธ์ทั้งหมด
    Note over WebUI: 5. shutil.rmtree()<br/>ลบไฟล์ local ทั้งหมด

    User->>WebUI: ดูผลลัพธ์ย้อนหลัง
    WebUI->>S3: Fetch job history
    S3-->>WebUI: Presigned URL (streaming)
```

### รายละเอียด Service แต่ละตัว

| Service | Container Name | Port | หน้าที่ | การเข้าถึง |
|---------|---------------|------|--------|-----------|
| **web-ui** | `asr_web_ui` | `7860` | หน้าเว็บสำหรับผู้ใช้งาน (Gradio) | ✅ เปิดให้ภายนอก |
| **mcp-server** | `asr_mcp_server` | `8000` | ตัวเชื่อม AI Agent (FastMCP/SSE) | ✅ เปิดให้ภายนอก |
| **model-api** | `asr_model_api` | `8002` | API Gateway ส่งต่องานไปยัง DGX | 🔒 Internal เท่านั้น |

> [!IMPORTANT]
> **model-api** ไม่ expose port ออกภายนอก Docker network — สื่อสารได้เฉพาะระหว่าง containers ภายในเท่านั้น เพื่อความปลอดภัย

### การออกแบบ Zero-Local-Footprint

ระบบถูกออกแบบให้ VM **ไม่เก็บข้อมูลถาวรใดๆ** บน disk:

1. **ระหว่างประมวลผล** — ไฟล์ถูกเก็บชั่วคราวใน `output/runs/{run_id}/`
2. **หลังประมวลผลเสร็จ** — `s3_uploader.py` อัปโหลดทุกไฟล์ไปยัง S3
3. **หลัง Upload สำเร็จ** — `shutil.rmtree()` ลบ run directory ทั้งหมดทันที
4. **การดูข้อมูลย้อนหลัง** — Web UI และ MCP Server ดึงข้อมูลจาก S3 โดยตรง
5. **การ Stream สื่อ** — ใช้ **Boto3 Presigned URL** สร้าง temporary link (หมดอายุ 1 ชั่วโมง) สำหรับ streaming เสียง/วิดีโอจาก S3 ลงหน้าเว็บโดยตรง ไม่ต้อง download มาเก็บที่ VM

### Edge Case Recovery

ในกรณีที่ผู้ใช้สั่ง AI Summarizer หลังจากไฟล์ local ถูกลบไปแล้ว ระบบจะ **ดึง transcript กลับมาจาก S3 โดยอัตโนมัติ** แล้วดำเนินการต่อได้ทันที

---

## 3. ทรัพยากรระบบ (System Assets)

### เซิร์ฟเวอร์

| รายการ | รายละเอียด |
|--------|-----------|
| **VM Server IP** | `168.144.96.55` |
| **Web UI URL** | `http://168.144.96.55:7860` |
| **MCP Server URL** | `http://168.144.96.55:8000/sse` |
| **Operating System** | Ubuntu 22.04 (Docker Container) |
| **Base Image** | `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` |
| **Python Version** | 3.10 |
| **Container User** | `appuser` (UID 1000, non-root) |

### Source Code Repository

Source code ของโครงการนี้อยู่ใน Git repository:

```
📂 ETDA-thai-asr-pipeline/
├── app.py                  # Web UI (Gradio) — Port 7860
├── mcp_server.py           # MCP Server สำหรับ AI Agent — Port 8000
├── model_api.py            # Model API Gateway (FastAPI) — Port 8002
├── pipeline_runner.py      # Background Thread Executor
├── s3_uploader.py          # S3 Object Storage Engine
├── summarizer.py           # LLM Post-processing (Summary, MoM, Action Items)
├── downloader.py           # Universal Media Downloader (YouTube, GDrive, Direct)
├── job_state.py            # Thread-safe State Management (IPC)
├── utils.py                # Centralized Input Validation & Security Utilities
├── docker-compose.yml      # Docker Orchestration (3 Services)
├── Dockerfile              # Container Definition (CUDA 12.4)
├── requirements.txt        # Python Dependencies
├── tests/                  # System Verification Scripts
│   └── test_remote_pipeline.py
└── archive/                # Deprecated/Legacy Scripts (ห้ามใช้ใน Production)
```

### Docker Services

```yaml
Services:
  model-api:    asr_model_api     # Internal Only (ไม่ expose port)
  web-ui:       asr_web_ui        # Port 7860 → ผู้ใช้งาน
  mcp-server:   asr_mcp_server    # Port 8000 → AI Agent
```

---

## 4. การตั้งค่าที่จำเป็น (Configuration)

> [!CAUTION]
> 🚨 **ข้อจำกัดด้านความปลอดภัย:** ห้ามบันทึก API Keys, Secret Keys, หรือ Passwords ลงใน source code หรือเอกสารนี้โดยเด็ดขาด ค่า secrets ทั้งหมดต้องถูกตั้งค่าในไฟล์ `.env` บนเซิร์ฟเวอร์โดยตรง ซึ่งไฟล์ `.env` ถูกระบุไว้ใน `.gitignore` และจะไม่ถูก commit ขึ้น repository

### ไฟล์ `.env` — Environment Variables

คัดลอกจาก `.env.example` แล้วกรอกค่าจริง:

```bash
cp .env.example .env
nano .env
```

### ตาราง Environment Variables ทั้งหมด

#### กลุ่มที่ 1: DGX Remote Inference (จำเป็น)

| ตัวแปร | คำอธิบาย | ตัวอย่างรูปแบบ |
|--------|---------|--------------|
| `WHISPER_BASE_URL` | URL ของ vLLM Whisper Endpoint บน DGX | `http://<DGX_IP>:7898/v1` |
| `WHISPER_API_KEY` | API Key สำหรับ Whisper Endpoint | *(ตั้งค่าในไฟล์ .env)* |
| `WHISPER_MODEL` | ชื่อโมเดล ASR | `whisper-pathumma` |
| `WHISPER_LANGUAGE` | ภาษาเป้าหมาย | `th` |
| `DIARIZATION_BASE_URL` | URL ของ Pyannote Service บน DGX | `http://<DGX_IP>:7899` |
| `REQUEST_TIMEOUT` | Timeout (วินาที) สำหรับ DGX requests | `1800` |

#### กลุ่มที่ 2: LLM & External APIs (จำเป็น)

| ตัวแปร | คำอธิบาย | หมายเหตุ |
|--------|---------|---------|
| `OPENAI_API_KEY` | API Key สำหรับ OpenAI (ใช้ใน summarizer.py) | *(ตั้งค่าในไฟล์ .env)* |
| `HF_TOKEN` | Hugging Face Token สำหรับ gated models | *(ตั้งค่าในไฟล์ .env)* |
| `RAPIDAPI_KEY` | API Key สำหรับ YouTube Downloader | *(ตั้งค่าในไฟล์ .env)* |

#### กลุ่มที่ 3: S3 Cloud Storage (จำเป็นสำหรับ Stateless Architecture)

| ตัวแปร | คำอธิบาย | ตัวอย่างรูปแบบ |
|--------|---------|--------------|
| `S3_ENDPOINT_URL` | API Endpoint ของ S3-compatible storage | `https://sfo3.digitaloceanspaces.com` |
| `S3_REGION` | Region ของ bucket | `sfo3` |
| `S3_BUCKET` | ชื่อ bucket | `my-asr-bucket` |
| `S3_ACCESS_KEY` | Access Key ID | *(ตั้งค่าในไฟล์ .env)* |
| `S3_SECRET_KEY` | Secret Access Key | *(ตั้งค่าในไฟล์ .env)* |

#### กลุ่มที่ 4: Application Settings (ไม่บังคับ)

| ตัวแปร | คำอธิบาย | ค่า Default |
|--------|---------|-----------|
| `MODEL_API_URL` | URL ของ Model API Server | `http://model-api:8002` (Auto-set ใน Docker) |
| `GRADIO_USERNAME` | Username สำหรับ login หน้าเว็บ | *(ว่าง = ไม่ต้อง login)* |
| `GRADIO_PASSWORD` | Password สำหรับ login หน้าเว็บ | *(ว่าง = ไม่ต้อง login)* |
| `GRADIO_SHARE` | เปิด Gradio Share Link | `false` |

> [!TIP]
> ตั้งค่า `GRADIO_USERNAME` และ `GRADIO_PASSWORD` เพื่อเปิดใช้งานระบบ Authentication บนหน้าเว็บ — แนะนำให้ตั้งค่าเสมอในสภาพแวดล้อม Production

---

## 5. คู่มือการรันระบบ (Operations Guide)

### 5.1 การ Deploy ครั้งแรก

```bash
# 1. Clone repository และตั้งค่า environment
git clone <repository-url>
cd ETDA-thai-asr-pipeline
cp .env.example .env
nano .env  # กรอกค่า secrets ทั้งหมด

# 2. Build Docker Images และ Start ระบบ
docker compose up -d --build
```

### 5.2 คำสั่งปฏิบัติงานประจำวัน

| การดำเนินการ | คำสั่ง |
|-------------|--------|
| **เริ่มระบบ** | `docker compose up -d` |
| **หยุดระบบ** | `docker compose down` |
| **รีสตาร์ทระบบ** | `docker compose restart` |
| **รีสตาร์ท service เดียว** | `docker compose restart web-ui` |
| **ดู logs ทั้งหมด** | `docker compose logs -f` |
| **ดู logs เฉพาะ service** | `docker compose logs -f web-ui` |
| **ดูสถานะ containers** | `docker compose ps` |
| **Build ใหม่หลังแก้โค้ด** | `docker compose up -d --build` |
| **ลบ containers + images** | `docker compose down --rmi all` |

### 5.3 การตรวจสอบ Health

```bash
# ตรวจสอบ Health ของ Model API
curl -f http://localhost:8002/health

# ตรวจสอบการเชื่อมต่อ DGX
docker compose exec web-ui python tests/test_remote_pipeline.py --models
```

### 5.4 ลำดับการ Start ของ Services

```
model-api (start) → healthcheck ผ่าน → web-ui (start)
                                     → mcp-server (start)
```

> [!NOTE]
> `web-ui` และ `mcp-server` จะรอจนกว่า `model-api` ผ่าน healthcheck ก่อนจึงจะเริ่มทำงาน (`condition: service_healthy`) เพื่อป้องกัน timeout errors ขณะ start

---

## 6. ข้อเสนอแนะเพื่อการพัฒนาต่อยอด (Future Work)

> เรียงตามลำดับความสำคัญ — รายการแรกควรดำเนินการก่อน

### 6.1 ⚠️ Known Limitations ที่ยังไม่ได้ทดสอบ

> [!WARNING]
> รายการด้านล่างนี้เป็นส่วนที่ได้ implement ไว้แล้วในโค้ด แต่**ยังไม่ผ่านการทดสอบ**บน Production environment ทีมวิศวกรรมควรทดสอบและ verify ก่อนนำไปใช้งานจริง

| หมวด | รายละเอียด | ไฟล์ที่เกี่ยวข้อง |
|------|-----------|-----------------|
| **Security: Input Validation** | ระบบ `validate_run_id()` และ `safe_run_dir()` ที่ป้องกัน Path Traversal ใน MCP Server — implement แล้วแต่ยังไม่มี unit test ครอบคลุม | `utils.py`, `mcp_server.py` |
| **Security: XSS Protection** | การ escape HTML metadata (jid, filename, source_url) ใน Gradio UI — ยังไม่ได้ทดสอบกับ edge case ของ malicious input | `app.py` |
| **Security: S3 Key Injection** | การ validate S3 key ใน `get_presigned_url()` และ `fetch_transcript_from_s3()` — ยังไม่ได้ทดสอบกับ S3-compatible storage ทุกเจ้า | `s3_uploader.py` |
| **Architecture: Atomic Writes** | การใช้ `os.replace()` สำหรับ atomic file writes ใน `job_state.py` — ยังไม่ได้ทดสอบ race condition จริงระหว่าง containers | `job_state.py` |
| **Architecture: Non-Daemon Thread** | การเปลี่ยน pipeline thread เป็น non-daemon + `atexit` handler — ยังไม่ได้ทดสอบ graceful shutdown scenario | `pipeline_runner.py` |
| **Authentication: Gradio Auth** | ระบบ login ผ่าน `GRADIO_USERNAME` / `GRADIO_PASSWORD` — ยังไม่ได้ทดสอบบน Docker deployment | `app.py`, `.env.example` |

**ข้อเสนอ:** เขียน **Integration Test Suite** ครอบคลุมรายการข้างต้น โดยเฉพาะ:
- Test path traversal payloads เช่น `../../etc/passwd`, `..\..\windows`
- Test concurrent access จากหลาย containers ด้วย `docker compose scale`
- Test graceful shutdown ด้วย `docker compose stop` ระหว่าง S3 upload

### 6.2 📦 การ Upload Summary Files ขึ้น S3

**สถานะปัจจุบัน:** เมื่อผู้ใช้สั่ง AI Summarizer (ผ่าน Web UI หรือ MCP Server) ไฟล์ summary ที่ถูกสร้างขึ้น (เช่น `executive_summary.md`, `action_items.docx`) จะถูกเก็บไว้ใน **local directory** ของ VM (`output/runs/{run_id}/summaries/`) โดยใน MCP flow (`mcp_server.py`) ได้เพิ่มการ upload ไปยัง S3 + cleanup แล้ว แต่ใน **Web UI flow** (`app.py`) ยังเก็บไว้ local เท่านั้น

**ข้อเสนอ:** ปรับปรุงให้ summary files ถูก upload ขึ้น S3 ในทุก flow เพื่อรักษาหลักการ Stateless VM:
- เพิ่ม `upload_run_to_s3()` หลังจาก summarizer ทำงานเสร็จใน `app.py` (ฟังก์ชัน `run_ai_summarizer()`)
- เพิ่ม `shutil.rmtree()` cleanup ใน `finally` block
- เพิ่ม S3 prefix `runs/{run_id}/summaries/` ในการ list/fetch summaries จาก S3 ใน Web UI
- ตรวจสอบว่า `get_summary_files()` ใน MCP Server สามารถ fallback ดึงจาก S3 ได้เมื่อ local ถูกลบไปแล้ว

### 6.3 🔁 ลด Redundant File Transfer ระหว่าง Containers

**สถานะปัจจุบัน:** ในสถาปัตยกรรมปัจจุบัน `web-ui` และ `model-api` เป็นคนละ Docker container ทำให้ต้องส่งไฟล์เสียงผ่าน HTTP ทุกขั้นตอน — **ไฟล์เดียวกันถูก upload ซ้ำอย่างน้อย 5 ครั้ง** ต่อ 1 job:

```
ผู้ใช้ ──upload──▶ web-ui ──upload #1──▶ model-api (/preprocess)
                   web-ui ◀──stream──── model-api (WAV กลับมา)
                   web-ui ──upload #2──▶ model-api (/diarize)
                                        model-api ──upload #3──▶ DGX:7899
                   web-ui ──upload #4──▶ model-api (/transcribe)
                                        model-api ──upload #5~N──▶ DGX:7898 (ทีละ chunk)
```

**ผลกระทบ:**
- เพิ่ม Latency โดยไม่จำเป็น โดยเฉพาะไฟล์เสียงขนาดใหญ่ (>100 MB)
- ใช้ bandwidth ภายใน Docker network มากเกินไป
- model-api ต้อง save temp file ทุกครั้งที่รับไฟล์ แล้วลบทิ้ง

**ข้อเสนอ (เลือกแนวทางใดแนวทางหนึ่ง):**

| แนวทาง | รายละเอียด | ความซับซ้อน |
|--------|-----------|------------|
| **A. Shared Volume** | Mount volume ร่วมกันระหว่าง `web-ui` และ `model-api` ใน `docker-compose.yml` แล้วส่งแค่ **file path** แทน upload ไฟล์ | ต่ำ |
| **B. ใช้ `/pipeline` Endpoint** | `model_api.py` มี endpoint `/pipeline` ที่รัน Preprocess → Diarize → Transcribe ในรอบเดียวอยู่แล้ว — ปรับ `pipeline_runner.py` ให้เรียก endpoint เดียวแทน 3 ครั้ง | ปานกลาง |
| **C. Stream จาก S3** | Upload ไฟล์ต้นฉบับขึ้น S3 ก่อน แล้วให้ model-api และ DGX ดึงจาก S3 Presigned URL แทน HTTP upload | สูง |

> [!TIP]
> **แนวทาง A (Shared Volume)** เป็นวิธีที่ง่ายและมีผลกระทบน้อยที่สุด — แค่เพิ่ม volume ใน `docker-compose.yml` และเปลี่ยนจากส่งไฟล์เป็นส่ง path

### 6.4 💰 การตั้งค่า S3 Lifecycle Rule เพื่อลดค่าใช้จ่าย

**สถานะปัจจุบัน:** ไฟล์ media และ transcript ถูกเก็บใน S3 โดยไม่มีนโยบายลบอัตโนมัติ  
**ข้อเสนอ:** ตั้งค่า **S3 Lifecycle Policy** ดังนี้:

| Prefix | Action | ระยะเวลา | เหตุผล |
|--------|--------|---------|--------|
| `runs/*/media/` | **Delete** | 30 วัน | ไฟล์เสียง/วิดีโอ มีขนาดใหญ่ ใช้ storage สูง |
| `runs/*/transcripts/` | **Keep** | ถาวร | ไฟล์ transcript มีขนาดเล็ก เป็นข้อมูลสำคัญ |

วิธีตั้งค่า (DigitalOcean Spaces / AWS S3):
```
Bucket → Management → Lifecycle Rules
  → Rule: "Auto-delete media after 30 days"
  → Prefix: runs/*/media/
  → Action: Expiration → 30 days
```

### 6.5 🔐 ระบบ Authentication & Authorization ระดับ Enterprise

**สถานะปัจจุบัน:** รองรับ Basic Auth ผ่าน environment variables (username/password)  
**ข้อเสนอ:** Implement ระบบ Authentication ที่สมบูรณ์:
- เชื่อมต่อกับ **LDAP/Active Directory** ขององค์กร
- รองรับ **Single Sign-On (SSO)** ผ่าน OAuth 2.0 / OIDC
- แบ่ง Permission ตาม role (Admin, Transcriber, Viewer)
- เพิ่ม Audit Log สำหรับการใช้งานทุกครั้ง

### 6.6 📊 Multi-Job Queue & Concurrency

**สถานะปัจจุบัน:** ระบบรองรับ 1 job ต่อครั้ง (Single-Job Design เพื่อป้องกัน GPU OOM)  
**ข้อเสนอ:** หากต้องการรองรับหลาย jobs พร้อมกันในอนาคต:
- เปลี่ยนจาก `job_state.json` (single job) ไปเป็น **Redis** หรือ **PostgreSQL** สำหรับ job queue
- Implement **Celery** + **Redis** สำหรับ distributed task queue
- เพิ่ม Priority Queue เพื่อจัดลำดับความสำคัญของ jobs

### 6.7 🎨 การย้าย Frontend ไปยัง Framework เฉพาะทาง

**สถานะปัจจุบัน:** หน้าเว็บใช้ Gradio ซึ่งเหมาะสำหรับ Rapid Prototyping  
**ข้อเสนอ:** Migrate ไปยัง **React** หรือ **Next.js** เพื่อ:
- ออกแบบ UI/UX ที่ซับซ้อนและสวยงามมากขึ้น
- รองรับ Role-based Access Control (RBAC)
- เพิ่มความสามารถ real-time updates ผ่าน WebSocket
- สร้าง Dashboard สำหรับ Analytics และ Usage Monitoring

---

## 📎 ภาคผนวก

### ข้อกำหนดสำคัญที่ต้องปฏิบัติตาม

1. **Diarization Payload Key:** ชื่อ field ในการส่งไฟล์เสียงไปยัง Pyannote service **ต้องเป็น `"audio"` เท่านั้น** ห้ามเปลี่ยนแปลง
2. **PyTorch Version:** ต้องติดตั้ง `torch==2.4.1+cu124` **แยกต่างหาก** ก่อน `pip install -r requirements.txt` เพื่อป้องกัน CUDA version mismatch
3. **Pyannote Version:** ต้องใช้ `pyannote.audio==3.3.2` (3.x) เท่านั้น — **pyannote 4.x จะทำให้ VRAM spike เกิน 9.5 GB**
4. **Container Security:** Docker container รันภายใต้ user `appuser` (non-root, UID 1000) เสมอ

### เอกสารอ้างอิงในโครงการ

| ไฟล์ | คำอธิบาย |
|------|---------|
| `README.md` | คู่มือใช้งานและ Quick Start Guide |
| `.env.example` | Template ตัวแปร Environment (ไม่มีค่าจริง) |
| `tests/test_remote_pipeline.py` | Script ทดสอบการเชื่อมต่อ DGX |

---

