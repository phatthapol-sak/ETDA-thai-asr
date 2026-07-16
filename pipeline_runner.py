#!/usr/bin/env python3
"""Pipeline Runner — Shared background executor for the ASR pipeline.

Used by both app.py (Web UI) and mcp_server.py (MCP Server) to avoid
code duplication. Runs the full pipeline in a background thread and
updates job_state.json for real-time progress tracking.

Each run creates:
    output/runs/run_YYYYMMDD_HHMMSS/
        ├── metadata.json        # Job metadata (owner, status, duration, …)
        ├── preprocessed.wav
        ├── transcript.json
        └── transcript.srt
"""

from __future__ import annotations

import gc
import json
import os
import requests
import time
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from job_state import (
    is_canceled,
    set_canceled,
    set_completed,
    set_error,
    set_started,
    update_state,
)

# ── Output directory constants ─────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
OUTPUT_BASE = BASE_DIR / "output"
RUNS_DIR = OUTPUT_BASE / "runs"
UPLOADS_DIR = OUTPUT_BASE / "uploads"

MODEL_API_URL = os.environ.get("MODEL_API_URL", "http://localhost:8002")
ASR_MODEL_NAME = "nectec/Pathumma-whisper-th-large-v3"


def ensure_dirs() -> None:
    """Create the output directory structure if it doesn't exist."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def make_run_dir() -> Path:
    """Create and return a new timestamped run directory."""
    ensure_dirs()
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ── Advanced settings dataclass ────────────────────────────────────

@dataclass
class PipelineSettings:
    """All configurable pipeline parameters."""
    # General
    batch_size: int = 1
    skip_preprocess: bool = False

    # Audio preprocessing
    prop_decrease: float = 0.6
    stationary_noise: bool = True

    # Diarization
    min_speakers: int | None = None
    max_speakers: int | None = None


# ── Metadata helpers ───────────────────────────────────────────────

def _get_audio_duration(file_path: str | Path) -> float:
    """Get audio file duration in seconds without loading entire file."""
    try:
        import soundfile as sf
        info = sf.info(str(file_path))
        return info.duration
    except Exception:
        try:
            import subprocess
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format=duration", "-of",
                 "default=noprint_wrappers=1:nokey=1", str(file_path)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            return float(result.stdout)
        except Exception:
            return 0.0


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds <= 0:
        return "unknown"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


def save_metadata(run_dir: Path, **fields) -> dict:
    """Create or update metadata.json in a run directory."""
    meta_path = run_dir / "metadata.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    meta.update(fields)
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta


def load_metadata(run_dir: Path) -> dict:
    """Load metadata.json from a run directory."""
    meta_path = run_dir / "metadata.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def list_all_jobs() -> list[dict]:
    """Scan all runs and return metadata for the History table.

    Returns a list of dicts sorted by newest first.
    """
    jobs: list[dict] = []
    if not RUNS_DIR.is_dir():
        return jobs

    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir() or not d.name.startswith("run_"):
            continue

        meta = load_metadata(d)

        # Fallback for runs created before metadata.json existed
        if not meta:
            # Parse timestamp from folder name
            try:
                ts = d.name.replace("run_", "")
                created = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
            except (IndexError, ValueError):
                created = d.name
            has_json = (d / "transcript.json").is_file()
            meta = {
                "job_id": d.name,
                "status": "completed" if has_json else "unknown",
                "audio_filename": "—",
                "audio_duration": "—",
                "model_used": ASR_MODEL_NAME,
                "created_at": created,
                "owner": "—",
            }

        meta["path"] = str(d)
        meta.setdefault("job_id", d.name)
        jobs.append(meta)

    return jobs


# ── State callback helpers ─────────────────────────────────────────

def _make_state_callback(phase: str, pct_start: int, pct_end: int):
    """Create a state_callback for a specific phase that maps sub-progress
    to a global progress percentage range [pct_start, pct_end].

    Returns True if the job has been canceled.
    """
    def callback(message: str, sub_pct: int) -> bool:
        global_pct = pct_start + int((pct_end - pct_start) * sub_pct / 100)
        update_state(
            progress_message=f"{phase}: {message}",
            progress_pct=min(global_pct, pct_end),
        )
        return is_canceled()
    return callback


# ── Core pipeline runner ───────────────────────────────────────────

def run_pipeline(
    file_path: str,
    settings: PipelineSettings | None = None,
    owner: str = "system",
    source_url: str = "",
    source_metadata: dict = None,
) -> None:
    """Run the full ASR pipeline with state updates and metadata tracking.

    This function is designed to be called in a background thread.
    It updates job_state.json at each phase so both the Web UI and
    MCP server can track progress.
    """
    from main import (
        PipelineCancelled,
        save_json,
        save_srt,
        save_vtt,
        save_txt,
        TARGET_SR,
    )

    if settings is None:
        settings = PipelineSettings()

    run_dir = None

    try:
        run_dir = make_run_dir()
        set_started(str(run_dir))
        
        input_path = Path(file_path).resolve()
        audio_filename = input_path.name
        
        import shutil
        original_saved_path = run_dir / input_path.name
        try:
            shutil.copy2(input_path, original_saved_path)
        except Exception:
            pass
        
        # ── Create metadata.json ───────────────────────────────────
        audio_dur = _get_audio_duration(input_path)
        file_size_bytes = input_path.stat().st_size
        file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
        started_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        save_metadata(
            run_dir,
            job_id=run_dir.name,
            status="processing",
            audio_filename=audio_filename,
            original_file_name=input_path.name,
            audio_duration=_format_duration(audio_dur),
            audio_duration_seconds=round(audio_dur, 1),
            file_size_mb=file_size_mb,
            model_used=ASR_MODEL_NAME,
            created_at=started_time,
            started_at=started_time,
            owner=owner,
            source_url=source_url,
            source_metadata=source_metadata or {},
            settings=asdict(settings),
        )

        clean_audio = run_dir / "preprocessed.wav"
        json_path = run_dir / "transcript.json"
        srt_path = run_dir / "transcript.srt"
        vtt_path = run_dir / "transcript.vtt"
        txt_path = run_dir / "transcript.txt"

        # ── Phase 1: Preprocessing ─────────────────────────────────
        t_start = time.time()
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
            
        update_state(
            phase="Preprocessing",
            progress_message="Sending audio to API for preprocessing...",
            progress_pct=10,
        )
        
        try:
            with open(str(input_path), "rb") as f:
                pre_resp = requests.post(
                    f"{MODEL_API_URL}/preprocess",
                    files={"audio": (input_path.name, f)},
                    data={
                        "run_dir": str(run_dir),
                        "skip_preprocess": str(settings.skip_preprocess).lower(),
                        "prop_decrease": str(settings.prop_decrease),
                        "stationary_noise": str(settings.stationary_noise).lower(),
                    },
                    timeout=3600,
                )
            pre_resp.raise_for_status()
            with open(clean_audio, "wb") as f:
                f.write(pre_resp.content)
        except requests.exceptions.RequestException as e:
            detail = getattr(e.response, "text", str(e))[:500] if hasattr(e, "response") else str(e)
            raise RuntimeError(f"Preprocessing API error: {detail}")

        # ── Phase 2: Diarization ───────────────────────────────────
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
            
        update_state(
            phase="Diarization",
            progress_message="Running speaker diarization on GPU...",
            progress_pct=30,
        )
        
        try:
            with open(str(clean_audio), "rb") as f:
                dia_resp = requests.post(
                    f"{MODEL_API_URL}/diarize",
                    files={"audio": (clean_audio.name, f)},
                    data={
                        "run_dir": str(run_dir),
                        "min_speakers": str(settings.min_speakers or 0),
                        "max_speakers": str(settings.max_speakers or 0),
                    },
                    timeout=3600,
                )
            dia_resp.raise_for_status()
            segments_json = dia_resp.json().get("segments", [])
        except requests.exceptions.RequestException as e:
            detail = getattr(e.response, "text", str(e))[:500] if hasattr(e, "response") else str(e)
            raise RuntimeError(f"Diarization API error: {detail}")

        if not segments_json:
            raise RuntimeError("No speaker segments detected.")

        update_state(
            phase="Diarization",
            progress_message=f"Diarization complete — {len(segments_json)} segments.",
            progress_pct=50,
        )

        # ── Phase 3: ASR ───────────────────────────────────────────
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
            
        update_state(
            phase="ASR",
            progress_message=f"Transcribing {len(segments_json)} segments on GPU...",
            progress_pct=60,
        )
        
        try:
            with open(str(clean_audio), "rb") as f:
                asr_resp = requests.post(
                    f"{MODEL_API_URL}/transcribe",
                    files={"audio": (clean_audio.name, f)},
                    data={
                        "run_dir": str(run_dir),
                        "segments": json.dumps(segments_json),
                        "batch_size": str(settings.batch_size),
                    },
                    timeout=3600,
                )
            asr_resp.raise_for_status()
            api_data = asr_resp.json()
            results = api_data["results"]
            transcribe_time = api_data.get("elapsed_seconds", 0)
        except requests.exceptions.RequestException as e:
            detail = getattr(e.response, "text", str(e))[:500] if hasattr(e, "response") else str(e)
            raise RuntimeError(f"ASR API error: {detail}")
        
        api_total = time.time() - t_start
        
        # ── Process API Response ─────────────────────────────────
        update_state(
            phase="Output",
            progress_message="API processing complete. Saving outputs...",
            progress_pct=90,
        )
        
        # Calculate realtime factor
        if audio_dur and audio_dur > 0 and api_total > 0:
            realtime_factor = round(audio_dur / api_total, 2)
        else:
            realtime_factor = 0.0

        # ── Phase 4: Output (90%–100%) ─────────────────────────────
        update_state(
            phase="Output",
            progress_message="Saving JSON, SRT, VTT, TXT…",
            progress_pct=95,
        )
        save_json(results, json_path)
        save_srt(results, srt_path)
        save_vtt(results, vtt_path)
        save_txt(results, txt_path)

        set_completed()
        save_metadata(
            run_dir,
            status="completed",
            segments_count=len(results),
            speakers=sorted(set(r["speaker"] for r in results)),
            transcribe_time=transcribe_time,
            realtime_factor=realtime_factor,
            completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    except PipelineCancelled:
        set_canceled()
        if run_dir:
            save_metadata(run_dir, status="canceled", completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    except Exception as e:
        set_error(f"{type(e).__name__}: {e}")
        if run_dir:
            save_metadata(run_dir, status="error", error=str(e), completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        traceback.print_exc()
    finally:
        # ลบไฟล์ต้นฉบับออกจากโฟลเดอร์ uploads เพื่อประหยัดพื้นที่
        original_file = Path(file_path).resolve()
        if UPLOADS_DIR.resolve() in original_file.parents and original_file.is_file():
            try:
                original_file.unlink()
            except Exception:
                pass


def start_pipeline_thread(
    file_path: str,
    settings: PipelineSettings | None = None,
    owner: str = "system",
    source_url: str = "",
    source_metadata: dict = None,
) -> None:
    """Launch run_pipeline in a daemon background thread."""
    import threading

    t = threading.Thread(
        target=run_pipeline,
        kwargs={
            "file_path": file_path,
            "settings": settings,
            "owner": owner,
            "source_url": source_url,
            "source_metadata": source_metadata,
        },
        daemon=True,
    )
    t.start()
