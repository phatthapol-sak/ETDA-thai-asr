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
) -> None:
    """Run the full ASR pipeline with state updates and metadata tracking.

    This function is designed to be called in a background thread.
    It updates job_state.json at each phase so both the Web UI and
    MCP server can track progress.
    """
    import numpy as np
    import soundfile as sf
    import torch

    from main import (
        PipelineCancelled,
        preprocess_audio,
        run_diarization,
        load_asr_pipeline,
        transcribe_segments,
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
        
        if input_path.suffix.lower() == '.mp4':
            from main import load_audio
            update_state(
                phase="Extracting",
                progress_message="Extracting audio from MP4...",
                progress_pct=1,
            )
            # load_audio extracts it, saves to preprocessed.wav, and deletes original
            load_audio(input_path, run_dir=run_dir)
            input_path = run_dir / "preprocessed.wav"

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
            audio_duration=_format_duration(audio_dur),
            audio_duration_seconds=round(audio_dur, 1),
            file_size_mb=file_size_mb,
            model_used=ASR_MODEL_NAME,
            created_at=started_time,
            started_at=started_time,
            owner=owner,
            source_url=source_url,
            settings=asdict(settings),
        )

        hf_token = os.getenv("HF_TOKEN", "")
        if not hf_token:
            set_error("HF_TOKEN environment variable is not set.")
            save_metadata(run_dir, status="error", error="HF_TOKEN not set")
            return

        clean_audio = run_dir / "preprocessed.wav"
        json_path = run_dir / "transcript.json"
        srt_path = run_dir / "transcript.srt"
        vtt_path = run_dir / "transcript.vtt"
        txt_path = run_dir / "transcript.txt"

        # ── Phase 1: Preprocessing (0%–15%) ────────────────────────
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            phase="Preprocessing",
            progress_message="Dereverberation & noise reduction…",
            progress_pct=2,
        )
        if settings.skip_preprocess:
            clean_audio = input_path
            update_state(progress_message="Preprocessing skipped.", progress_pct=15)
        else:
            preprocess_audio(
                input_path, clean_audio,
                prop_decrease=settings.prop_decrease,
                stationary=settings.stationary_noise,
                state_callback=_make_state_callback("Preprocessing", 2, 15),
            )
            update_state(progress_message="Preprocessing complete.", progress_pct=15)

        # ── Phase 2: Diarization (15%–45%) ─────────────────────────
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            phase="Diarization",
            progress_message="Running speaker diarization…",
            progress_pct=18,
        )
        segments = run_diarization(
            clean_audio, hf_token,
            min_speakers=settings.min_speakers,
            max_speakers=settings.max_speakers,
            state_callback=_make_state_callback("Diarization", 18, 45),
        )
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            progress_message=f"Diarization complete — {len(segments)} segments.",
            progress_pct=45,
        )

        if not segments:
            set_error("No speaker segments detected.")
            save_metadata(run_dir, status="error", error="No segments")
            return

        # ── Phase 3: ASR (45%–90%) ─────────────────────────────────
        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            phase="ASR",
            progress_message="Loading ASR model…",
            progress_pct=48,
        )
        asr_pipe = load_asr_pipeline(hf_token)
        if is_canceled():
            del asr_pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            progress_message=f"Transcribing {len(segments)} segments…",
            progress_pct=50,
        )
        import time as timer
        t_asr_start = timer.time()
        results = transcribe_segments(
            asr_pipe, clean_audio, segments,
            batch_size=settings.batch_size,
            state_callback=_make_state_callback("ASR", 50, 90),
        )
        t_asr_end = timer.time()
        transcribe_time = round(t_asr_end - t_asr_start, 2)
        realtime_factor = round(transcribe_time / audio_dur, 2) if audio_dur > 0 else 0.0

        del asr_pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if is_canceled():
            set_canceled()
            save_metadata(run_dir, status="canceled")
            return
        update_state(
            progress_message=f"ASR complete — {len(results)} segments.",
            progress_pct=90,
        )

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
        },
        daemon=True,
    )
    t.start()
