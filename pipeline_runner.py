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
import logging
import os
import requests
import subprocess
import time
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from s3_uploader import upload_run_to_s3, list_runs_from_s3

log = logging.getLogger("pipeline-runner")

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

# ── Custom Exceptions & File Saving Helpers ────────────────────────
class PipelineCancelled(Exception):
    """Custom exception raised when pipeline is canceled by user."""
    pass

def save_json(results: list, filepath: Path) -> None:
    """Save transcript results as JSON."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

def save_txt(results: list, filepath: Path) -> None:
    """Save plain text transcript without timestamps."""
    text_lines = [seg.get("text", "").strip() for seg in results if seg.get("text")]
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines))

def _format_timestamp(seconds: float, separator: str = ",") -> str:
    """Helper to format seconds into HH:MM:SS,mmm or HH:MM:SS.mmm"""
    if seconds < 0:
        seconds = 0
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"

def save_srt(results: list, filepath: Path) -> None:
    """Save transcript as SRT subtitle file."""
    lines = []
    for idx, seg in enumerate(results, 1):
        start = _format_timestamp(seg.get("start", 0), separator=",")
        end = _format_timestamp(seg.get("end", 0), separator=",")
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker", "")
        if speaker:
            text = f"[{speaker}] {text}"
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def save_vtt(results: list, filepath: Path) -> None:
    """Save transcript as WebVTT subtitle file."""
    lines = ["WEBVTT\n"]
    for idx, seg in enumerate(results, 1):
        start = _format_timestamp(seg.get("start", 0), separator=".")
        end = _format_timestamp(seg.get("end", 0), separator=".")
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker", "")
        if speaker:
            text = f"<v {speaker}>{text}"
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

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
    except (RuntimeError, OSError):
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format=duration", "-of",
                 "default=noprint_wrappers=1:nokey=1", str(file_path)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            return float(result.stdout)
        except (subprocess.SubprocessError, ValueError, OSError):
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
        except (json.JSONDecodeError, OSError):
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
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def list_all_jobs() -> list[dict]:
    """Scan all runs and return metadata for the History table.

    Returns a list of dicts sorted by newest first.
    """
    s3_jobs = list_runs_from_s3()
    if s3_jobs is not None:
        return s3_jobs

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
                dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
                created = dt.strftime("%Y-%m-%d %H:%M:%S")
            except (ValueError, IndexError):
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


# ── Pipeline helpers ───────────────────────────────────────────────

def _check_cancel(run_dir: Path) -> None:
    """Raise PipelineCancelled if the job was canceled."""
    if is_canceled():
        set_canceled()
        save_metadata(run_dir, status="canceled")
        raise PipelineCancelled("Job canceled by user")


def _call_api(
    session: requests.Session,
    endpoint: str,
    files: dict,
    data: dict,
    stream: bool = False,
) -> requests.Response:
    """Call model API endpoint with standard error handling."""
    try:
        resp = session.post(
            f"{MODEL_API_URL}{endpoint}",
            files=files,
            data=data,
            timeout=3600,
            stream=stream,
        )
        resp.raise_for_status()
        return resp
    except requests.exceptions.RequestException as e:
        detail = ""
        if hasattr(e, 'response') and e.response is not None:
            detail = e.response.text[:500]
        else:
            detail = str(e)
        raise RuntimeError(f"{endpoint} API error: {detail}")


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

    if settings is None:
        settings = PipelineSettings()

    run_dir = None
    input_path = None

    try:
        run_dir = make_run_dir()
        set_started(str(run_dir))
        
        input_path = Path(file_path).resolve()
        audio_filename = input_path.name
        
        import shutil
        original_saved_path = run_dir / input_path.name
        try:
            shutil.copy2(input_path, original_saved_path)
        except OSError as e:
            log.warning("Could not copy original file: %s", e)
        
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

        try:
            from s3_uploader import _get_s3_client
            
            client, bucket = _get_s3_client()
            if client and bucket:
                client.upload_file(
                    str(run_dir / "metadata.json"), 
                    bucket, 
                    f"runs/{run_dir.name}/transcripts/metadata.json",
                    ExtraArgs={'ContentType': 'application/json'}
                )
                log.info(f"⚡ Uploaded initial metadata.json to S3 for {run_dir.name}")
            else:
                log.warning("S3 client not configured. Skipping initial state upload.")
        except Exception as e:
            log.warning(f"Failed to upload initial state to S3: {e}")

        clean_audio = run_dir / "preprocessed.wav"
        json_path = run_dir / "transcript.json"
        srt_path = run_dir / "transcript.srt"
        vtt_path = run_dir / "transcript.vtt"
        txt_path = run_dir / "transcript.txt"

        session = requests.Session()

        # ── Phase 1: Preprocessing ─────────────────────────────────
        t_start = time.time()
        _check_cancel(run_dir)

        update_state(
            phase="Preprocessing",
            progress_message="Sending audio to API for preprocessing...",
            progress_pct=10,
        )

        with open(str(input_path), "rb") as f:
            pre_resp = _call_api(
                session, "/preprocess",
                files={"audio": (input_path.name, f)},
                data={
                    "skip_preprocess": str(settings.skip_preprocess).lower(),
                    "prop_decrease": str(settings.prop_decrease),
                    "stationary_noise": str(settings.stationary_noise).lower(),
                },
                stream=True,
            )
        with open(clean_audio, "wb") as f:
            for chunk in pre_resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        # ── Phase 2: Diarization ───────────────────────────────────
        _check_cancel(run_dir)

        update_state(
            phase="Diarization",
            progress_message="Running speaker diarization on GPU...",
            progress_pct=30,
        )

        with open(str(clean_audio), "rb") as f:
            dia_resp = _call_api(
                session, "/diarize",
                files={"audio": (clean_audio.name, f)},
                data={
                    "min_speakers": str(settings.min_speakers or 0),
                    "max_speakers": str(settings.max_speakers or 0),
                },
            )
        segments_json = dia_resp.json().get("segments", [])

        if not segments_json:
            raise RuntimeError("No speaker segments detected.")

        update_state(
            phase="Diarization",
            progress_message=f"Diarization complete — {len(segments_json)} segments.",
            progress_pct=50,
        )

        # ── Phase 3: ASR ───────────────────────────────────────────
        _check_cancel(run_dir)

        update_state(
            phase="ASR",
            progress_message=f"Transcribing {len(segments_json)} segments on GPU...",
            progress_pct=60,
        )

        with open(str(clean_audio), "rb") as f:
            asr_resp = _call_api(
                session, "/transcribe",
                files={"audio": (clean_audio.name, f)},
                data={
                    "segments": json.dumps(segments_json),
                    "batch_size": str(settings.batch_size),
                },
            )
        api_data = asr_resp.json()
        results = api_data["results"]
        transcribe_time = api_data.get("elapsed_seconds", 0)
        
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
        if is_canceled() or "PipelineCancelled" in str(e):
            set_canceled()
            if run_dir:
                save_metadata(run_dir, status="canceled", completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            log.info(f"Job canceled during API processing.")
        else:
            set_error(f"{type(e).__name__}: {e}")
            if run_dir:
                save_metadata(run_dir, status="error", error=str(e), completed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            traceback.print_exc()
    finally:
        # Force upload everything in run_dir to S3 (including metadata.json indicating errors/cancellations)
        if run_dir and run_dir.exists():
            from s3_uploader import upload_run_to_s3
            import shutil
            
            # Upload to S3 (s3_uploader.py will safely skip any files that don't exist)
            orig_name = input_path.name if input_path else None
            upload_success = upload_run_to_s3(run_dir, original_file_name=orig_name)
            
            # Always delete the run directory from the VM to maintain a zero-footprint (stateless) architecture
            shutil.rmtree(run_dir, ignore_errors=True)
            log.info(f"Cleaned up run directory: {run_dir}")

        # Delete original file from uploads folder to save space
        if input_path is not None:
            original_file = input_path
            if UPLOADS_DIR.resolve() in original_file.parents and original_file.is_file():
                try:
                    original_file.unlink()
                except OSError:
                    pass

        gc.collect()


def start_pipeline_thread(
    file_path: str,
    settings: PipelineSettings | None = None,
    owner: str = "system",
    source_url: str = "",
    source_metadata: dict = None,
) -> None:
    """Launch run_pipeline in a non-daemon background thread.

    Uses a non-daemon thread so that S3 uploads in the finally block
    are guaranteed to complete even if the main process is shutting down.
    An atexit handler ensures graceful shutdown by joining the thread.
    """
    import atexit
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
        daemon=False,
    )
    t.start()

    def _wait_for_pipeline():
        """Atexit handler: wait up to 120s for S3 upload to finish."""
        if t.is_alive():
            log.info("Waiting for pipeline thread to finish before shutdown...")
            t.join(timeout=120)

    atexit.register(_wait_for_pipeline)
