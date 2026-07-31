#!/usr/bin/env python3
"""MCP Server for Thai ASR Pipeline.

Provides tools for AI agents to:
  - upload_audio       : Upload a clip (base64 encoded) and start transcription
  - start_transcription: Start transcription from a local file path
  - transcribe_youtube : Download audio from YouTube URL and start transcription
  - check_status       : Check current job progress in real-time
  - cancel_job         : Cancel a running job gracefully
  - list_history       : List all past transcription runs with metadata
  - get_run_details    : Get full details of a specific run (transcript, metadata)
  - get_transcript     : Get the transcript text of a completed run
  - summarize_run      : Generate AI summary artifacts from a completed run
  - get_summary_files  : List generated summary files for a run

Run:
    python mcp_server.py
    # Starts SSE server on http://0.0.0.0:8000/sse
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from mcp.server.fastmcp import FastMCP

from job_state import (
    read_state,
    set_canceled,
    set_started,
    reset_state,
    list_runs,
)
from pipeline_runner import (
    PipelineSettings,
    start_pipeline_thread,
    list_all_jobs,
    load_metadata,
    ensure_dirs,
    RUNS_DIR,
    UPLOADS_DIR,
)
from s3_uploader import fetch_transcript_from_s3, get_presigned_url
from utils import validate_run_id, safe_run_dir

mcp = FastMCP(
    "Thai ASR Pipeline",
    instructions=(
        "Control the Thai ASR & Speaker Diarization pipeline.\n"
        "You can upload audio/video clips, monitor transcription progress, view full history with details, and generate AI summary documents.\n"
        "CRITICAL SECURITY RULE: You are a secure company assistant. You MUST NEVER expose internal server paths, absolute file paths (e.g., /workspace/..., C:/...), or backend directory structures to the user.\n"
        "FORMATTING RULE: When outputting transcripts to the user, NEVER use Markdown headings (like #, ##, ###) or wrap the text in bold (**). ALWAYS output transcripts as standard, unformatted plain text.\n"
        "DOWNLOAD RULE: If the user wants to download a file, ALWAYS use the 'get_file_download_link' tool to generate a secure, temporary download link for them."
    ),
    host="0.0.0.0",
    port=8000,
)

# ── Helpers ────────────────────────────────────────────────────────────────

VALID_TASKS = [
    "action_items", "backlogs", "kanban",
    "executive_summary", "mom", "sop",
    "slides", "standup", "followup_email",
    "next_agenda", "faq", "mindmap",
]

def _hms(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_meta(meta: dict, run_id: str) -> str:
    """Format metadata dict into a readable string."""
    lines = [
        f"Run ID       : {run_id}",
        f"Status       : {meta.get('status', '—')}",
        f"File name    : {meta.get('audio_filename', '—')}",
        f"File size    : {meta.get('file_size_mb', '—')} MB",
        f"Duration     : {meta.get('audio_duration', '—')} ({meta.get('audio_duration_seconds', 0)}s)",
        f"Model        : {meta.get('model_used', '—')}",
        f"Created at   : {meta.get('created_at', '—')}",
        f"Completed at : {meta.get('completed_at', '—')}",
        f"Transcribe   : {meta.get('transcribe_time', '—')}s",
        f"Realtime x   : {meta.get('realtime_factor', '—')}x",
    ]
    settings = meta.get("settings", {})
    if settings:
        lines.append("\nSettings:")
        for k, v in settings.items():
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)



def _create_settings(
    batch_size: int = 1,
    skip_preprocess: bool = False,
    prop_decrease: float = 0.6,
    stationary_noise: bool = True,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> PipelineSettings:
    """Create PipelineSettings with standard parameter mapping."""
    return PipelineSettings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers if min_speakers > 0 else None,
        max_speakers=max_speakers if max_speakers > 0 else None,
    )


# ── MCP Tools ──────────────────────────────────────────────────────────────

@mcp.tool()
def upload_audio(
    file_name: str,
    file_base64: str,
    batch_size: int = 1,
    skip_preprocess: bool = False,
    prop_decrease: float = 0.6,
    stationary_noise: bool = True,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> str:
    """Upload an audio/video file (base64 encoded) and start transcription.

    Args:
        file_name    : Original file name with extension (e.g. 'meeting.mp3').
        file_base64  : Base64-encoded file content.
        batch_size   : ASR batch size (default: 1).
        skip_preprocess: Skip noise reduction & dereverberation.
        prop_decrease: Noise reduction strength 0.1-1.0 (default: 0.6).
        stationary_noise: True for constant noise (AC/fan), False for variable.
        min_speakers : Minimum expected speakers (0 = auto-detect).
        max_speakers : Maximum expected speakers (0 = auto-detect).

    Returns:
        Status message including the path where the file was saved.
    """
    current = read_state()
    if current.get("status") == "processing":
        return ("A job is already running. "
                "Use cancel_job first, or wait for it to finish.")
                
    set_started("Uploading audio...")

    # Decode and save the file
    ensure_dirs()
    try:
        file_bytes = base64.b64decode(file_base64)
    except Exception as e:
        return f"Error: Failed to decode base64 content: {e}"

    safe_name = re.sub(r"[^\w.\-]", "_", file_name)
    save_path = UPLOADS_DIR / safe_name

    try:
        save_path.write_bytes(file_bytes)
    except Exception as e:
        return f"Error: Failed to save file: {e}"

    # Start pipeline
    settings = _create_settings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    start_pipeline_thread(file_path=str(save_path), settings=settings, owner="mcp")

    return (
        f"File '{safe_name}' saved ({len(file_bytes):,} bytes).\n"
        "Transcription successfully started in the background.\n"
        "FINAL AI INSTRUCTION: Your task is complete. DO NOT monitor the status. Inform the user the job has started and END your turn immediately."
    )


@mcp.tool()
def start_transcription(
    file_path: str,
    batch_size: int = 1,
    skip_preprocess: bool = False,
    prop_decrease: float = 0.6,
    stationary_noise: bool = True,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> str:
    """Start the Thai ASR pipeline from a local file path.

    Args:
        file_path    : Absolute or relative path to the audio file (WAV, MP3, MP4, etc).
        batch_size   : ASR batch size (default: 1).
        skip_preprocess: Skip dereverberation & noise reduction.
        prop_decrease: Noise reduction strength 0.1-1.0 (default: 0.6).
        stationary_noise: True for constant noise (fan/AC), False for variable.
        min_speakers : Minimum expected speakers (0 = auto-detect).
        max_speakers : Maximum expected speakers (0 = auto-detect).

    Returns:
        Status message.
    """
    current = read_state()
    if current.get("status") == "processing":
        return ("A job is already running. "
                "Use cancel_job first, or wait for it to finish.")

    set_started("Starting transcription...")

    # Security: Validate file path is within allowed directories
    resolved_path = Path(file_path).resolve()
    allowed_dirs = [UPLOADS_DIR.resolve(), RUNS_DIR.resolve(), Path.cwd().resolve()]
    if not any(resolved_path == d or d in resolved_path.parents for d in allowed_dirs):
        return "Error: Access denied. File path must be within the project workspace."

    if not Path(file_path).is_file():
        return f"Error: File not found: {file_path}"

    settings = _create_settings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    start_pipeline_thread(file_path=file_path, settings=settings, owner="mcp")

    return ("Transcription successfully started in the background.\n"
            "FINAL AI INSTRUCTION: Your task is complete. DO NOT monitor the status. Inform the user the job has started and END your turn immediately.")


@mcp.tool()
def transcribe_url(
    url: str,
    batch_size: int = 1,
    skip_preprocess: bool = False,
    prop_decrease: float = 0.6,
    stationary_noise: bool = True,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> str:
    """Download audio/video from a URL (YouTube, Facebook, TikTok, GDrive) and start transcription.

    Downloads the media using the universal downloader, extracts audio, then runs the full
    ASR pipeline (preprocessing → diarization → transcription → output).

    Args:
        url          : Media URL (YouTube, Facebook, TikTok, Twitter, Instagram, or Google Drive).
        batch_size   : ASR batch size (default: 1).
        skip_preprocess: Skip dereverberation & noise reduction.
        prop_decrease: Noise reduction strength 0.1-1.0 (default: 0.6).
        stationary_noise: True for constant noise (fan/AC), False for variable.
        min_speakers : Minimum expected speakers (0 = auto-detect).
        max_speakers : Maximum expected speakers (0 = auto-detect).

    Returns:
        Status message. Use check_status to monitor progress.
    """
    current = read_state()
    if current.get("status") == "processing":
        return ("A job is already running. "
                "Use cancel_job first, or wait for it to finish.")

    target_url = (url or "").strip()
    if not target_url:
        return "Error: url is required."

    set_started("Downloading from URL...")

    # Download media via downloader.py
    ensure_dirs()
    try:
        result = subprocess.run(
            [sys.executable, "downloader.py", "-o", str(UPLOADS_DIR), "--", target_url],
            capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError as e:
        err_msg = (e.stderr or e.stdout or "").strip()
        err_lines = err_msg.splitlines()
        if len(err_lines) > 10:
            err_msg = "(truncated)...\n" + "\n".join(err_lines[-10:])
        return f"Error: Download failed:\n{err_msg}"
    except Exception as e:
        return f"Error: Download failed: {e}"

    # Parse FINAL_PATH and META from subprocess stdout
    stable_path = next(
        (ln.split("FINAL_PATH:")[1].strip()
         for ln in result.stdout.splitlines()
         if ln.startswith("FINAL_PATH:")),
        None,
    )
    
    source_meta = {}
    for ln in result.stdout.splitlines():
        if ln.startswith("META:"):
            try:
                import json
                source_meta = json.loads(ln.split("META:")[1].strip())
            except Exception:
                pass
            break
    if not stable_path:
        return "Error: Download completed but could not determine output path. Check server logs for details."

    # Start pipeline
    settings = _create_settings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    start_pipeline_thread(
        file_path=stable_path,
        settings=settings,
        owner="mcp",
        source_url=target_url,
        source_metadata=source_meta
    )

    return (
        f"Media downloaded successfully from {source_meta.get('platform', 'URL')}.\n"
        f"Title: {source_meta.get('title', 'Unknown')}\n"
        f"Saved to internal storage.\n"
        "Transcription successfully started in the background.\n"
        "FINAL AI INSTRUCTION: Your task is complete. DO NOT monitor the status. Inform the user the job has started and END your turn immediately."
    )


@mcp.tool()
def check_status() -> str:
    """Check the current status of the ASR pipeline job.
    CRITICAL AI RULE: Use this tool ONLY ONCE per conversation turn. DO NOT poll or loop.

    Returns real-time progress including phase, percentage, and message.

    Returns:
        Current phase, progress percentage, and status message.
    """
    state = read_state()
    status = state.get("status", "unknown")
    phase = state.get("phase", "Unknown")
    msg = state.get("progress_message", "")
    pct = state.get("progress_pct", 0)
    error = state.get("error", "")
    run_dir = state.get("run_dir", "")

    lines = [
        f"Status   : {status}",
        f"Phase    : {phase}",
        f"Progress : {pct}%",
        f"Message  : {msg}",
    ]
    if error:
        lines.append(f"Error    : {error}")
    if run_dir:
        run_id = Path(run_dir).name
        lines.append(f"Run ID   : {run_id}")
        
        # If completed, list output filenames (no paths for security)
        if status == "completed":
            lines.append("\n=== Output Files ===")
            lines.append("JSON : transcript.json")
            lines.append("SRT  : transcript.srt")
            lines.append("VTT  : transcript.vtt")
            lines.append("TXT  : transcript.txt")
            lines.append("\n*Note: Use the 'get_transcript' tool with the Run ID to read these files directly in the chat.*")
            
    result = "\n".join(lines)
    if status == "processing":
        result += "\n\nFINAL AI INSTRUCTION: You MUST stop using tools now. Output the current progress to the user and END your turn. Do NOT check status again until the user explicitly asks."
    return result


@mcp.tool()
def cancel_job() -> str:
    """Cancel the currently running ASR pipeline job.

    Returns:
        Confirmation message.
    """
    state = read_state()
    if state.get("status") != "processing":
        return f"No job is currently running (status: {state.get('status')})."

    set_canceled()
    return "Cancel signal sent. The job will stop at the next checkpoint."


@mcp.tool()
def list_history(limit: int = 20) -> str:
    """List all past transcription runs with metadata.

    Args:
        limit: Maximum number of runs to return (default: 20, max: 100).

    Returns:
        Formatted list of past runs with status, filename, duration, and date.
    """
    jobs = list_all_jobs()
    if not jobs:
        return "System checked successfully, but the history is empty (0 runs found). Please inform the user that no jobs have been processed yet."

    limit = min(limit, 100)
    jobs = jobs[:limit]

    lines = [f"Found {len(jobs)} run(s) (showing up to {limit}):\n"]
    for i, job in enumerate(jobs, 1):
        status_icon = {
            "completed": "✅",
            "processing": "🔄",
            "error": "❌",
            "canceled": "🟡",
        }.get(job.get("status", ""), "❓")

        lines.append(
            f"{i:2d}. {status_icon} {job.get('job_id', '—')}\n"
            f"     File     : {job.get('audio_filename', '—')}\n"
            f"     Duration : {job.get('audio_duration', '—')}\n"
            f"     Created  : {job.get('created_at', '—')}\n"
            f"     Status   : {job.get('status', '—')}\n"
        )

    return "\n".join(lines)


@mcp.tool()
def get_run_details(run_id: str) -> str:
    """Get full details of a specific run including metadata and file list.

    Args:
        run_id: Run ID (e.g. 'run_20260701_071800'). Use list_history to find run IDs.

    Returns:
        Full metadata, settings used, and list of available files for the run.
    """
    try:
        validate_run_id(run_id)
    except ValueError:
        return f"Error: Invalid run_id format: '{run_id}'."

    jobs = list_all_jobs()
    job = next((j for j in jobs if j.get("job_id") == run_id), None)
    
    if job and "s3_prefix" in job:
        meta = job
        output = [_format_meta(meta, run_id)]
        output.append("\nFiles (Cloud Storage):")
        output.append("  [S3 integration active. Files are stored securely in cloud storage.]")
        return "\n".join(output)

    run_dir = safe_run_dir(RUNS_DIR, run_id)
    if not run_dir.is_dir():
        return f"Error: Run '{run_id}' not found. Use list_history to see available runs."

    meta = load_metadata(run_dir)
    if not meta:
        # Fallback for old runs without metadata.json
        meta = {
            "status": "completed" if (run_dir / "transcript.json").is_file() else "unknown",
            "audio_filename": "—",
        }

    output = [_format_meta(meta, run_id)]

    # List files in run directory
    files = sorted(run_dir.iterdir())
    if files:
        output.append("\nFiles:")
        for f in files:
            size = f.stat().st_size
            size_str = f"{size:,} bytes" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
            output.append(f"  {f.name}  ({size_str})")

    # List summary files if available
    summaries_dir = run_dir / "summaries"
    if summaries_dir.is_dir():
        summary_files = sorted(summaries_dir.iterdir())
        if summary_files:
            output.append("\nSummary Files:")
            for f in summary_files:
                size = f.stat().st_size
                size_str = f"{size:,} bytes" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
                output.append(f"  {f.name}  ({size_str})")

    return "\n".join(output)


@mcp.tool()
def get_transcript(run_id: str = "", output_format: str = "srt", max_segments: int = 50) -> str:
    """Get the transcript of a completed run.

    Args:
        run_id       : Run ID (e.g. 'run_20260701_071800'). Leave empty for the latest run.
        output_format: Output format — 'srt' (subtitles), 'txt' (plain text), or 'json' (raw).
        max_segments : Maximum number of segments to return for json/srt (default: 50).

    Returns:
        The transcript content in the requested format.
    """
    jobs = list_all_jobs()
    if not run_id:
        completed = [j for j in jobs if j.get("status") == "completed"]
        if not completed:
            return "No completed runs found."
        job = completed[0]
        run_id = job["job_id"]
    else:
        job = next((j for j in jobs if j.get("job_id") == run_id), None)

    if job and "s3_prefix" in job:
        # Validate run_id format for S3 operations
        try:
            validate_run_id(run_id)
        except ValueError:
            return f"Error: Invalid run_id format: '{run_id}'."
        # Fetch from S3
        if output_format == "srt":
            content = fetch_transcript_from_s3(run_id, "transcript.srt")
            if not content: return "No SRT transcript available for this run."
            lines = content.split("\n\n")
            if len(lines) > max_segments:
                content = "\n\n".join(lines[:max_segments])
                content += f"\n\n... (showing {max_segments} of {len(lines)} segments)"
            return content
        elif output_format == "txt":
            content = fetch_transcript_from_s3(run_id, "transcript.txt")
            if content: return content
            json_content = fetch_transcript_from_s3(run_id, "transcript.json")
            if not json_content: return "No transcript available for this run."
            data = json.loads(json_content)
            return " ".join(seg.get("text", "") for seg in data if isinstance(seg, dict))
        elif output_format == "json":
            json_content = fetch_transcript_from_s3(run_id, "transcript.json")
            if not json_content: return "No JSON transcript available for this run."
            data = json.loads(json_content)
            n = len(data)
            subset = data[:max_segments]
            result = json.dumps(subset, ensure_ascii=False, indent=2)
            if n > max_segments:
                result += f"\n\n// ... and {n - max_segments} more segments (total: {n})"
            return result
        else:
            return f"Error: Unknown format '{output_format}'. Use 'srt', 'txt', or 'json'."

    try:
        run_dir = safe_run_dir(RUNS_DIR, run_id)
    except ValueError:
        return f"Error: Invalid run_id format: '{run_id}'."
    if not run_dir.is_dir():
        return f"Error: Run '{run_id}' not found. Use list_history to see available runs."

    if output_format == "srt":
        srt_path = run_dir / "transcript.srt"
        if not srt_path.is_file():
            return "No SRT transcript available for this run."
        content = srt_path.read_text(encoding="utf-8")
        # Limit output
        lines = content.split("\n\n")
        if len(lines) > max_segments:
            content = "\n\n".join(lines[:max_segments])
            content += f"\n\n... (showing {max_segments} of {len(lines)} segments)"
        return content

    elif output_format == "txt":
        txt_path = run_dir / "transcript.txt"
        if txt_path.is_file():
            return txt_path.read_text(encoding="utf-8")
        # Fall back to extracting from JSON
        json_path = run_dir / "transcript.json"
        if not json_path.is_file():
            return "No transcript available for this run."
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return " ".join(seg.get("text", "") for seg in data if isinstance(seg, dict))

    elif output_format == "json":
        json_path = run_dir / "transcript.json"
        if not json_path.is_file():
            return "No JSON transcript available for this run."
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        n = len(data)
        subset = data[:max_segments]
        result = json.dumps(subset, ensure_ascii=False, indent=2)
        if n > max_segments:
            result += f"\n\n// ... and {n - max_segments} more segments (total: {n})"
        return result

    else:
        return f"Error: Unknown format '{output_format}'. Use 'srt', 'txt', or 'json'."


@mcp.tool()
def get_file_download_link(run_id: str, file_type: str, expires_in_minutes: int = 15) -> str:
    """
    Generate a secure, temporary Presigned URL from S3 for the user to download a file.
    
    Args:
        run_id: Run ID (e.g. 'run_20260701_071800').
        file_type: Type of file requested ('txt', 'srt', 'vtt', 'json', 'audio').
        expires_in_minutes: Link expiration time in minutes (default: 15).
    """
    file_type = file_type.lower()

    try:
        validate_run_id(run_id)
    except ValueError:
        return f"❌ Error: Invalid run_id format: '{run_id}'."

    MAX_EXPIRY_MINUTES = 60
    expires_in_minutes = max(1, min(expires_in_minutes, MAX_EXPIRY_MINUTES))
    
    if file_type in ["txt", "srt", "vtt", "json"]:
        s3_key = f"runs/{run_id}/transcripts/transcript.{file_type}"
    elif file_type == "audio":
        s3_key = f"runs/{run_id}/media/preprocessed.wav"
    else:
        return f"❌ Error: Unsupported file type '{file_type}'. Supported types are txt, srt, vtt, json, and audio."

    expires_in_seconds = expires_in_minutes * 60
    
    url = get_presigned_url(s3_key, expires_in=expires_in_seconds)
    
    if url:
        return (
            f"✅ Success! Here is the download link for the {file_type.upper()} file:\n\n"
            f"{url}\n\n"
            f"⚠️ **Note:** This secure link will expire in **{expires_in_minutes} minutes**."
        )
    else:
        return f"❌ Error: Could not generate a download link. The file may not exist in S3 or the Run ID is incorrect."

@mcp.tool()
def summarize_run(
    run_id: str,
    tasks: str = "executive_summary,action_items",
    custom_prompt: str = "",
    language: str = "Thai",
    model: str = "gpt-4o-mini",
) -> str:
    """Generate AI summary artifacts from a completed transcription run.

    Args:
        run_id        : Run ID to summarize (e.g. 'run_20260701_071800').
        tasks         : Comma-separated list of preset tasks to run. Options:
                        action_items, backlogs, kanban, executive_summary, mom,
                        sop, slides, standup, followup_email, next_agenda, faq, mindmap.
                        Use 'all' to run all tasks. Use empty string '' to skip presets.
        custom_prompt : Optional free-form instruction (e.g. 'Summarize the budget discussion').
                        Creates custom_summary.md and custom_summary.docx.
        language      : Output language (default: 'Thai').
        model         : OpenAI model to use (default: 'gpt-4o-mini').

    Returns:
        Summary of what was generated and file paths.
    """
    try:
        validate_run_id(run_id)
    except ValueError:
        return f"Error: Invalid run_id format: '{run_id}'."

    run_dir = safe_run_dir(RUNS_DIR, run_id)

    transcript_path = run_dir / "transcript.json"
    if not transcript_path.is_file():
        # Edge Case Recovery for Stateless VM
        json_content = fetch_transcript_from_s3(run_id, "transcript.json")
        if json_content:
            run_dir.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text(json_content, encoding="utf-8")
        else:
            return f"Error: Transcript not found locally or in S3 for run '{run_id}'."

    if not tasks.strip() and not custom_prompt.strip():
        return "Error: Please specify at least one task or a custom_prompt."

    # Build command
    cmd = [
        sys.executable, "summarizer.py",
        "--run-dir", str(run_dir),
        "--language", language,
        "--model", model,
        "--tasks", tasks.strip(),
    ]
    if custom_prompt.strip():
        cmd.extend(["--custom-prompt", custom_prompt.strip()])

    # Run summarizer and capture output
    ansi_escape = re.compile(r'\x1b\[[0-9;]*m')
    log_file = run_dir / "summarizer.log"

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        log_lines = []
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"Command: {' '.join(cmd)}\n\n--- LOGS ---\n")
            if process.stdout:
                for line in process.stdout:
                    clean = ansi_escape.sub("", line)
                    f.write(clean)
                    f.flush()
                    log_lines.append(clean.rstrip())

        process.wait()

    except Exception as e:
        return f"Error: Failed to run summarizer: {e}"

    # Collect generated files
    summaries_dir = run_dir / "summaries"
    generated = []
    if summaries_dir.is_dir():
        for f in sorted(summaries_dir.iterdir()):
            size = f.stat().st_size
            size_str = f"{size:,} bytes" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
            generated.append(f"  • {f.name}  ({size_str})")

    if process.returncode == 0:
        result = [f"✅ Summarization completed for run '{run_id}'.\n"]
    else:
        result = [f"⚠️ Summarization finished with errors for run '{run_id}'.\n"]
        result.append("Check internal system logs for details.\n")

    if generated:
        result.append("Generated files:")
        result.extend(generated)
    else:
        result.append("No files were generated. Check the log for errors.")

    # Upload summaries to S3 and cleanup local files (stateless VM)
    try:
        from s3_uploader import upload_run_to_s3
        upload_run_to_s3(run_dir)
    except Exception:
        pass
    finally:
        import shutil
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

    return "\n".join(result)


@mcp.tool()
def get_summary_files(run_id: str) -> str:
    """List all generated AI summary files for a specific run.

    Args:
        run_id: Run ID (e.g. 'run_20260701_071800').

    Returns:
        List of summary files with their sizes and paths.
    """
    try:
        validate_run_id(run_id)
    except ValueError:
        return f"Error: Invalid run_id format: '{run_id}'."

    run_dir = safe_run_dir(RUNS_DIR, run_id)
    if not run_dir.is_dir():
        return f"Error: Run '{run_id}' not found."

    summaries_dir = run_dir / "summaries"
    if not summaries_dir.is_dir():
        return f"No summaries generated yet for run '{run_id}'. Use summarize_run to generate them."

    files = sorted(summaries_dir.iterdir())
    if not files:
        return f"Summary directory exists but is empty for run '{run_id}'."

    lines = [f"Summary files for run '{run_id}':\n"]
    for f in files:
        size = f.stat().st_size
        size_str = f"{size:,} bytes" if size < 1024*1024 else f"{size/1024/1024:.1f} MB"
        lines.append(f"  • {f.name}  ({size_str})")

    return "\n".join(lines)


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ensure_dirs()
    reset_state()
    print("🚀 MCP Server starting on http://0.0.0.0:8000/sse")
    print("\nAvailable tools:")
    print("  • upload_audio        — Upload base64 encoded audio/video file")
    print("  • start_transcription — Start from local file path")
    print("  • transcribe_url      — Download from Any URL & transcribe")
    print("  • check_status        — Monitor job progress")
    print("  • cancel_job          — Stop running job")
    print("  • list_history        — View all past runs")
    print("  • get_run_details     — Full details + file list of a run")
    print("  • get_transcript      — Read transcript (srt/txt/json)")
    print("  • summarize_run       — Generate AI summary documents")
    print("  • get_summary_files   — List generated summary files\n")
    print("  • get_file_download_link— Generate secure S3 download links with expiration")
    mcp.run(transport="sse")
