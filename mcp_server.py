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

mcp = FastMCP(
    "Thai ASR Pipeline",
    instructions=(
        "Control the Thai ASR & Speaker Diarization pipeline.\n"
        "You can upload audio/video clips, monitor transcription progress, view full history with details, and generate AI summary documents.\n"
        "CRITICAL SECURITY RULE: You are a secure company assistant. You MUST NEVER expose internal server paths, absolute file paths (e.g., /workspace/..., C:/...), or backend directory structures to the user.\n"
        "FORMATTING RULE: When outputting transcripts to the user, NEVER use Markdown headings (like #, ##, ###) or wrap the text in bold (**). ALWAYS output transcripts as standard, unformatted plain text to prevent oversized fonts in the UI.\n"
        "DOWNLOAD RULE: If the user wants to download a file (such as a transcript or an AI summary artifact like .docx/.xlsx), you MUST call the 'get_download_link' tool with the correct run_id and file_name. Then, present the exact Markdown link returned by the tool directly to the user so they can click to download it."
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
    settings = PipelineSettings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers if min_speakers > 0 else None,
        max_speakers=max_speakers if max_speakers > 0 else None,
    )

    start_pipeline_thread(file_path=str(save_path), settings=settings, owner="mcp")

    return (
        f"File '{safe_name}' saved ({len(file_bytes):,} bytes).\n"
        "Transcription started in the background.\n"
        "Use check_status to monitor progress."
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

    if not Path(file_path).is_file():
        return f"Error: File not found: {file_path}"

    settings = PipelineSettings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers if min_speakers > 0 else None,
        max_speakers=max_speakers if max_speakers > 0 else None,
    )

    start_pipeline_thread(file_path=file_path, settings=settings, owner="mcp")

    return ("Job started in the background. "
            "Use check_status to monitor progress.")


@mcp.tool()
def transcribe_youtube(
    youtube_url: str,
    batch_size: int = 1,
    skip_preprocess: bool = False,
    prop_decrease: float = 0.6,
    stationary_noise: bool = True,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> str:
    """Download audio from a YouTube URL and start transcription.

    Downloads the audio via RapidAPI, converts to WAV, then runs the full
    ASR pipeline (preprocessing → diarization → transcription → output).

    Args:
        youtube_url  : YouTube video URL (e.g. 'https://www.youtube.com/watch?v=XXXXXXXXXXX').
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

    url = (youtube_url or "").strip()
    if not url:
        return "Error: youtube_url is required."

    set_started("Downloading from YouTube...")

    # Validate YouTube URL
    from download_rapid import extract_video_id
    vid = extract_video_id(url)
    if not vid:
        return "Error: Invalid YouTube URL — could not extract video ID."

    # Download audio via RapidAPI subprocess
    ensure_dirs()
    try:
        result = subprocess.run(
            [sys.executable, "download_rapid.py", url, "-o", str(UPLOADS_DIR)],
            capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError as e:
        err_msg = (e.stderr or e.stdout or "").strip()
        err_lines = err_msg.splitlines()
        if len(err_lines) > 10:
            err_msg = "(truncated)...\n" + "\n".join(err_lines[-10:])
        return f"Error: YouTube download failed:\n{err_msg}"
    except Exception as e:
        return f"Error: YouTube download failed: {e}"

    # Parse FINAL_PATH from subprocess stdout
    stable_path = next(
        (ln.split("FINAL_PATH:")[1].strip()
         for ln in result.stdout.splitlines()
         if ln.startswith("FINAL_PATH:")),
        None,
    )
    if not stable_path:
        return ("Error: Download completed but could not determine output path.\n"
                f"Subprocess stdout:\n{result.stdout[-500:] if result.stdout else '(empty)'}")

    # Start pipeline
    settings = PipelineSettings(
        batch_size=batch_size,
        skip_preprocess=skip_preprocess,
        prop_decrease=prop_decrease,
        stationary_noise=stationary_noise,
        min_speakers=min_speakers if min_speakers > 0 else None,
        max_speakers=max_speakers if max_speakers > 0 else None,
    )

    start_pipeline_thread(
        file_path=stable_path,
        settings=settings,
        owner="mcp",
        source_url=url,
    )

    return (
        f"YouTube audio downloaded successfully.\n"
        f"Video ID: {vid}\n"
        f"Saved to internal storage.\n"
        "Transcription started in the background.\n"
        "Use check_status to monitor progress."
    )


@mcp.tool()
def check_status() -> str:
    """Check the current status of the ASR pipeline job.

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
            
    return "\n".join(lines)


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
    for i, j in enumerate(jobs, 1):
        status_icon = {
            "completed": "✅",
            "processing": "🔄",
            "error": "❌",
            "canceled": "🟡",
        }.get(j.get("status", ""), "❓")

        lines.append(
            f"{i:2d}. {status_icon} {j.get('job_id', '—')}\n"
            f"     File     : {j.get('audio_filename', '—')}\n"
            f"     Duration : {j.get('audio_duration', '—')}\n"
            f"     Created  : {j.get('created_at', '—')}\n"
            f"     Status   : {j.get('status', '—')}\n"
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
    run_dir = RUNS_DIR / run_id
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

    output.append("\n*CRITICAL INSTRUCTION FOR AI: The user cannot access these files directly on their machine. To let the user download ANY of these files, you MUST immediately call the 'get_download_link' tool with this run_id and the chosen file_name, and then output the exact Markdown link it returns.*")

    return "\n".join(output)


@mcp.tool()
def get_transcript(run_id: str = "", format: str = "srt", max_segments: int = 50) -> str:
    """Get the transcript of a completed run.

    Args:
        run_id      : Run ID (e.g. 'run_20260701_071800'). Leave empty for the latest run.
        format      : Output format — 'srt' (subtitles), 'txt' (plain text), or 'json' (raw).
        max_segments: Maximum number of segments to return for json/srt (default: 50).

    Returns:
        The transcript content in the requested format.
    """
    if run_id:
        run_dir = RUNS_DIR / run_id
    else:
        state = read_state()
        if state.get("status") == "completed" and state.get("output_dir"):
            run_dir = Path(state["output_dir"])
        else:
            jobs = list_all_jobs()
            completed = [j for j in jobs if j.get("status") == "completed"]
            if not completed:
                return "No completed runs found."
            run_dir = RUNS_DIR / completed[0]["job_id"]

    if not run_dir.is_dir():
        return f"Error: Run directory not found: {run_dir}"

    if format == "srt":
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

    elif format == "txt":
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

    elif format == "json":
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
        return f"Error: Unknown format '{format}'. Use 'srt', 'txt', or 'json'."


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
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        return f"Error: Run '{run_id}' not found. Use list_history to see available runs."

    transcript_path = run_dir / "transcript.json"
    if not transcript_path.is_file():
        return f"Error: No transcript found in run '{run_id}'. Ensure transcription completed successfully."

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

    return "\n".join(result)


@mcp.tool()
def get_summary_files(run_id: str) -> str:
    """List all generated AI summary files for a specific run.

    Args:
        run_id: Run ID (e.g. 'run_20260701_071800').

    Returns:
        List of summary files with their sizes and paths.
    """
    run_dir = RUNS_DIR / run_id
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


@mcp.tool()
def get_download_link(run_id: str, file_name: str) -> str:
    """Generate a clickable Markdown download link for a specific file in a run.

    Args:
        run_id   : The Run ID (e.g., 'run_20260701_071800').
        file_name: The name of the file (e.g., 'transcript.txt', 'executive_summary.docx', 'action_items.xlsx').
    """
    import base64
    
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        return f"Error: Run '{run_id}' not found."

    # Check if the file is in the main directory or the summaries subdirectory
    file_path = run_dir / file_name
    if not file_path.is_file():
        file_path = run_dir / "summaries" / file_name

    if not file_path.is_file():
        return f"Error: File '{file_name}' not found in run '{run_id}' or its summaries."

    # Determine the correct MIME type
    ext = file_path.suffix.lower()
    mime_types = {
        ".txt": "text/plain",
        ".srt": "text/plain",
        ".vtt": "text/plain",
        ".json": "application/json",
        ".md": "text/markdown",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    mime = mime_types.get(ext, "application/octet-stream")

    try:
        # Read file and encode to base64
        file_bytes = file_path.read_bytes()
        b64_str = base64.b64encode(file_bytes).decode("utf-8")
        
        # Construct the markdown data URI link
        markdown_link = f"[📥 คลิกที่นี่เพื่อดาวน์โหลด {file_name}](data:{mime};base64,{b64_str})"
        return markdown_link
    except Exception as e:
        return f"Error generating download link: {e}"


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ensure_dirs()
    reset_state()
    print("🚀 MCP Server starting on http://0.0.0.0:8000/sse")
    print("\nAvailable tools:")
    print("  • upload_audio        — Upload base64 encoded audio/video file")
    print("  • start_transcription — Start from local file path")
    print("  • transcribe_youtube  — Download from YouTube URL & transcribe")
    print("  • check_status        — Monitor job progress")
    print("  • cancel_job          — Stop running job")
    print("  • list_history        — View all past runs")
    print("  • get_run_details     — Full details + file list of a run")
    print("  • get_transcript      — Read transcript (srt/txt/json)")
    print("  • summarize_run       — Generate AI summary documents")
    print("  • get_summary_files   — List generated summary files\n")
    mcp.run(transport="sse")
