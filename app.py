#!/usr/bin/env python3
"""Gradio Web UI for the Thai ASR & Speaker Diarization Pipeline.

Refactored for correctness and responsiveness:
  - No blocking I/O on page load (demo.load removed for history)
  - History loads only on explicit Refresh button press
  - view_job_details uses SelectData correctly (no inputs=[])
  - All callbacks use proper gr.update() returns
  - Imports are clean and at top-level only
"""

from __future__ import annotations

import base64
import html as html_mod
import json
import os
import re
import sys
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import gradio as gr

from job_state import read_state, set_canceled, reset_state
from pipeline_runner import (
    PipelineSettings,
    start_pipeline_thread,
    list_all_jobs,
    load_metadata,
    UPLOADS_DIR,
    RUNS_DIR,
    ensure_dirs,
)
from s3_uploader import fetch_transcript_from_s3, get_presigned_url

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

_SCRIPT_DIR = Path(__file__).parent.resolve()
HISTORY_HEADERS = ["File Name", "Model", "Status", "Audio Duration", "Created At"]

_STATUS_ICONS = {
    "idle": "⚪", "processing": "🔄",
    "completed": "✅", "canceled": "🟡", "error": "❌",
}
_STATUS_COLORS = {
    "idle": "#6b7280", "processing": "#3b82f6",
    "completed": "#10b981", "canceled": "#f59e0b", "error": "#ef4444",
}
_STATUS_BADGES = {
    "completed": "✅ Completed", "processing": "🔄 Processing",
    "canceled": "🟡 Canceled", "error": "❌ Error",
    "idle": "⚪ Idle", "unknown": "❓ Unknown",
}




# ═══════════════════════════════════════════════════════════════════════════
# Pure display helpers (no I/O)
# ═══════════════════════════════════════════════════════════════════════════

def _status_badge(status: str) -> str:
    return _STATUS_BADGES.get(status, f"❓ {status}")


def _fmt_time(seconds) -> str:
    if seconds in (None, "—", ""):
        return "—"
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    if s < 60:
        return f"{s:.2f}s"
    elif s < 3600:
        m, sec = int(s // 60), s % 60
        return f"{m}m {sec:.0f}s"
    h, rem = int(s // 3600), s % 3600
    m, sec = int(rem // 60), rem % 60
    return f"{h}h {m}m {sec:.0f}s"


def _status_md(status: str, phase: str, msg: str, pct: int) -> str:
    icon  = _STATUS_ICONS.get(status, "❓")
    color = _STATUS_COLORS.get(status, "#6b7280")
    w     = max(0, min(100, pct))
    return (
        f"### {icon} Status: **{status.upper()}**\n\n"
        f"**Phase:** {phase}  \n**Progress:** {pct}%\n\n"
        f'<div style="background:#f3f4f6;border-radius:4px;overflow:hidden;'
        f'height:12px;margin:8px 0;border:1px solid #e5e7eb;">'
        f'<div style="background:{color};width:{w}%;height:100%;transition:width 0.4s;"></div>'
        f"</div>\n\n{msg}\n"
    )


def _load_results(out_dir: str) -> tuple[str, str, str | None]:
    out = Path(out_dir)
    json_text = (out / "transcript.json").read_text("utf-8") if (out / "transcript.json").is_file() else ""
    srt_text  = (out / "transcript.srt").read_text("utf-8")  if (out / "transcript.srt").is_file()  else ""
    audio     = str(out / "preprocessed.wav") if (out / "preprocessed.wav").is_file() else None
    return json_text, srt_text, audio


# ═══════════════════════════════════════════════════════════════════════════
# Tab 1 — Transcription callbacks
# ═══════════════════════════════════════════════════════════════════════════

def start_processing(
    file_input, youtube_url,
    prop_decrease, stationary_noise, skip_preprocess,
    min_speakers, max_speakers, batch_size,
):
    """Generator: launch pipeline then stream status updates."""
    _err = lambda msg: (
        _status_md("error", "Error", msg, 0),
        gr.update(visible=True), "", "", None,
    )

    current_state = read_state()
    if current_state.get("status") == "processing":
        yield _err("A job is currently processing. Please wait for it to finish to prevent out-of-memory errors.")
        return

    if not file_input and not (youtube_url or "").strip():
        yield _err("Please upload a file or provide a YouTube URL.")
        return

    ensure_dirs()

    # ── Universal download ──────────────────────────────────────────────────
    if (youtube_url or "").strip():
        url = youtube_url.strip()
        yield (_status_md("processing", "Downloading", "Downloading media via Universal Downloader…", 0),
               gr.update(visible=True), "", "", None)
        try:
            result = subprocess.run(
                [sys.executable, str(_SCRIPT_DIR / "downloader.py"), "-o", str(UPLOADS_DIR), "--", url],
                capture_output=True, text=True, check=True,
            )
            stable_path = next(
                (ln.split("FINAL_PATH:")[1].strip()
                 for ln in result.stdout.splitlines()
                 if ln.startswith("FINAL_PATH:")),
                None,
            )
            meta_json_str = next(
                (ln.split("META:")[1].strip()
                 for ln in result.stdout.splitlines()
                 if ln.startswith("META:")),
                None,
            )
            if not stable_path:
                yield _err("Download completed but could not determine output path.")
                return
                
            source_meta = {}
            if meta_json_str:
                try:

                    source_meta = json.loads(meta_json_str)
                except Exception:
                    pass
            if not source_meta:
                source_meta = {
                    "platform": "Unknown URL",
                    "source_url": url,
                    "title": Path(stable_path).stem
                }
        except subprocess.CalledProcessError as e:
            # พิมพ์ error ลงใน terminal เพื่อให้ debug ได้ง่าย
            print("\n--- Universal Download Failed ---", file=sys.stderr)
            print("STDOUT:\n" + e.stdout, file=sys.stderr)
            print("STDERR:\n" + e.stderr, file=sys.stderr)
            print("--------------------------------\n", file=sys.stderr)
            
            # ดึงข้อความจาก stdout หรือ stderr เพื่อไปแสดงใน UI
            err_msg = e.stderr.strip()
            if not err_msg:
                err_msg = e.stdout.strip()
            
            # ถ้ามี traceback ยาวๆ เอาบรรทัดท้ายๆ มาแสดงใน UI จะได้เห็นว่า error อะไร
            err_lines = err_msg.splitlines()
            if len(err_lines) > 10:
                err_msg = "(truncated)...\n" + "\n".join(err_lines[-10:])
                
            yield _err(f"RapidAPI download failed:\n{err_msg}")
            return
        except Exception as e:
            yield _err(f"Download error: {e}")
            return
    else:
        # ── Local file copy ───────────────────────────────────────────────
        src = Path(file_input)
        dst = UPLOADS_DIR / src.name
        shutil.copy2(str(src), str(dst))
        stable_path = str(dst)
        source_meta = {}

    # ── Build settings & launch ───────────────────────────────────────────
    settings = PipelineSettings(
        batch_size=int(batch_size),
        skip_preprocess=bool(skip_preprocess),
        prop_decrease=float(prop_decrease),
        stationary_noise=bool(stationary_noise),
        min_speakers=int(min_speakers) if min_speakers and int(min_speakers) > 0 else None,
        max_speakers=int(max_speakers) if max_speakers and int(max_speakers) > 0 else None,
    )
    start_pipeline_thread(
        file_path=stable_path,
        settings=settings,
        owner="anonymous",
        source_url=(youtube_url or "").strip(),
        source_metadata=source_meta
    )

    yield (_status_md("processing", "Starting", "Initializing job…", 0),
           gr.update(visible=True), "", "", None)

    # ── Poll loop ─────────────────────────────────────────────────────────
    max_poll_seconds = 7200  # 2 hours max
    poll_start = time.time()
    while True:
        if time.time() - poll_start > max_poll_seconds:
            yield _err("Pipeline timed out after 2 hours. Check server logs.")
            return
        time.sleep(1.0)
        state  = read_state()
        status = state.get("status", "idle")
        phase  = state.get("phase", "")
        msg    = state.get("progress_message", "")
        pct    = state.get("progress_pct", 0)
        md     = _status_md(status, phase, msg, pct)

        if status == "completed":
            json_data, srt_data, audio_path = _load_results(state.get("run_dir", ""))
            yield md, gr.update(visible=True), json_data, srt_data, audio_path
            return
        elif status in ("error", "canceled"):
            yield md, gr.update(visible=True), "", "", None
            return
        else:
            yield md, gr.update(visible=True), "", "", None


def cancel_processing():
    state = read_state()
    if state.get("status") == "processing":
        set_canceled()
        return _status_md("canceled", "Canceled", "Cancel signal sent — aborting at next checkpoint…", 0)
    return _status_md(state.get("status", "idle"), state.get("phase", ""), "No active job to cancel.", 0)


# ═══════════════════════════════════════════════════════════════════════════
# Tab 2 — History callbacks
# ═══════════════════════════════════════════════════════════════════════════


def view_job_details(evt: gr.SelectData):
    """Populate Quick View panel when a row is selected."""
    _empty_header = (
        "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom: 12px;'>"
        "<h3 style='margin:0'>🔍 Quick View</h3>"
        "</div>"
    )
    _empty = (_empty_header, gr.update(visible=False), gr.update(visible=False), "<em style='color:var(--body-text-color-subdued, #9ca3af)'>👆 Select a row from the table above to view details.</em>")
    if evt is None or evt.index is None:
        return _empty

    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
    jobs = list_all_jobs()
    if not (0 <= row_idx < len(jobs)):
        return _empty

    job  = jobs[row_idx]
    jid  = job["job_id"]
    run_dir = RUNS_DIR / jid
    jid_safe = html_mod.escape(jid)
    is_s3 = "s3_prefix" in job

    if is_s3:
        meta = job
        srt_text = fetch_transcript_from_s3(jid, "transcript.srt")
        original_file = meta.get("original_file_name")
        if original_file:
            audio_path = get_presigned_url(f"runs/{jid}/media/{original_file}")
        else:
            audio_path = get_presigned_url(f"runs/{jid}/media/preprocessed.wav")
    else:
        if not run_dir.is_dir():
            gr.Warning(f"Run directory not found: {jid}")
            return _empty_header, gr.update(visible=False), gr.update(visible=False), f"<em style='color:var(--error-text-color, #ef4444)'>Run directory not found: {jid}</em>"

        meta = load_metadata(run_dir)
        _, srt_text, audio_path = _load_results(str(run_dir))

        original_file = meta.get("original_file_name")
        if original_file and (run_dir / original_file).is_file():
            audio_path = str(run_dir / original_file)

    # ── Status color ──
    status = meta.get("status", "unknown")
    status_color = _STATUS_COLORS.get(status, "#6b7280")
    status_text = _STATUS_BADGES.get(status, f"❓ {status}")

    # Fetch real-time progress if still processing
    if status == "processing":
        state = read_state()
        if state.get("status") == "processing" and str(state.get("run_dir") or "").endswith(jid):
            pct = state.get("progress_pct", 0)
            phase = state.get("phase", "Processing")
            msg = state.get("progress_message", "")
            status_text = f"🔄 Processing ({pct}%) - {phase}: {msg}"

    # ── Metadata rows ──
    def _row(label, value, icon=""):
        return (
            f'<div style="display:flex; padding:6px 0;">'
            f'<div style="width:160px; color:var(--body-text-color-subdued, #6b7280); font-size:0.9em; flex-shrink:0;">{icon} {label}</div>'
            f'<div style="font-size:0.95em; color:var(--body-text-color, #111827); font-weight:500; word-break: break-word;">{value}</div>'
            f'</div>'
        )

    meta_rows_list = [
        _row("Job ID",          jid_safe, "🔖"),
        _row("Name",            html_mod.escape(meta.get("audio_filename", "—")), "📁"),
    ]
    
    src_meta = meta.get("source_metadata", {})
    if src_meta.get("platform"):
        meta_rows_list.insert(2, _row("Platform", src_meta["platform"], "🌐"))
        meta_rows_list.insert(3, _row("Video Title", src_meta.get("title", "—"), "📺"))

    if meta.get("source_url"):
        _safe_url = html_mod.escape(meta['source_url'], quote=True)
        meta_rows_list.append(_row("Link", f"<a href='{_safe_url}' target='_blank' style='color:#3b82f6; text-decoration:none; display:inline-block; margin-left:0; padding-left:0;'>{_safe_url}</a>", "🔗"))
    
    meta_rows_list.extend([
        _row("Status",          f"<span style='color:{status_color};font-weight:600'>{status_text}</span>", "📊"),
        _row("Model",           meta.get("model_used", "—"), "🤖"),
        _row("File size",       f"{meta.get('file_size_mb', '—')} MB", "💾"),
        _row("Duration",        f"{meta.get('audio_duration', '—')} ({meta.get('audio_duration_seconds', 0)}s)", "⏱️"),
        _row("Created",         meta.get("created_at", "—"), "📅"),
        _row("Started",         meta.get("started_at", "—"), "▶️"),
        _row("Completed",       meta.get("completed_at", "—"), "✅"),
    ])
    
    # Calculate Total Execution Time
    created = meta.get("created_at")
    completed = meta.get("completed_at")
    if created and completed and created != "—" and completed != "—":
        try:

            fmt = "%Y-%m-%d %H:%M:%S"
            t1 = datetime.strptime(created, fmt)
            t2 = datetime.strptime(completed, fmt)
            total_seconds = (t2 - t1).total_seconds()
            meta_rows_list.append(_row("Total time", _fmt_time(total_seconds), "⏳"))
        except Exception:
            pass
            
    meta_rows_list.extend([
        _row("Transcribe time", _fmt_time(meta.get("transcribe_time", 0)), "⚡"),
        _row("Realtime factor", f"{meta.get('realtime_factor', 0)}x", "📈"),
    ])
    meta_rows = "\n".join(meta_rows_list)

    # ── Settings ──
    settings = meta.get("settings", {})
    if settings:
        settings_rows = "\n".join([_row(k, str(v), "▪") for k, v in settings.items()])
        settings_items = f'<div style="display:flex; flex-direction:column; gap:2px; padding-top:4px;">{settings_rows}</div>'
    else:
        settings_items = '<div style="padding:6px 0;"><em style="color:var(--body-text-color-subdued, #9ca3af)">No parameters recorded.</em></div>'

    # ── Download links ──
    dl_links = []

    for label, fname, color, mime in [
        ("📄 TXT", "transcript.txt", "#3b82f6", "text/plain"),
        ("📝 SRT", "transcript.srt", "#8b5cf6", "text/plain"),
        ("🎬 VTT", "transcript.vtt", "#06b6d4", "text/plain"),
        ("📋 JSON", "transcript.json", "#10b981", "application/json"),
    ]:
        if is_s3:
            href = get_presigned_url(f"runs/{jid}/transcripts/{fname}")
            if href:
                dl_links.append(
                    f'<a href="{href}" download="{fname}" '
                    f'style="display:inline-flex;align-items:center;gap:4px;padding:6px 14px;margin:3px;'
                    f'background:{color};color:#fff;border-radius:6px;text-decoration:none;'
                    f'font-size:0.82em;font-weight:500;transition:opacity 0.2s" '
                    f'onmouseover="this.style.opacity=0.85" onmouseout="this.style.opacity=1">{label}</a>'
                )
        else:
            p = (run_dir / fname).resolve()
            if p.is_file():
                try:
                    b64 = base64.b64encode(p.read_bytes()).decode('utf-8')
                    href = f"data:{mime};base64,{b64}"
                    dl_links.append(
                        f'<a href="{href}" download="{fname}" '
                        f'style="display:inline-flex;align-items:center;gap:4px;padding:6px 14px;margin:3px;'
                        f'background:{color};color:#fff;border-radius:6px;text-decoration:none;'
                        f'font-size:0.82em;font-weight:500;transition:opacity 0.2s" '
                        f'onmouseover="this.style.opacity=0.85" onmouseout="this.style.opacity=1">{label}</a>'
                    )
                except Exception:
                    pass
    dl_bar = "".join(dl_links) if dl_links else ""

    # ── SRT transcript ──

    srt_escaped = html_mod.escape(srt_text) if srt_text else "<em style='color:#9ca3af'>No transcript available</em>"

    # ── Header with inline download buttons ──
    header = f"""
    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px;'>
      <h3 style='margin:0'>🔍 Quick View</h3>
      <div>{dl_bar}</div>
    </div>
    """

    # ── Card style ──
    card = (
        'style="background:var(--background-fill-secondary,#f9fafb);'
        'border:1px solid var(--border-color-primary,#e5e7eb);border-radius:10px;padding:16px;margin-bottom:16px"'
    )

    orig_name = str(meta.get("original_file_name", "")).lower()
    is_video = orig_name.endswith((".mp4", ".mkv", ".mov", ".webm"))
    
    media_url = audio_path
    if media_url and not media_url.startswith("http"):
        media_url = f"/file={media_url}"

    player_html = ""
    if media_url:
        if is_video:
            player_html = f'''
            <div {card}>
              <h4 style="margin:0 0 12px;font-size:1.05em;color:var(--body-text-color, #111827)">🎥 Video Player</h4>
              <!-- ✅ ย้าย src มาไว้ในแท็ก video โดยตรง และใส่ id เพื่อบังคับให้เบราว์เซอร์รีโหลด -->
              <video id="vid_{jid}" src="{media_url}" controls width="100%" style="border-radius:8px; background:#000; max-height:480px;" preload="metadata">
                Your browser does not support HTML video.
              </video>
            </div>
            '''
        else:
            player_html = f'''
            <div {card}>
              <h4 style="margin:0 0 12px;font-size:1.05em;color:var(--body-text-color, #111827)">🎵 Audio Player</h4>
              <!-- ✅ ย้าย src มาไว้ในแท็ก audio โดยตรง และใส่ id เพื่อบังคับให้เบราว์เซอร์รีโหลด -->
              <audio id="aud_{jid}" src="{media_url}" controls style="width:100%; border-radius:8px;" preload="metadata">
                Your browser does not support HTML audio.
              </audio>
            </div>
            '''

    body = f"""
    <div style="width:100%">
      {player_html}
      
      <!-- Metadata -->
      <div {card}>
        <h4 style="margin:0 0 12px;font-size:1.05em;color:var(--body-text-color, #111827)">📋 Job Details</h4>
        <div style="display:flex; flex-direction:column; gap:2px;">{meta_rows}</div>
        <details style="margin-top:14px">
          <summary style="cursor:pointer;font-weight:500;font-size:0.9em;color:var(--body-text-color-subdued, #6b7280)">⚙️ Parameters used</summary>
          <div style="margin-top:8px">{settings_items}</div>
        </details>
      </div>

      <!-- Transcript -->
      <div {card}>
        <h4 style="margin:0 0 12px;font-size:1.05em;color:var(--body-text-color, #111827)">📝 Transcript (SRT)</h4>
        <div style="max-height:350px;overflow-y:auto;background:var(--background-fill-primary,#fff);
                    border:1px solid var(--border-color-primary,#e5e7eb);border-radius:6px;
                    padding:16px;white-space:pre-wrap;font-family:'Fira Code',monospace;
                    font-size:0.85em;line-height:1.7;color:var(--body-text-color, #374151)">{srt_escaped}</div>
      </div>
    </div>
    """

    audio_update = gr.update(visible=False, value=None)
    video_update = gr.update(visible=False, value=None)

    return header, audio_update, video_update, body


# ═══════════════════════════════════════════════════════════════════════════
# Tab 3 — AI Summarizer callbacks
# ═══════════════════════════════════════════════════════════════════════════

def get_completed_runs():
    jobs = list_all_jobs()
    choices = [
        (j.get("audio_filename", j["job_id"]), j["job_id"])
        for j in jobs if j.get("status") == "completed"
    ]
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


def get_summary_files(run_id: str):
    if not run_id:
        return gr.update(value=[])
    d = RUNS_DIR / run_id / "summaries"
    if not d.is_dir():
        return gr.update(value=[])
    return gr.update(value=[str(f) for f in d.iterdir() if f.is_file()])


def run_ai_summarizer(run_id, selected_tasks, custom_prompt, language):
    if not run_id:
        yield gr.update(visible=True, value=_status_md("error", "Error", "Please select a target run.", 0))
        return
    if not selected_tasks and not (custom_prompt or "").strip():
        yield gr.update(visible=True, value=_status_md("error", "Error", "Select at least one task or enter a custom prompt.", 0))
        return

    run_dir = RUNS_DIR / run_id
    transcript_path = run_dir / "transcript.json"
    if not transcript_path.is_file():
        # Edge Case Recovery for Stateless VM
        json_content = fetch_transcript_from_s3(run_id, "transcript.json")
        if json_content:
            run_dir.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text(json_content, encoding="utf-8")
        else:
            yield gr.update(visible=True, value=_status_md("error", "Error", f"Transcript not found locally or in S3 for {run_id}.", 0))
            return

    cmd = [sys.executable, str(_SCRIPT_DIR / "summarizer.py"), "--run-dir", str(run_dir)]
    if language:
        cmd += ["--language", language]
    if selected_tasks:
        cmd += ["--tasks", ",".join(selected_tasks)]
    if (custom_prompt or "").strip():
        cmd += ["--custom-prompt", custom_prompt.strip()]

    yield gr.update(visible=True, value=_status_md("processing", "Generating", "Running AI tasks…", 50))

    log_file = RUNS_DIR / run_id / "summarizer.log"
    _ansi = re.compile(r"\x1b\[[0-9;]*m")

    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            lf.write(f"Command: {' '.join(cmd)}\n\n--- LOGS ---\n")

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        with open(log_file, "a", encoding="utf-8") as lf:
            for line in (proc.stdout or []):
                sys.stdout.write(line)
                lf.write(_ansi.sub("", line))
        proc.wait()

        if proc.returncode == 0:
            yield gr.update(visible=True, value=_status_md("completed", "Done", "Summarization complete!", 100))
        else:
            yield gr.update(visible=True, value=_status_md("error", "Failed", f"Errors found — see `{log_file}`", 100))
    except Exception as e:
        yield gr.update(visible=True, value=_status_md("error", "Error", str(e), 100))


# ═══════════════════════════════════════════════════════════════════════════
# Gradio UI builder
# ═══════════════════════════════════════════════════════════════════════════

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Thai ASR Pipeline") as demo:

        gr.Markdown(
            '<div style="text-align:center;padding:20px 0 16px">'
            '<h1 style="font-size:1.5rem;font-weight:600;margin-bottom:4px">'
            "Thai ASR &amp; Speaker Diarization Pipeline</h1>"
            '<p style="color:#6b7280;font-size:0.9rem">Enterprise Speech-to-Text Processing</p>'
            "</div>"
        )

        with gr.Tabs():

            # ── Tab 1: New Transcription ───────────────────────────────────
            with gr.TabItem("New Transcription"):
                with gr.Column():
                    gr.Markdown("### Input Source (Choose One)")
                    file_input = gr.File(
                        label="Upload Audio or Video File (.mp3, .wav, .mp4, …)",
                        type="filepath", file_types=["audio", "video"],
                    )
                    youtube_url = gr.Textbox(
                        label="Or Paste Any URL (YouTube, TikTok, FB, Drive, Direct Link)",
                        placeholder="https://www.youtube.com/watch?v=… or https://example.com/audio.mp3",
                        lines=1,
                    )

                    with gr.Accordion("▶ Advanced Parameters", open=False):
                        gr.Markdown("**Audio Preprocessing**")
                        prop_decrease = gr.Slider(0.1, 1.0, step=0.05, value=0.6, label="Noise Reduction Strength")
                        stationary_noise = gr.Checkbox(label="Stationary Noise Mode (AC/fan)", value=True)
                        skip_preprocess  = gr.Checkbox(label="Skip Preprocessing", value=True)

                        gr.Markdown("**Speaker Diarization**")
                        min_speakers = gr.Number(label="Min Speakers (0=auto)", value=0, precision=0)
                        max_speakers = gr.Number(label="Max Speakers (0=auto)", value=0, precision=0)

                        gr.Markdown("**ASR (Whisper)**")
                        batch_size = gr.Slider(1, 8, step=1, value=1, label="Batch Size")

                    with gr.Row():
                        start_btn  = gr.Button("Submit Job", variant="primary")
                        cancel_btn = gr.Button("Cancel",     variant="secondary")

                    status_container = gr.Column(visible=False)
                    with status_container:
                        status_display = gr.Markdown(
                            value=_status_md("idle", "Idle", "Ready. Upload a file to begin.", 0)
                        )

                results_container = gr.Column(visible=False)
                with results_container:
                    gr.Markdown("---\n### Results")
                    with gr.Tabs():
                        with gr.TabItem("Transcript (JSON)"):
                            json_output = gr.Code(label="transcript.json", language="json", interactive=False)
                        with gr.TabItem("Subtitles (SRT)"):
                            srt_output = gr.Code(label="transcript.srt", language=None, interactive=False)
                        with gr.TabItem("Processed Audio"):
                            audio_output = gr.Audio(label="16 kHz mono", type="filepath", interactive=False)

                all_inputs = [
                    file_input, youtube_url,
                    prop_decrease, stationary_noise, skip_preprocess,
                    min_speakers, max_speakers, batch_size,
                ]
                start_event = start_btn.click(
                    fn=lambda: (gr.update(visible=True), gr.update(interactive=False)),
                    inputs=[], outputs=[status_container, start_btn],
                    show_progress="hidden",
                ).then(
                    fn=start_processing,
                    inputs=all_inputs,
                    outputs=[status_display, results_container, json_output, srt_output, audio_output],
                    show_progress="hidden",
                ).then(
                    fn=lambda: gr.update(interactive=True),
                    inputs=[], outputs=[start_btn],
                    show_progress="hidden",
                )
                cancel_btn.click(
                    fn=cancel_processing,
                    inputs=[], outputs=[status_display],
                    cancels=[start_event],
                    show_progress="hidden",
                )

            # ── Tab 2: History ─────────────────────────────────────────────
            with gr.TabItem("History (Jobs)") as history_tab:
                with gr.Row(equal_height=True):
                    with gr.Column(scale=9):
                        gr.Markdown("### 📂 Job History")
                    with gr.Column(scale=1, min_width=100):
                        refresh_btn = gr.Button("Refresh", size="sm", min_width=100)

                history_table = gr.Dataframe(
                    headers=HISTORY_HEADERS,
                    datatype=["str"] * len(HISTORY_HEADERS),
                    column_widths=["35%", "25%", "15%", "10%", "15%"],
                    interactive=False, wrap=False,
                    row_count=(5, "dynamic"),
                )

                gr.Markdown("---")

                _empty_header = (
                    "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom: 12px;'>"
                    "<h3 style='margin:0'>🔍 Quick View</h3>"
                    "</div>"
                )
                detail_header = gr.HTML(_empty_header)
                detail_audio = gr.Audio(
                    label="🔊 Audio Player", type="filepath",
                    interactive=False, visible=False,
                )
                detail_video = gr.Video(
                    label="🎥 Video Player",
                    interactive=False, visible=False,
                    height=360,
                )
                detail_body = gr.HTML(
                    "<em style='color:var(--body-text-color-subdued, #9ca3af)'>👆 Select a row from the table above to view details.</em>"
                )

                history_table.select(
                    fn=view_job_details,
                    inputs=[], outputs=[detail_header, detail_audio, detail_video, detail_body],
                    trigger_mode="always_last"
                )

                def _refresh_table_only():
                    """Refresh only the table — never touch detail outputs."""
                    jobs = list_all_jobs()
                    return [
                        [
                            j.get("audio_filename", "—"),
                            j.get("model_used", "—"),
                            _status_badge(j.get("status", "unknown")),
                            j.get("audio_duration", "—"),
                            j.get("created_at", "—"),
                        ]
                        for j in jobs
                    ]

                refresh_btn.click(
                    fn=_refresh_table_only,
                    inputs=[], outputs=[history_table],
                )
                history_tab.select(
                    fn=_refresh_table_only,
                    inputs=[], outputs=[history_table],
                )

            # ── Tab 3: AI Summarizer ───────────────────────────────────────
            with gr.TabItem("AI Summarizer") as ai_summarizer_tab:
                gr.Markdown("### 🤖 Generate Artifacts from Transcripts")
                with gr.Row(equal_height=True):
                    with gr.Column(scale=9):
                        gr.Markdown("<h3 style='margin:0;padding-top:8px'>Target Run</h3>")
                    with gr.Column(scale=1, min_width=80):
                        sum_refresh = gr.Button("Refresh", size="sm")

                sum_run_id = gr.Dropdown(show_label=False, choices=[], interactive=True)

                sum_language = gr.Dropdown(
                    label="Output Language",
                    choices=["Thai", "English", "Japanese", "Chinese"],
                    value="Thai",
                    interactive=True
                )

                sum_tasks  = gr.CheckboxGroup(
                    label="Preset Tasks",
                    choices=[
                        "action_items", "backlogs", "kanban",
                        "executive_summary", "mom", "sop",
                        "slides", "standup", "followup_email",
                        "next_agenda", "faq", "mindmap",
                    ],
                    value=["executive_summary", "action_items"],
                )
                sum_prompt = gr.Textbox(
                    label="Custom AI Prompt (Optional)", lines=3,
                    placeholder="E.g., Summarize only the budget discussions…",
                )
                gr.Markdown("---")
                sum_logs  = gr.Markdown(visible=False)
                sum_btn   = gr.Button("✨ Generate Summary", variant="primary", size="lg")
                sum_files = gr.File(label="Generated Artifacts", interactive=False, file_count="multiple")

                # Summarizer events (load only for this tab's dropdown, lightweight)
                demo.load(fn=get_completed_runs, outputs=[sum_run_id])
                sum_refresh.click(fn=get_completed_runs, outputs=[sum_run_id])
                ai_summarizer_tab.select(
                    fn=get_completed_runs, 
                    inputs=[], 
                    outputs=[sum_run_id]
                ).then(
                    fn=get_summary_files, 
                    inputs=[sum_run_id], 
                    outputs=[sum_files]
                )
                sum_run_id.change(fn=get_summary_files, inputs=[sum_run_id], outputs=[sum_files])
                sum_btn.click(
                    fn=lambda: gr.update(interactive=False), outputs=[sum_btn],
                ).then(
                    fn=run_ai_summarizer,
                    inputs=[sum_run_id, sum_tasks, sum_prompt, sum_language],
                    outputs=[sum_logs], show_progress="hidden",
                ).then(
                    fn=get_summary_files, inputs=[sum_run_id], outputs=[sum_files],
                ).then(
                    fn=lambda: gr.update(interactive=True), outputs=[sum_btn],
                )

    return demo


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ensure_dirs()
    reset_state()
    demo = build_ui()
    print("\nThai ASR Web UI starting…")

    # Optional authentication via environment variables
    _gradio_user = os.getenv("GRADIO_USERNAME", "").strip()
    _gradio_pass = os.getenv("GRADIO_PASSWORD", "").strip()
    _auth = (_gradio_user, _gradio_pass) if _gradio_user and _gradio_pass else None
    if _auth:
        print("  🔒 Authentication enabled (GRADIO_USERNAME set)")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        auth=_auth,
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        show_error=True,
        allowed_paths=[str(RUNS_DIR.resolve()), str(UPLOADS_DIR.resolve())],
        theme=gr.themes.Monochrome(
            font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("Fira Code"), "ui-monospace", "Consolas", "monospace"],
        ),
        css=".gradio-container { max-width: 1300px !important; width: 100% !important; margin: auto; }",
    )

