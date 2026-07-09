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

import re
import sys
import shutil
import subprocess
import time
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

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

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

# Sentinel for DownloadButton reset
_NO_DL = (
    gr.update(visible=False), gr.update(visible=False),
    gr.update(visible=False), gr.update(visible=False),
)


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

    if not file_input and not (youtube_url or "").strip():
        yield _err("Please upload a file or provide a YouTube URL.")
        return

    ensure_dirs()

    # ── YouTube download ──────────────────────────────────────────────────
    if (youtube_url or "").strip():
        yield (_status_md("processing", "Downloading", "Downloading audio via RapidAPI…", 0),
               gr.update(visible=True), "", "", None)
        try:
            from download_rapid import extract_video_id
            vid = extract_video_id(youtube_url.strip())
            if not vid:
                yield _err("Invalid YouTube URL — could not extract video ID.")
                return
            result = subprocess.run(
                [sys.executable, "download_rapid.py", youtube_url.strip(), "-o", str(UPLOADS_DIR)],
                capture_output=True, text=True, check=True,
            )
            stable_path = next(
                (ln.split("FINAL_PATH:")[1].strip()
                 for ln in result.stdout.splitlines()
                 if ln.startswith("FINAL_PATH:")),
                None,
            )
            if not stable_path:
                yield _err("Download completed but could not determine output path.")
                return
        except subprocess.CalledProcessError as e:
            yield _err(f"RapidAPI download failed:\n{e.stderr[:500]}")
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

    # ── Build settings & launch ───────────────────────────────────────────
    settings = PipelineSettings(
        batch_size=int(batch_size),
        skip_preprocess=bool(skip_preprocess),
        prop_decrease=float(prop_decrease),
        stationary_noise=bool(stationary_noise),
        min_speakers=int(min_speakers) if min_speakers and int(min_speakers) > 0 else None,
        max_speakers=int(max_speakers) if max_speakers and int(max_speakers) > 0 else None,
    )
    start_pipeline_thread(file_path=stable_path, settings=settings, owner="anonymous")

    yield (_status_md("processing", "Starting", "Initializing job…", 0),
           gr.update(visible=True), "", "", None)

    # ── Poll loop ─────────────────────────────────────────────────────────
    while True:
        time.sleep(1.0)
        state  = read_state()
        status = state.get("status", "idle")
        phase  = state.get("phase", "")
        msg    = state.get("progress_message", "")
        pct    = state.get("progress_pct", 0)
        md     = _status_md(status, phase, msg, pct)

        if status == "completed":
            j, s, a = _load_results(state.get("output_dir", ""))
            yield md, gr.update(visible=True), j, s, a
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

def refresh_history():
    """Scan run directories and return table rows + reset detail panel."""
    jobs = list_all_jobs()
    rows = [
        [
            j.get("audio_filename", "—"),
            j.get("model_used", "—"),
            _status_badge(j.get("status", "unknown")),
            j.get("audio_duration", "—"),
            j.get("created_at", "—"),
        ]
        for j in jobs
    ]
    return rows, gr.update(visible=False), "", "", "", None, *_NO_DL


def view_job_details(evt: gr.SelectData):
    """Populate Quick View panel when a row is selected."""
    if evt is None or evt.index is None:
        return gr.update(visible=False), "", "", "", None, *_NO_DL

    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
    jobs = list_all_jobs()
    if not (0 <= row_idx < len(jobs)):
        return gr.update(visible=False), "", "", "", None, *_NO_DL

    job  = jobs[row_idx]
    jid  = job["job_id"]
    run_dir = RUNS_DIR / jid

    if not run_dir.is_dir():
        gr.Warning(f"Run directory not found: {jid}")
        return gr.update(visible=False), "", "", "", None, *_NO_DL

    meta = load_metadata(run_dir)
    _, srt_text, audio_path = _load_results(str(run_dir))

    def _row(label, value):
        return f"<div style='margin-bottom:5px'><strong>{label}:</strong> {value}</div>"

    meta_md = "\n".join([
        _row("ID",              jid),
        _row("Status",          _status_badge(meta.get("status", "unknown"))),
        _row("Model",           meta.get("model_used", "—")),
        _row("File",            meta.get("audio_filename", "—")),
        _row("File size",       f"{meta.get('file_size_mb', '—')} MB"),
        _row("Duration",        f"{meta.get('audio_duration', '—')} ({meta.get('audio_duration_seconds', 0)}s)"),
        _row("Created",         meta.get("created_at", "—")),
        _row("Started",         meta.get("started_at", "—")),
        _row("Completed",       meta.get("completed_at", "—")),
        _row("Transcribe time", _fmt_time(meta.get("transcribe_time", 0))),
        _row("Realtime factor", f"{meta.get('realtime_factor', 0)}x"),
    ])

    settings = meta.get("settings", {})
    if settings:
        items = "".join(f"<li><strong>{k}</strong>: <code>{v}</code></li>" for k, v in settings.items())
    else:
        items = "<li><em>No parameters recorded.</em></li>"
    params_md = f"<ul style='font-size:0.9em;color:#4b5563'>{items}</ul>"

    def _dl(name):
        p = run_dir / name
        return gr.update(value=str(p), visible=p.is_file())

    return (
        gr.update(visible=True),
        meta_md,
        params_md,
        srt_text or "_(no transcript)_",
        audio_path,
        _dl("transcript.txt"),
        _dl("transcript.srt"),
        _dl("transcript.vtt"),
        _dl("transcript.json"),
    )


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


def run_ai_summarizer(run_id, selected_tasks, custom_prompt):
    if not run_id:
        yield gr.update(visible=True, value=_status_md("error", "Error", "Please select a target run.", 0))
        return
    if not selected_tasks and not (custom_prompt or "").strip():
        yield gr.update(visible=True, value=_status_md("error", "Error", "Select at least one task or enter a custom prompt.", 0))
        return

    cmd = [sys.executable, "summarizer.py", "--run-dir", str(RUNS_DIR / run_id)]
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
                        label="Or Paste YouTube URL",
                        placeholder="https://www.youtube.com/watch?v=…",
                        lines=1,
                    )

                    with gr.Accordion("▶ Advanced Parameters", open=False):
                        gr.Markdown("**Audio Preprocessing**")
                        prop_decrease = gr.Slider(0.1, 1.0, step=0.05, value=0.6, label="Noise Reduction Strength")
                        stationary_noise = gr.Checkbox(label="Stationary Noise Mode (AC/fan)", value=True)
                        skip_preprocess  = gr.Checkbox(label="Skip Preprocessing", value=False)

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
                    fn=lambda: gr.update(visible=True),
                    inputs=[], outputs=[status_container],
                ).then(
                    fn=start_processing,
                    inputs=all_inputs,
                    outputs=[status_display, results_container, json_output, srt_output, audio_output],
                )
                cancel_btn.click(
                    fn=cancel_processing,
                    inputs=[], outputs=[status_display],
                    cancels=[start_event],
                )

            # ── Tab 2: History ─────────────────────────────────────────────
            with gr.TabItem("History (Jobs)") as history_tab:
                with gr.Row(equal_height=True):
                    with gr.Column(scale=9):
                        gr.Markdown("### Job History")
                    with gr.Column(scale=1, min_width=100):
                        refresh_btn = gr.Button("🔄 Refresh", size="sm", min_width=100)

                history_table = gr.Dataframe(
                    headers=HISTORY_HEADERS,
                    datatype=["str"] * len(HISTORY_HEADERS),
                    interactive=False, wrap=True,
                    row_count=(5, "dynamic"),
                )

                quick_view = gr.Column(visible=False)
                with quick_view:
                    gr.Markdown("---")
                    with gr.Row(equal_height=True):
                        with gr.Column(scale=5):
                            gr.Markdown("### Quick View")
                        with gr.Column(scale=2, min_width=200):
                            with gr.Row():
                                btn_dl_txt  = gr.DownloadButton("TXT",  visible=False, size="sm", min_width=50)
                                btn_dl_srt  = gr.DownloadButton("SRT",  visible=False, size="sm", min_width=50)
                                btn_dl_vtt  = gr.DownloadButton("VTT",  visible=False, size="sm", min_width=50)
                                btn_dl_json = gr.DownloadButton("JSON", visible=False, size="sm", min_width=50)
                    with gr.Column():
                        metadata_view = gr.Markdown("Select a row to view details.")
                        with gr.Accordion("⚙️ Parameters used", open=False):
                            params_view = gr.Markdown("")
                    with gr.Group():
                        detail_audio = gr.Audio(label="Processed Audio", type="filepath", interactive=False)
                        detail_srt   = gr.Textbox(label="Transcript (SRT)", lines=12, max_lines=12, interactive=False)

                # All outputs for refresh and select
                _detail_outputs = [
                    quick_view, metadata_view, params_view,
                    detail_srt, detail_audio,
                    btn_dl_txt, btn_dl_srt, btn_dl_vtt, btn_dl_json,
                ]
                _refresh_outputs = [history_table] + _detail_outputs

                refresh_btn.click(
                    fn=refresh_history,
                    inputs=[], outputs=_refresh_outputs,
                )
                history_table.select(
                    fn=view_job_details,
                    inputs=[], outputs=_detail_outputs,
                )
                history_tab.select(
                    fn=refresh_history,
                    inputs=[], outputs=_refresh_outputs,
                )

            # ── Tab 3: AI Summarizer ───────────────────────────────────────
            with gr.TabItem("AI Summarizer"):
                gr.Markdown("### 🤖 Generate Artifacts from Transcripts")
                with gr.Row(equal_height=True):
                    with gr.Column(scale=9):
                        gr.Markdown("<h3 style='margin:0;padding-top:8px'>Target Run</h3>")
                    with gr.Column(scale=1, min_width=80):
                        sum_refresh = gr.Button("Refresh", size="sm")

                sum_run_id = gr.Dropdown(show_label=False, choices=[], interactive=True)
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
                sum_run_id.change(fn=get_summary_files, inputs=[sum_run_id], outputs=[sum_files])
                sum_btn.click(
                    fn=lambda: gr.update(interactive=False), outputs=[sum_btn],
                ).then(
                    fn=run_ai_summarizer,
                    inputs=[sum_run_id, sum_tasks, sum_prompt],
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
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        theme=gr.themes.Monochrome(
            font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("Fira Code"), "ui-monospace", "Consolas", "monospace"],
        ),
        css=".gradio-container { max-width: 1300px !important; width: 100% !important; margin: auto; }",
    )
