#!/usr/bin/env python3
"""
Thai Automatic Speech Recognition (ASR) & Speaker Diarization Pipeline
======================================================================
(Lightweight HTTP Client Mode)

This script delegates all heavy ML processing to the Model API running
on port 8001. It uploads the audio file via HTTP POST, waits for the
response, and saves the JSON/SRT outputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("thai-asr-pipeline")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_SR = 16_000
MODEL_API_URL = os.environ.get("MODEL_API_URL", "http://localhost:8001")


class PipelineCancelled(Exception):
    """Raised when the pipeline detects a cancel request via state_callback."""
    pass


# ═══════════════════════════════════════════════════════════════════════════
# Output Generation Functions
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_srt_ts(seconds: float) -> str:
    """Convert fractional seconds to SRT timestamp  HH:MM:SS,mmm ."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def _fmt_vtt_ts(seconds: float) -> str:
    """Convert fractional seconds to VTT timestamp  HH:MM:SS.mmm ."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def save_json(results: list[dict], path: Path) -> None:
    """Save transcription results as pretty-printed JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("JSON output saved → %s", path)

def save_srt(results: list[dict], path: Path) -> None:
    """Save transcription results in SRT subtitle format."""
    lines: list[str] = []
    for idx, r in enumerate(results, start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_ts(r['start'])} --> {_fmt_srt_ts(r['end'])}")
        lines.append(f"[{r['speaker']}] {r['text']}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info("SRT  output saved → %s", path)

def save_vtt(results: list[dict], path: Path) -> None:
    """Save transcription results in WebVTT format."""
    lines: list[str] = ["WEBVTT", ""]
    for idx, r in enumerate(results, start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_vtt_ts(r['start'])} --> {_fmt_vtt_ts(r['end'])}")
        lines.append(f"[{r['speaker']}] {r['text']}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info("VTT  output saved → %s", path)

def save_txt(results: list[dict], path: Path) -> None:
    """Save transcription results as plain text."""
    lines = [f"[{r['speaker']}] {r['text']}" for r in results]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log.info("TXT  output saved → %s", path)


# ═══════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Thai ASR + Speaker Diarization Pipeline (HTTP Client)",
    )
    p.add_argument(
        "input_audio",
        type=str,
        help="Path to the input audio file (WAV, MP3, FLAC, M4A, …).",
    )
    p.add_argument(
        "-o", "--output-dir",
        type=str,
        default="output",
        help="Directory for all output artefacts (default: ./output).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="ASR batch size (default: 1).",
    )
    p.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip preprocessing (useful when audio is already clean).",
    )
    p.add_argument("--prop-decrease", type=float, default=0.6, help="Noise reduction strength")
    p.add_argument("--stationary-noise", action="store_true", help="Stationary noise mode")
    p.add_argument("--min-speakers", type=int, default=0, help="Min speakers for diarization")
    p.add_argument("--max-speakers", type=int, default=0, help="Max speakers for diarization")
    return p.parse_args()

def _fmt_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}m {s:.1f}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m {s:.1f}s"

def main() -> None:
    args = parse_args()
    input_path = Path(args.input_audio).resolve()
    
    if not input_path.is_file():
        log.error("File not found: %s", input_path)
        sys.exit(1)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ── Create run directory ──
    run_dir = output_dir / "runs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("═" * 60)
    log.info("  Thai ASR Pipeline — HTTP Client Mode")
    log.info("  Input   : %s", input_path)
    log.info("  API     : %s", MODEL_API_URL)
    log.info("  Output  : %s", run_dir)
    log.info("═" * 60)
    
    # ── Send to Model API ──
    log.info("Sending audio to Model API at %s/pipeline ...", MODEL_API_URL)
    t0 = time.time()
    
    try:
        with open(input_path, "rb") as f:
            resp = requests.post(
                f"{MODEL_API_URL}/pipeline",
                files={"audio": (input_path.name, f)},
                data={
                    "batch_size": args.batch_size,
                    "skip_preprocess": str(args.skip_preprocess).lower(),
                    "prop_decrease": str(args.prop_decrease),
                    "stationary_noise": str(args.stationary_noise).lower(),
                    "min_speakers": str(args.min_speakers),
                    "max_speakers": str(args.max_speakers),
                },
                timeout=3600,
            )
        resp.raise_for_status()
    except requests.ConnectionError:
        log.error("❌ Cannot connect to Model API at %s. Is model_api.py running?", MODEL_API_URL)
        sys.exit(1)
    except requests.HTTPError as e:
        log.error("❌ Model API error: %s", e)
        log.error("Response: %s", resp.text[:500] if resp.text else "(empty)")
        sys.exit(1)
    except requests.Timeout:
        log.error("❌ Request timed out after 3600 seconds.")
        sys.exit(1)
    
    data = resp.json()
    results = data["results"]
    
    # ── Save outputs ──
    json_path = run_dir / "transcript.json"
    srt_path = run_dir / "transcript.srt"
    vtt_path = run_dir / "transcript.vtt"
    txt_path = run_dir / "transcript.txt"
    
    save_json(results, json_path)
    save_srt(results, srt_path)
    save_vtt(results, vtt_path)
    save_txt(results, txt_path)
    
    total_elapsed = time.time() - t0
    
    # ── Print summary ──
    log.info("═" * 60)
    log.info("  ✅ Pipeline Complete")
    log.info("  Speakers        : %d", data.get("num_speakers", 0))
    log.info("  Segments        : %d", data.get("total_segments", 0))
    log.info("  Preprocessing   : %s", _fmt_elapsed(data.get("preprocessing_seconds", 0)))
    log.info("  Diarization     : %s", _fmt_elapsed(data.get("diarization_seconds", 0)))
    log.info("  Transcription   : %s", _fmt_elapsed(data.get("transcription_seconds", 0)))
    log.info("  API Total       : %s", _fmt_elapsed(data.get("total_seconds", 0)))
    log.info("  Overall (incl. net) : %s", _fmt_elapsed(total_elapsed))
    log.info("  Output          : %s", run_dir)
    log.info("═" * 60)


if __name__ == "__main__":
    main()
