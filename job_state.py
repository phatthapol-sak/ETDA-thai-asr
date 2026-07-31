#!/usr/bin/env python3
"""Job State Manager — thread-safe, file-backed state for the ASR pipeline.

All four modules (main.py, pipeline_runner.py, app.py, mcp_server.py) share
pipeline state through a single JSON file: output/job_state.json

State schema:
    {
        "status":           "idle" | "processing" | "completed" | "error" | "canceled",
        "phase":            "Preprocessing" | "Diarization" | "ASR" | "Output" | "",
        "progress_pct":     0–100,
        "progress_message": "<human-readable message>",
        "run_dir":          "/absolute/path/to/run_YYYYMMDD_HHMMSS" | null,
        "error":            "<error string>" | null,
        "updated_at":       "<ISO timestamp>",
    }
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.resolve()
OUTPUT_DIR = BASE_DIR / "output"
STATE_FILE = OUTPUT_DIR / "job_state.json"

# ── Thread-safety lock ─────────────────────────────────────────────────────
_lock = threading.Lock()

# ── Cross-process file lock (for multi-container safety) ──────────────────
_file_lock = FileLock(str(STATE_FILE) + ".lock")

# ── Default state ──────────────────────────────────────────────────────────
_DEFAULT_STATE: dict[str, Any] = {
    "status":           "idle",
    "phase":            "",
    "progress_pct":     0,
    "progress_message": "",
    "run_dir":          None,
    "run_id":           None,
    "error":            None,
    "updated_at":       "",
}


# ═══════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════

def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(state: dict[str, Any]) -> None:
    """Atomically write state dict to disk (caller must hold _lock).

    Uses write-to-temp + os.replace for atomic updates, preventing
    partial reads on shared volumes (e.g., Docker shared mounts).
    """
    _ensure_output_dir()
    tmp_path = STATE_FILE.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(str(tmp_path), str(STATE_FILE))


def _read() -> dict[str, Any]:
    """Read state from disk (caller must hold _lock)."""
    if not STATE_FILE.is_file():
        return dict(_DEFAULT_STATE)
    try:
        raw = STATE_FILE.read_text(encoding="utf-8")
        data = json.loads(raw)
        # Back-fill any keys added in newer versions
        merged = dict(_DEFAULT_STATE)
        merged.update(data)
        return merged
    except (json.JSONDecodeError, OSError):
        return dict(_DEFAULT_STATE)


# ═══════════════════════════════════════════════════════════════════════════
# Public API — read
# ═══════════════════════════════════════════════════════════════════════════

def read_state() -> dict[str, Any]:
    """Return a copy of the current job state dict."""
    with _file_lock:
        with _lock:
            return _read()


def is_canceled() -> bool:
    """Return True if the current job has been canceled."""
    with _file_lock:
        with _lock:
            return _read().get("status") == "canceled"


def list_runs() -> list[str]:
    """Return a sorted list of all run directory names (newest first).

    Scans output/runs/ for directories matching the 'run_YYYYMMDD_HHMMSS'
    pattern and returns their names.
    """
    runs_dir = OUTPUT_DIR / "runs"
    if not runs_dir.is_dir():
        return []
    names = sorted(
        [d.name for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("run_")],
        reverse=True,
    )
    return names


# ═══════════════════════════════════════════════════════════════════════════
# Public API — write
# ═══════════════════════════════════════════════════════════════════════════

def update_state(**kwargs: Any) -> None:
    """Merge *kwargs* into the current state and persist to disk.

    Only known keys from _DEFAULT_STATE are merged; unknown keys are ignored.
    Always sets 'updated_at' to the current UTC timestamp.
    """
    with _file_lock:
        with _lock:
            state = _read()
            for key, value in kwargs.items():
                if key in _DEFAULT_STATE:
                    state[key] = value
            state["updated_at"] = _now_iso()
            _write(state)


def set_started(run_dir: str) -> None:
    """Transition to 'processing' status and record the run directory."""
    from pathlib import Path as _Path
    with _file_lock:
        with _lock:
            state = _read()
            state["status"]           = "processing"
            state["phase"]            = "Starting"
            state["progress_pct"]     = 0
            state["progress_message"] = "Pipeline starting…"
            state["run_dir"]          = run_dir
            state["run_id"]           = _Path(run_dir).name if run_dir else None
            state["error"]            = None
            state["updated_at"]       = _now_iso()
            _write(state)


def set_completed() -> None:
    """Transition to 'completed' status."""
    with _file_lock:
        with _lock:
            state = _read()
            state["status"]           = "completed"
            state["phase"]            = "Done"
            state["progress_pct"]     = 100
            state["progress_message"] = "Pipeline completed successfully."
            state["error"]            = None
            state["updated_at"]       = _now_iso()
            _write(state)


def set_error(message: str) -> None:
    """Transition to 'error' status and record the error message."""
    with _file_lock:
        with _lock:
            state = _read()
            state["status"]           = "error"
            state["phase"]            = "Error"
            state["progress_pct"]     = 0
            state["progress_message"] = f"Error: {message}"
            state["error"]            = message
            state["updated_at"]       = _now_iso()
            _write(state)


def set_canceled() -> None:
    """Transition to 'canceled' status."""
    with _file_lock:
        with _lock:
            state = _read()
            state["status"]           = "canceled"
            state["phase"]            = "Canceled"
            state["progress_pct"]     = 0
            state["progress_message"] = "Job canceled by user."
            state["updated_at"]       = _now_iso()
            _write(state)


def reset_state() -> None:
    """Reset state to idle (call before starting a new job)."""
    with _file_lock:
        with _lock:
            state = dict(_DEFAULT_STATE)
            state["updated_at"] = _now_iso()
            _write(state)
