#!/usr/bin/env python3
"""Centralized validation utilities for input sanitization.

Prevents Path Traversal, S3 Key Injection, and other input-based attacks
across all modules (app.py, mcp_server.py, s3_uploader.py).
"""

from __future__ import annotations

import re
from pathlib import Path

# ── Compiled patterns ──────────────────────────────────────────────────────
_SAFE_RUN_ID = re.compile(r"^run_\d{8}_\d{6}$")
_SAFE_FILENAME = re.compile(r"^[\w.\-]+$")


def validate_run_id(run_id: str) -> str:
    """Validate run_id matches the expected `run_YYYYMMDD_HHMMSS` pattern.

    Raises:
        ValueError: If the format is invalid (possible path traversal).
    """
    if not isinstance(run_id, str) or not _SAFE_RUN_ID.match(run_id):
        raise ValueError(f"Invalid run_id format: '{run_id}'")
    return run_id


def validate_s3_filename(filename: str) -> str:
    """Validate a filename is safe for S3 key construction.

    Rejects path separators, traversal sequences, and non-alphanumeric chars.

    Raises:
        ValueError: If the filename contains dangerous characters.
    """
    if not isinstance(filename, str) or not filename:
        raise ValueError("Filename must be a non-empty string")
    if ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Path traversal detected in filename: '{filename}'")
    if not _SAFE_FILENAME.match(filename):
        raise ValueError(f"Invalid filename characters: '{filename}'")
    return filename


def safe_run_dir(base_dir: Path, run_id: str) -> Path:
    """Construct a validated, resolved run directory path.

    Ensures the resulting path stays within base_dir.

    Args:
        base_dir: The parent directory (e.g., RUNS_DIR).
        run_id:   The run identifier to validate.

    Returns:
        Resolved Path to the run directory.

    Raises:
        ValueError: If run_id is invalid or resolves outside base_dir.
    """
    validate_run_id(run_id)
    resolved = (base_dir / run_id).resolve()
    if not resolved.is_relative_to(base_dir.resolve()):
        raise ValueError("Path traversal detected")
    return resolved
