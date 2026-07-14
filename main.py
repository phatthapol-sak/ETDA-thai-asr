#!/usr/bin/env python3
"""
Thai Automatic Speech Recognition (ASR) & Speaker Diarization Pipeline
======================================================================

Pipeline stages:
  1. Audio Preprocessing   – dereverberation (nara_wpe) + noise reduction (noisereduce)
  2. Speaker Diarization   – pyannote/speaker-diarization-3.1
  3. VRAM Cleanup           – explicit GPU memory reclamation
  4. Thai ASR               – nectec/Pathumma-whisper-th-large-v3  (bfloat16 / float16)
  5. Output Generation      – JSON + SRT

Optimised for NVIDIA RTX 4090 (24 GB VRAM, CUDA).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Cancellation Exception
# ---------------------------------------------------------------------------
class PipelineCancelled(Exception):
    """Raised when the pipeline detects a cancel request via state_callback."""
    pass

# ---------------------------------------------------------------------------
# PyTorch 2.6+ Compatibility Patch
# ---------------------------------------------------------------------------
# PyTorch 2.6 changed torch.load() default from weights_only=False to True.
# pyannote.audio 3.x checkpoints contain objects (e.g. TorchVersion) that
# fail safe-unpickling, and lightning_fabric explicitly passes
# weights_only=True.  We force the old behaviour here so that model loading
# succeeds.  This is safe because all checkpoints come from trusted sources
# (Hugging Face Hub gated models).
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ---------------------------------------------------------------------------
# Torchaudio 2.11+ Compatibility Patch for pyannote.audio
# ---------------------------------------------------------------------------
# torchaudio 2.11+ removed AudioMetaData, info, and list_audio_backends.
import torchaudio
if not hasattr(torchaudio, 'AudioMetaData'):
    import soundfile as sf
    class AudioMetaData:
        def __init__(self, sample_rate, num_frames, num_channels, bits_per_sample, encoding):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding
    torchaudio.AudioMetaData = AudioMetaData
    
    def _patched_info(filepath, *args, **kwargs):
        info = sf.info(filepath)
        return AudioMetaData(
            sample_rate=info.samplerate,
            num_frames=info.frames,
            num_channels=info.channels,
            bits_per_sample=16,
            encoding=info.subtype
        )
    torchaudio.info = _patched_info
if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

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
TARGET_SR = 16_000                          # 16 kHz mono – required by downstream models
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
ASR_MODEL = "nectec/Pathumma-whisper-th-large-v3"
DEFAULT_BATCH_SIZE = 1                       # safe default; increase if VRAM allows
MIN_SEGMENT_DURATION = 0.3                   # ignore segments shorter than 300 ms
MAX_SEGMENT_DURATION = 25.0                  # split segments longer than this (Whisper limit ≈ 30 s)


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 ─ Audio Preprocessing
# ═══════════════════════════════════════════════════════════════════════════

def load_audio(path: str | Path, run_dir: str | Path | None = None) -> tuple[np.ndarray, int]:
    """Load any audio file and return (samples, sample_rate).

    If an .mp4 is provided, it uses pydub to extract the audio,
    saves it immediately to preprocessed.wav in run_dir, and deletes the original mp4.
    """
    import os
    path = Path(path)
    
    if path.suffix.lower() == '.mp4':
        log.info(f"Extracting audio from MP4: {path}")
        from pydub import AudioSegment
        seg = AudioSegment.from_file(str(path), format="mp4")
        
        # Convert to 16kHz mono immediately
        seg = seg.set_frame_rate(16000).set_channels(1)
        
        if run_dir:
            out_path = Path(run_dir) / "preprocessed.wav"
            seg.export(str(out_path), format="wav")
            log.info(f"MP4 extracted and saved to {out_path}")
            
        sr = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.float64)
        samples /= np.iinfo(seg.array_type).max
        if seg.channels > 1:
            samples = samples.reshape(-1, seg.channels)
        data = samples
        
        # Disk Space Optimization: delete uploaded heavy mp4
        try:
            os.unlink(path)
            log.info(f"Deleted original MP4 file: {path}")
        except Exception as e:
            log.error(f"Failed to delete {path}: {e}")
            
    else:
        try:
            data, sr = sf.read(str(path), dtype="float64")
        except RuntimeError:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(str(path))
            sr = seg.frame_rate
            samples = np.array(seg.get_array_of_samples(), dtype=np.float64)
            samples /= np.iinfo(seg.array_type).max
            if seg.channels > 1:
                samples = samples.reshape(-1, seg.channels)
            data = samples

    # Ensure mono
    if data.ndim > 1:
        data = data.mean(axis=1)

    return data, sr


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio to *target_sr* using librosa."""
    if orig_sr == target_sr:
        return audio
    import librosa  # lazy import – heavy
    log.info("Resampling %d Hz → %d Hz …", orig_sr, target_sr)
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def _process_chunked(
    audio: np.ndarray,
    sr: int,
    process_fn,
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 2.0,
    label: str = "Processing",
    state_callback=None,
) -> np.ndarray:
    """Apply *process_fn* to audio in overlapping chunks with linear crossfade.

    This prevents RAM exhaustion on long files (e.g. 2+ hours) where doing
    a full STFT or spectral analysis in one shot would exceed memory.

    Args:
        audio:            1-D float array of samples.
        sr:               Sample rate.
        process_fn:       Callable(chunk, sr) → processed_chunk.
        chunk_seconds:    Duration of each processing chunk.
        overlap_seconds:  Overlap between adjacent chunks (for crossfade).
        label:            Label for the tqdm progress bar.
        state_callback:   Optional callable(message, pct) for progress updates.
                          If it returns True, cancellation is requested.

    Returns:
        Processed audio, same length as input.
    """
    total_samples = len(audio)
    chunk_size = int(chunk_seconds * sr)
    overlap = int(overlap_seconds * sr)
    step = chunk_size - overlap  # hop between chunk start positions

    # Short audio → process in one shot (no chunking overhead)
    if total_samples <= chunk_size:
        return process_fn(audio, sr)

    num_chunks = max(1, (total_samples - overlap + step - 1) // step)
    log.info("  Chunked processing: %d chunks of %.0fs (%.1fs overlap)",
             num_chunks, chunk_seconds, overlap_seconds)

    output = np.zeros(total_samples, dtype=audio.dtype)
    weight = np.zeros(total_samples, dtype=np.float64)

    for i in tqdm(range(num_chunks), desc=f"  {label}", unit="chunk"):
        # Check for cancellation
        if state_callback is not None:
            pct_done = int((i / num_chunks) * 100)
            canceled = state_callback(f"{label}: chunk {i+1}/{num_chunks}", pct_done)
            if canceled:
                raise PipelineCancelled(f"Cancelled during {label}")

        start = i * step
        end = min(start + chunk_size, total_samples)
        chunk = audio[start:end]

        processed = process_fn(chunk, sr)

        # Ensure processed chunk matches input length (some processors
        # may return slightly different lengths due to STFT framing).
        if len(processed) < len(chunk):
            processed = np.pad(processed, (0, len(chunk) - len(processed)))
        elif len(processed) > len(chunk):
            processed = processed[: len(chunk)]

        # Build a linear window for crossfading overlapping regions.
        win = np.ones(len(chunk), dtype=np.float64)
        if i > 0 and overlap > 0:
            # Fade-in on the left overlap
            fade_len = min(overlap, len(chunk))
            win[:fade_len] = np.linspace(0.0, 1.0, fade_len)
        if i < num_chunks - 1 and overlap > 0:
            # Fade-out on the right overlap
            fade_len = min(overlap, len(chunk))
            win[-fade_len:] = np.linspace(1.0, 0.0, fade_len)

        output[start:end] += processed * win
        weight[start:end] += win

    # Normalise by accumulated weights (avoid division by zero)
    mask = weight > 0
    output[mask] /= weight[mask]
    return output


def dereverberate(audio: np.ndarray, sr: int, state_callback=None) -> np.ndarray:
    """Apply WPE (Weighted Prediction Error) dereverberation.

    Processes audio in chunks to keep RAM usage bounded on long files.
    """
    from nara_wpe.wpe import wpe as nara_wpe_wpe              # core function
    from nara_wpe.utils import stft, istft                      # time↔freq helpers

    log.info("Dereverberation (nara_wpe) …")

    # STFT parameters tuned for 16 kHz speech
    stft_size = 512
    stft_shift = 128
    iterations = 5
    taps = 10
    delay = 3

    def _wpe_chunk(chunk: np.ndarray, sr: int) -> np.ndarray:
        """Run WPE on a single chunk."""
        mono = chunk[np.newaxis, :]
        Y = stft(mono, size=stft_size, shift=stft_shift).transpose(2, 0, 1)
        Z = nara_wpe_wpe(
            Y,
            taps=taps,
            delay=delay,
            iterations=iterations,
            statistics_mode="full",
        )
        z = istft(Z.transpose(1, 2, 0), size=stft_size, shift=stft_shift)
        return z[0, : len(chunk)]

    return _process_chunked(
        audio, sr, _wpe_chunk,
        chunk_seconds=60.0,    # 60 s per chunk ≈ 30 MB STFT matrix
        overlap_seconds=2.0,   # 2 s crossfade overlap
        label="Dereverberation",
        state_callback=state_callback,
    )


def reduce_noise(
    audio: np.ndarray, sr: int,
    prop_decrease: float = 0.6,
    stationary: bool = True,
    state_callback=None,
) -> np.ndarray:
    """Spectral-gating noise reduction via *noisereduce*, chunked for long files."""
    import noisereduce as nr  # lazy import

    log.info("Noise reduction (noisereduce) …")

    def _nr_chunk(chunk: np.ndarray, sr: int) -> np.ndarray:
        return nr.reduce_noise(
            y=chunk, sr=sr,
            prop_decrease=prop_decrease,
            stationary=stationary,
        )

    return _process_chunked(
        audio, sr, _nr_chunk,
        chunk_seconds=60.0,
        overlap_seconds=2.0,
        label="Noise reduction",
        state_callback=state_callback,
    )


def preprocess_audio(
    input_path: str | Path,
    output_path: str | Path,
    prop_decrease: float = 0.6,
    stationary: bool = True,
    state_callback=None,
) -> Path:
    """Full preprocessing: load → resample → dereverberate → denoise → save.

    Returns the path to the cleaned 16 kHz mono WAV file.
    """
    output_path = Path(output_path)

    # ── Load raw audio ──────────────────────────────────────────────
    audio, sr = load_audio(input_path, run_dir=output_path.parent)
    log.info("Loaded '%s'  (%d Hz, %.1f s)", input_path, sr, len(audio) / sr)

    # ── Resample to 16 kHz ──────────────────────────────────────────
    audio = resample(audio, sr, TARGET_SR)
    sr = TARGET_SR

    # ── Dereverberation ─────────────────────────────────────────────
    audio = dereverberate(audio, sr, state_callback=state_callback)

    # ── Noise reduction ─────────────────────────────────────────────
    audio = reduce_noise(
        audio, sr,
        prop_decrease=prop_decrease,
        stationary=stationary,
        state_callback=state_callback,
    )

    # ── Save cleaned WAV (16 kHz mono, PCM-16) ──────────────────────
    sf.write(str(output_path), audio, sr, subtype="PCM_16")
    log.info("Preprocessed audio saved → %s", output_path)
    return output_path


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 ─ Speaker Diarization
# ═══════════════════════════════════════════════════════════════════════════

def run_diarization(
    audio_path: Path,
    hf_token: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    state_callback=None,
) -> list[dict]:
    """Run pyannote speaker-diarization-3.1 and return a list of segments.

    Each segment dict: {"speaker": str, "start": float, "end": float}
    """
    from pyannote.audio import Pipeline as PyannotePipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    # pyannote.audio v3.x uses `use_auth_token`, v4.x+ uses `token`.
    # Detect the correct keyword by inspecting the function signature.
    import inspect
    import huggingface_hub
    huggingface_hub.login(hf_token)
    
    log.info("Loading diarization model: %s …", DIARIZATION_MODEL)
    pipeline = PyannotePipeline.from_pretrained(
        DIARIZATION_MODEL,
        use_auth_token=hf_token,
    )
    if pipeline is None:
        raise ValueError(
            f"Failed to load pyannote pipeline. Please verify that your HF_TOKEN is correct "
            f"and you have accepted the user agreements at:\n"
            f"1. https://hf.co/pyannote/speaker-diarization-3.1\n"
            f"2. https://hf.co/pyannote/segmentation-3.0"
        )

    # Move to GPU for RTX 4090 acceleration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)
    log.info("Diarization device: %s", device)

    # Build pipeline kwargs for speaker count hints
    pipe_kwargs: dict = {}
    if min_speakers is not None and min_speakers > 0:
        pipe_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None and max_speakers > 0:
        pipe_kwargs["max_speakers"] = max_speakers

    # Run diarization with a real-time progress bar via ProgressHook.
    log.info("Running diarization …")
    with ProgressHook() as hook:
        diarization = pipeline(str(audio_path), hook=hook, **pipe_kwargs)

    # Extract speaker segments with timestamps
    segments: list[dict] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        duration = turn.end - turn.start
        if duration < MIN_SEGMENT_DURATION:
            continue  # skip very short spurious segments
        segments.append({
            "speaker": speaker,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
        })

    log.info("Found %d speaker segments across %d speakers.",
             len(segments),
             len({s["speaker"] for s in segments}))

    # ── STEP 3: Strict VRAM cleanup ────────────────────────────────
    # Delete the diarization pipeline *before* loading the ASR model
    # so that the 24 GB VRAM budget is not exceeded.
    log.info("Releasing diarization model from GPU memory …")
    del pipeline
    del diarization
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated() / 1024**2
        log.info("GPU memory after cleanup: %.1f MiB allocated", allocated)

    return segments


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 ─ Thai ASR  (Pathumma-whisper-th-large-v3)
# ═══════════════════════════════════════════════════════════════════════════

def load_asr_pipeline(hf_token: str):
    """Load the Whisper-based Thai ASR model via HF transformers pipeline.

    Uses bfloat16 on Ampere+ GPUs (RTX 4090) for optimal throughput, with
    a float16 fallback for older hardware.
    """
    from transformers import pipeline as hf_pipeline

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # RTX 4090 (sm_89 / Ada Lovelace) supports bfloat16 natively.
    # Fall back to float16 on older cards.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
        dtype_name = "bfloat16"
    else:
        dtype = torch.float16
        dtype_name = "float16"

    log.info("Loading ASR model: %s  (dtype=%s, device=%s) …",
             ASR_MODEL, dtype_name, device)

    asr = hf_pipeline(
        task="automatic-speech-recognition",
        model=ASR_MODEL,
        torch_dtype=dtype,
        device=device,
        token=hf_token,
        model_kwargs={"attn_implementation": "sdpa"},  # Flash-Attention 2 / SDPA
    )

    log.info("ASR model loaded successfully.")
    return asr


def _split_long_segments(
    segments: list[dict],
    max_duration: float = MAX_SEGMENT_DURATION,
) -> list[dict]:
    """Split diarization segments longer than *max_duration* into sub-chunks.

    Whisper's mel-spectrogram encoder accepts at most ~30 s of audio.
    Splitting to ≤25 s keeps us within that limit with margin, and also
    reduces the chance of repetition-loop hallucinations.
    """
    out: list[dict] = []
    split_count = 0
    for seg in segments:
        duration = seg["end"] - seg["start"]
        if duration <= max_duration:
            out.append(seg)
        else:
            # Divide into roughly equal sub-chunks ≤ max_duration
            n_sub = int(np.ceil(duration / max_duration))
            sub_dur = duration / n_sub
            for j in range(n_sub):
                out.append({
                    "speaker": seg["speaker"],
                    "start": round(seg["start"] + j * sub_dur, 3),
                    "end": round(seg["start"] + (j + 1) * sub_dur, 3),
                })
            split_count += 1
    if split_count:
        log.info("Split %d long segments (>%.0fs) → %d total sub-segments.",
                 split_count, max_duration, len(out))
    return out


def transcribe_segments(
    asr_pipe,
    audio_path: Path,
    segments: list[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
    state_callback=None,
) -> list[dict]:
    """Transcribe each speaker segment independently.

    Processing segments individually avoids the repetition-loop
    hallucinations that Whisper exhibits on long continuous audio.
    Segments longer than MAX_SEGMENT_DURATION are automatically split
    into sub-chunks before transcription.
    """
    audio, sr = sf.read(str(audio_path), dtype="float32")
    assert sr == TARGET_SR, f"Expected {TARGET_SR} Hz, got {sr} Hz"
    total_samples = len(audio)

    # Split any overly long segments so Whisper doesn't choke (>30 s mel limit)
    segments = _split_long_segments(segments)

    results: list[dict] = []
    total_segs = len(segments)

    log.info("Transcribing %d segments …", total_segs)
    for idx, seg in enumerate(tqdm(
        segments,
        desc="ASR",
        unit="seg",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} segments "
                   "[{elapsed}<{remaining}, {rate_fmt}]",
    )):
        # Check for cancellation every segment
        if state_callback is not None:
            pct_done = int((idx / total_segs) * 100)
            canceled = state_callback(
                f"Transcribing segment {idx+1}/{total_segs}", pct_done
            )
            if canceled:
                raise PipelineCancelled("Cancelled during ASR")

        start_sample = int(seg["start"] * sr)
        end_sample = min(int(seg["end"] * sr), total_samples)
        chunk = audio[start_sample:end_sample]

        if len(chunk) < int(MIN_SEGMENT_DURATION * sr):
            continue

        # Run Whisper inference on this segment.
        # return_timestamps=True enables long-form generation as a safety
        # net in case a sub-chunk still slightly exceeds 30 s.
        out = asr_pipe(
            chunk,
            generate_kwargs={
                "language": "th",
                "task": "transcribe",
                "condition_on_previous_text": False,
                "no_repeat_ngram_size": 3,
                "repetition_penalty": 1.1,
            },
            return_timestamps=True,
            batch_size=batch_size,
        )

        text = out.get("text", "").strip()
        results.append({
            "speaker": seg["speaker"],
            "start": seg["start"],
            "end": seg["end"],
            "text": text,
        })

    log.info("Transcription complete – %d segments produced text.", len(results))
    return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 ─ Output Generation  (JSON + SRT)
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
        lines.append("")  # blank line separator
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
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Thai ASR + Speaker Diarization Pipeline "
                    "(RTX 4090 optimised)",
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
        default=DEFAULT_BATCH_SIZE,
        help="ASR batch size (increase if VRAM allows).",
    )
    p.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip preprocessing (useful when audio is already clean).",
    )
    p.add_argument("--prop-decrease", type=float, default=0.6, help="Noise reduction strength")
    p.add_argument("--stationary-noise", action="store_true", help="Stationary noise mode")
    p.add_argument("--min-speakers", type=int, default=None, help="Min speakers for diarization")
    p.add_argument("--max-speakers", type=int, default=None, help="Max speakers for diarization")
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
    t_pipeline = time.time()  # overall pipeline timer

    # ── Resolve paths ───────────────────────────────────────────────
    input_path = Path(args.input_audio).resolve()
    base_output_dir = Path(args.output_dir).resolve()
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    output_dir = base_output_dir / "runs" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_audio = output_dir / "preprocessed.wav"

    if not input_path.is_file():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    # ── Hugging Face token (required for pyannote gated models) ────
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        log.error(
            "Environment variable HF_TOKEN is not set.  "
            "Get a token at https://huggingface.co/settings/tokens and run:\n"
            "  export HF_TOKEN='hf_…'"
        )
        sys.exit(1)

    # ── Phase 1/4: Audio Preprocessing ─────────────────────────────
    print("\n" + "=" * 60)
    print("  [Phase 1/4] Audio Preprocessing")
    print("  Dereverberation (WPE) + Noise Reduction")
    print("=" * 60)
    t_phase = time.time()

    if args.skip_preprocess:
        log.info("Skipping preprocessing (--skip-preprocess).")
        clean_audio = input_path
    else:
        preprocess_audio(input_path, clean_audio)

    phase1_elapsed = time.time() - t_phase
    print(f"  ✓ Phase 1 complete — elapsed {_fmt_elapsed(phase1_elapsed)}")

    # ── Phase 2/4: Speaker Diarization ─────────────────────────────
    #    (VRAM cleanup happens automatically at the end of this phase)
    print("\n" + "=" * 60)
    print("  [Phase 2/4] Speaker Diarization + VRAM Cleanup")
    print(f"  Model: {DIARIZATION_MODEL}")
    print("=" * 60)
    t_phase = time.time()

    segments = run_diarization(clean_audio, hf_token)

    phase2_elapsed = time.time() - t_phase
    print(f"  ✓ Phase 2 complete — {len(segments)} segments found "
          f"— elapsed {_fmt_elapsed(phase2_elapsed)}")

    if not segments:
        log.warning("No speaker segments detected – nothing to transcribe.")
        sys.exit(0)

    # ── Phase 3/4: Thai ASR ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  [Phase 3/4] Thai Speech-to-Text (ASR)")
    print(f"  Model: {ASR_MODEL}")
    print(f"  Segments to transcribe: {len(segments)}")
    print("=" * 60)
    t_phase = time.time()

    asr_pipe = load_asr_pipeline(hf_token)
    results = transcribe_segments(
        asr_pipe, clean_audio, segments, batch_size=args.batch_size,
    )

    # Release ASR model
    del asr_pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    phase3_elapsed = time.time() - t_phase
    print(f"  ✓ Phase 3 complete — {len(results)} segments transcribed "
          f"— elapsed {_fmt_elapsed(phase3_elapsed)}")

    # ── Phase 4/4: Output Generation ───────────────────────────────
    print("\n" + "=" * 60)
    print("  [Phase 4/4] Output Generation (JSON + SRT)")
    print("=" * 60)
    t_phase = time.time()

    json_path = output_dir / "transcript.json"
    srt_path = output_dir / "transcript.srt"
    save_json(results, json_path)
    save_srt(results, srt_path)
    save_vtt(results, output_dir / "transcript.vtt")
    save_txt(results, output_dir / "transcript.txt")

    # Save metadata.json
    try:
        import soundfile as sf
        dur = sf.info(str(input_path)).duration
    except Exception:
        dur = 0.0

    realtime_factor = round(phase3_elapsed / dur, 2) if dur > 0 else 0.0
    from datetime import datetime
    metadata = {
        "job_id": run_id,
        "status": "completed",
        "audio_filename": input_path.name,
        "audio_duration": _fmt_elapsed(dur),
        "audio_duration_seconds": round(dur, 1),
        "model_used": ASR_MODEL,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "owner": "system",
        "settings": {
            "batch_size": args.batch_size,
            "skip_preprocess": args.skip_preprocess,
            "prop_decrease": args.prop_decrease,
            "stationary_noise": args.stationary_noise,
            "min_speakers": args.min_speakers,
            "max_speakers": args.max_speakers,
        },
        "segments_count": len(results),
        "speakers": sorted(set(r["speaker"] for r in results)),
        "transcribe_time": round(phase3_elapsed, 2),
        "realtime_factor": realtime_factor,
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    phase4_elapsed = time.time() - t_phase
    print(f"  ✓ Phase 4 complete — elapsed {_fmt_elapsed(phase4_elapsed)}")

    # ── Final summary ──────────────────────────────────────────────
    total_elapsed = time.time() - t_pipeline
    print("\n" + "═" * 60)
    print("  ✅  PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  Phase 1 – Preprocessing :  {_fmt_elapsed(phase1_elapsed)}")
    print(f"  Phase 2 – Diarization   :  {_fmt_elapsed(phase2_elapsed)}")
    print(f"  Phase 3 – ASR           :  {_fmt_elapsed(phase3_elapsed)}")
    print(f"  Phase 4 – Output        :  {_fmt_elapsed(phase4_elapsed)}")
    print(f"  {'─' * 40}")
    print(f"  Total                   :  {_fmt_elapsed(total_elapsed)}")
    print()
    print(f"  Outputs saved in:\n    {output_dir}")
    print("═" * 60)


if __name__ == "__main__":
    main()
