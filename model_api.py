#!/usr/bin/env python3
"""
Model API — FastAPI GPU Inference Server
=========================================

Microservice ที่โหลด ML Models (Diarization + ASR) ไว้บน GPU ตลอดเวลา
แล้วเปิด HTTP endpoints ให้ web-ui / mcp-server เรียกใช้ผ่าน Docker network.

Endpoints:
  POST /preprocess   — Dereverberation + Noise Reduction (CPU)
  POST /diarize      — Speaker Diarization (GPU — pyannote 3.1)
  POST /transcribe   — Thai ASR (GPU — Pathumma Whisper)
  POST /pipeline     — รัน Pipeline ทั้งหมด (Preprocess → Diarize → ASR)
  GET  /health       — Health check + GPU status + model info
"""

from __future__ import annotations

import gc
import io
import json
import logging
import os
import time
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("model-api")

# ── PyTorch 2.6+ Compatibility Patch (same as main.py) ───────────────────
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ── Torchaudio 2.11+ Compatibility Patch ─────────────────────────────────
import torchaudio
if not hasattr(torchaudio, 'AudioMetaData'):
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
            encoding=info.subtype,
        )
    torchaudio.info = _patched_info
if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: ["soundfile"]


# ── Constants ─────────────────────────────────────────────────────────────
TARGET_SR = 16_000
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
ASR_MODEL = "nectec/Pathumma-whisper-th-large-v3"
MIN_SEGMENT_DURATION = 0.3
MAX_SEGMENT_DURATION = 25.0

# ── Global model holders ─────────────────────────────────────────────────
asr_pipe = None
models_loaded = False


# ═══════════════════════════════════════════════════════════════════════════
# FastAPI App
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Thai ASR Model API",
    description="GPU Inference Server for Thai ASR & Speaker Diarization",
    version="1.0.0",
)


# ── Startup: Pre-load ASR model ──────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    """โหลดโมเดล ASR ไว้บน GPU ตั้งแต่เริ่มต้น เพื่อลดเวลารอของ request แรก"""
    global asr_pipe, models_loaded

    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        log.warning("⚠️ HF_TOKEN not set — models will fail to load!")
        return

    try:
        from transformers import pipeline as hf_pipeline

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            dtype_name = "bfloat16"
        else:
            dtype = torch.float16
            dtype_name = "float16"

        log.info("🚀 Loading ASR model: %s (dtype=%s, device=%s)", ASR_MODEL, dtype_name, device)
        asr_pipe = hf_pipeline(
            task="automatic-speech-recognition",
            model=ASR_MODEL,
            torch_dtype=dtype,
            device=device,
            token=hf_token,
            model_kwargs={"attn_implementation": "sdpa"},
        )
        models_loaded = True
        log.info("✅ ASR model loaded and ready!")

    except Exception as e:
        log.error("❌ Failed to load ASR model: %s", e)


# ═══════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

def _save_upload_to_temp(upload: UploadFile) -> Path:
    """บันทึก UploadFile ลง temp file แล้วคืน Path"""
    suffix = Path(upload.filename or "audio.wav").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    content = upload.file.read()
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


def _split_long_segments(
    segments: list[dict],
    max_duration: float = MAX_SEGMENT_DURATION,
) -> list[dict]:
    """แบ่ง segment ยาวเกิน max_duration ออกเป็นชิ้นย่อย"""
    out: list[dict] = []
    for seg in segments:
        duration = seg["end"] - seg["start"]
        if duration <= max_duration:
            out.append(seg)
        else:
            n_sub = int(np.ceil(duration / max_duration))
            sub_dur = duration / n_sub
            for j in range(n_sub):
                out.append({
                    "speaker": seg["speaker"],
                    "start": round(seg["start"] + j * sub_dur, 3),
                    "end": round(seg["start"] + (j + 1) * sub_dur, 3),
                })
    return out


def _gpu_cleanup():
    """ล้าง VRAM ที่ค้างอยู่"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ── Audio Processing Utilities ──
def load_audio(file_path: str):
    import subprocess
    import tempfile
    p = Path(file_path)
    if p.suffix.lower() not in [".wav", ".flac"]:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", str(p),
                "-ac", "1", "-ar", "16000", "-vn", tmp.name
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as e:
            Path(tmp.name).unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg failed to extract audio. Maybe the video has no audio track? Error: {e.stderr}")
            
        audio, sr = sf.read(tmp.name, dtype="float32")
        Path(tmp.name).unlink(missing_ok=True)
        return audio, sr
    else:
        return sf.read(file_path, dtype="float32")

def resample(audio_data, orig_sr, target_sr):
    import librosa
    return librosa.resample(y=audio_data, orig_sr=orig_sr, target_sr=target_sr)

def dereverberate(audio_data, sr):
    from nara_wpe.wpe import wpe
    from nara_wpe.utils import stft, istft
    # Transpose to (channels, frequencies, time) before WPE
    Y = stft(audio_data[None, :], size=512, shift=128).transpose(0, 2, 1)
    # Transpose back to (channels, time, frequencies) after WPE
    Z = wpe(Y, taps=10, delay=3, iterations=3, statistics_mode='full').transpose(0, 2, 1)
    return istft(Z, size=512, shift=128)[0]

def reduce_noise(audio_data, sr, prop_decrease=0.6, stationary=True):
    import noisereduce as nr
    return nr.reduce_noise(y=audio_data, sr=sr, prop_decrease=prop_decrease, stationary=stationary)

def process_audio_chunked(audio_data, sr, prop_decrease=0.6, stationary=True, run_dir=None):
    import gc
    chunk_len = 30 * sr
    overlap_len = 2 * sr
    step = chunk_len - overlap_len
    
    out = np.zeros_like(audio_data)
    window = np.ones(chunk_len, dtype=np.float32)
    if overlap_len > 0:
        window[:overlap_len] = np.linspace(0, 1, overlap_len, dtype=np.float32)
        window[-overlap_len:] = np.linspace(1, 0, overlap_len, dtype=np.float32)
        
    start = 0
    total_samples = len(audio_data)
    
    while start < total_samples:
        if run_dir:
            pct = 10 + int(20 * (start / total_samples)) # 10 to 30
            update_job_state(run_dir, progress_message=f"Preprocessing chunk {start//sr}s...", progress_pct=pct)
            
        end = min(start + chunk_len, total_samples)
        chunk = audio_data[start:end].copy()
        
        try:
            chunk = dereverberate(chunk, sr)
            chunk = reduce_noise(chunk, sr, prop_decrease=prop_decrease, stationary=stationary)
        except Exception as e:
            log.warning("Chunk processing skipped due to error: %s", e)
            
        target_len = end - start
        actual_len = len(chunk)
        
        # Match lengths perfectly to avoid broadcast errors from istft padding
        if actual_len > target_len:
            chunk = chunk[:target_len]
        elif actual_len < target_len:
            chunk = np.pad(chunk, (0, target_len - actual_len))
            
        actual_len = target_len
            
        if actual_len == chunk_len:
            chunk = chunk * window
        else:
            w = np.ones(actual_len, dtype=np.float32)
            if actual_len > overlap_len and start > 0:
                w[:overlap_len] = np.linspace(0, 1, overlap_len, dtype=np.float32)
            chunk = chunk * w
            
        out[start:end] += chunk
        start += step
        
        del chunk
        gc.collect()
        
    return out


def update_job_state(run_dir: str, phase: str = None, progress_message: str = None, progress_pct: int = None):
    if not run_dir: return
    try:
        state_file = Path(run_dir) / "job_state.json"
        if state_file.exists():
            import json
            with open(state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            if phase is not None:
                state["phase"] = phase
            if progress_message is not None:
                state["progress_message"] = progress_message
            if progress_pct is not None:
                state["progress_pct"] = progress_pct
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log.warning("Failed to update job state: %s", e)

# ═══════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    """Health check — ดูสถานะ GPU และโมเดล"""
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2, 1),
            "gpu_memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024**2, 1),
            "gpu_memory_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 1),
        }

    return {
        "status": "healthy",
        "cuda_available": torch.cuda.is_available(),
        "models_loaded": models_loaded,
        "asr_model": ASR_MODEL,
        "diarization_model": DIARIZATION_MODEL,
        **gpu_info,
    }


@app.post("/preprocess")
async def preprocess(
    audio: UploadFile = File(...),
    prop_decrease: float = Form(0.6),
    stationary_noise: bool = Form(True),
    skip_preprocess: bool = Form(False),
    run_dir: str = Form(None),
):
    """Preprocessing: Load → Resample 16kHz → Dereverberation → Noise Reduction

    รับไฟล์เสียง แล้วคืน WAV 16kHz mono ที่ผ่านการปรับปรุงคุณภาพแล้ว
    """
    tmp_path = _save_upload_to_temp(audio)
    try:
        # Load & resample
        audio_data, sr = load_audio(str(tmp_path))
        if sr != TARGET_SR:
            audio_data = resample(audio_data, sr, TARGET_SR)
            sr = TARGET_SR

        if not skip_preprocess:
            audio_data = process_audio_chunked(
                audio_data, sr, 
                prop_decrease=prop_decrease, 
                stationary=stationary_noise,
                run_dir=run_dir
            )

        # Return as WAV bytes
        buf = io.BytesIO()
        sf.write(buf, audio_data, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=preprocessed.wav"},
        )
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/diarize")
async def diarize(
    audio: UploadFile = File(...),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
    run_dir: str = Form(None),
):
    """Speaker Diarization: รับไฟล์ WAV 16kHz แล้วคืน JSON segments แบ่งผู้พูด

    Response:
        {
            "segments": [{"speaker": "SPEAKER_00", "start": 0.5, "end": 3.2}, ...],
            "num_speakers": 2,
            "num_segments": 42,
            "elapsed_seconds": 12.5
        }
    """
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        raise HTTPException(status_code=500, detail="HF_TOKEN is not configured.")

    tmp_path = _save_upload_to_temp(audio)
    try:
        from pyannote.audio import Pipeline as PyannotePipeline
        from pyannote.audio.pipelines.utils.hook import ProgressHook

        t0 = time.time()

        log.info("Loading diarization model: %s", DIARIZATION_MODEL)
        pipeline = PyannotePipeline.from_pretrained(
            DIARIZATION_MODEL,
            use_auth_token=hf_token,
        )
        if pipeline is None:
            raise HTTPException(status_code=500, detail="Failed to load pyannote pipeline.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipeline.to(device)

        pipe_kwargs: dict = {}
        if min_speakers > 0:
            pipe_kwargs["min_speakers"] = min_speakers
        if max_speakers > 0:
            pipe_kwargs["max_speakers"] = max_speakers

        log.info("Running diarization…")
        with ProgressHook() as hook:
            diarization = pipeline(str(tmp_path), hook=hook, **pipe_kwargs)

        # Extract segments
        segments: list[dict] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration < MIN_SEGMENT_DURATION:
                continue
            segments.append({
                "speaker": speaker,
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
            })

        num_speakers = len({s["speaker"] for s in segments})
        elapsed = round(time.time() - t0, 2)
        log.info("Diarization complete: %d segments, %d speakers (%.1fs)", len(segments), num_speakers, elapsed)

        # Cleanup diarization model from GPU
        del pipeline, diarization
        _gpu_cleanup()

        return {
            "segments": segments,
            "num_speakers": num_speakers,
            "num_segments": len(segments),
            "elapsed_seconds": elapsed,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    segments: str = Form(...),
    batch_size: int = Form(1),
    run_dir: str = Form(None),
):
    """Thai ASR: รับไฟล์ WAV 16kHz + segments JSON แล้วคืนข้อความถอดเสียง

    Args:
        audio     : ไฟล์ WAV 16kHz mono (preprocessed)
        segments  : JSON string of diarization segments
        batch_size: ASR batch size (default: 1)

    Response:
        {
            "results": [{"speaker": "SPEAKER_00", "start": 0.5, "end": 3.2, "text": "..."}, ...],
            "total_segments": 42,
            "elapsed_seconds": 85.3
        }
    """
    if asr_pipe is None:
        raise HTTPException(status_code=503, detail="ASR model is not loaded yet. Please wait for startup to complete.")

    try:
        seg_list = json.loads(segments)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid segments JSON format.")

    tmp_path = _save_upload_to_temp(audio)
    try:
        t0 = time.time()

        audio_data, sr = sf.read(str(tmp_path), dtype="float32")
        if sr != TARGET_SR:
            raise HTTPException(status_code=400, detail=f"Audio must be {TARGET_SR} Hz, got {sr} Hz")

        total_samples = len(audio_data)

        # Split long segments
        seg_list = _split_long_segments(seg_list)
        total_segs = len(seg_list)

        log.info("Transcribing %d segments…", total_segs)
        results: list[dict] = []

        for idx, seg in enumerate(seg_list):
            start_sample = int(seg["start"] * sr)
            end_sample = min(int(seg["end"] * sr), total_samples)
            chunk = audio_data[start_sample:end_sample]

            if len(chunk) < int(MIN_SEGMENT_DURATION * sr):
                continue

            out = asr_pipe(
                chunk,
                generate_kwargs={
                    "language": "th",
                    "task": "transcribe",
                    "no_repeat_ngram_size": 3,
                    "repetition_penalty": 1.2,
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

            if (idx + 1) % 5 == 0:
                log.info("  Progress: %d/%d segments", idx + 1, total_segs)
                if run_dir:
                    pct = 60 + int(40 * ((idx+1) / total_segs))
                    update_job_state(run_dir, progress_message=f"Transcribing {idx+1}/{total_segs} segments...", progress_pct=pct)

        elapsed = round(time.time() - t0, 2)
        log.info("Transcription complete: %d segments in %.1fs", len(results), elapsed)

        return {
            "results": results,
            "total_segments": len(results),
            "elapsed_seconds": elapsed,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/pipeline")
async def full_pipeline(
    audio: UploadFile = File(...),
    batch_size: int = Form(1),
    skip_preprocess: bool = Form(False),
    prop_decrease: float = Form(0.6),
    stationary_noise: bool = Form(True),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
    run_dir: str = Form(None),
):
    """Full Pipeline: Preprocess → Diarize → ASR ในครั้งเดียว

    รับไฟล์เสียง (WAV/MP3/MP4) แล้วคืนผลลัพธ์ทั้งหมดเป็น JSON

    Response:
        {
            "results": [...],
            "num_speakers": 2,
            "total_segments": 42,
            "preprocessing_seconds": 5.2,
            "diarization_seconds": 12.5,
            "transcription_seconds": 85.3,
            "total_seconds": 103.0
        }
    """
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        raise HTTPException(status_code=500, detail="HF_TOKEN is not configured.")
    if asr_pipe is None:
        raise HTTPException(status_code=503, detail="ASR model is not loaded yet.")

    tmp_path = _save_upload_to_temp(audio)
    preprocessed_path = None

    try:
        t_total = time.time()

        # ── Phase 1: Preprocess ───────────────────────────────────────
        t0 = time.time()
        log.info("📦 Phase 1: Preprocessing…")

        audio_data, sr = load_audio(str(tmp_path))
        if sr != TARGET_SR:
            audio_data = resample(audio_data, sr, TARGET_SR)
            sr = TARGET_SR

        if not skip_preprocess:
            audio_data = process_audio_chunked(
                audio_data, sr, 
                prop_decrease=prop_decrease, 
                stationary=stationary_noise,
                run_dir=run_dir
            )

        # Save preprocessed to temp
        preprocessed_path = Path(tempfile.mktemp(suffix=".wav"))
        sf.write(str(preprocessed_path), audio_data, sr, subtype="PCM_16")
        t_preprocess = round(time.time() - t0, 2)
        log.info("✅ Preprocessing done (%.1fs)", t_preprocess)

        # ── Phase 2: Diarization ──────────────────────────────────────
        t0 = time.time()
        log.info("🎙️ Phase 2: Speaker Diarization…")

        from pyannote.audio import Pipeline as PyannotePipeline
        from pyannote.audio.pipelines.utils.hook import ProgressHook
        import huggingface_hub
        huggingface_hub.login(hf_token)

        dia_pipeline = PyannotePipeline.from_pretrained(
            DIARIZATION_MODEL,
            use_auth_token=hf_token,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dia_pipeline.to(device)

        pipe_kwargs: dict = {}
        if min_speakers > 0:
            pipe_kwargs["min_speakers"] = min_speakers
        if max_speakers > 0:
            pipe_kwargs["max_speakers"] = max_speakers

        with ProgressHook() as hook:
            diarization = dia_pipeline(str(preprocessed_path), hook=hook, **pipe_kwargs)

        segments: list[dict] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            if turn.end - turn.start < MIN_SEGMENT_DURATION:
                continue
            segments.append({
                "speaker": speaker,
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
            })

        num_speakers = len({s["speaker"] for s in segments})

        # Cleanup diarization from GPU
        del dia_pipeline, diarization
        _gpu_cleanup()

        t_diarize = round(time.time() - t0, 2)
        log.info("✅ Diarization done: %d segments, %d speakers (%.1fs)", len(segments), num_speakers, t_diarize)

        # ── Phase 3: ASR ──────────────────────────────────────────────
        t0 = time.time()
        log.info("🗣️ Phase 3: Thai ASR…")

        audio_data, sr = sf.read(str(preprocessed_path), dtype="float32")
        total_samples = len(audio_data)
        segments = _split_long_segments(segments)

        results: list[dict] = []
        for idx, seg in enumerate(segments):
            start_sample = int(seg["start"] * sr)
            end_sample = min(int(seg["end"] * sr), total_samples)
            chunk = audio_data[start_sample:end_sample]

            if len(chunk) < int(MIN_SEGMENT_DURATION * sr):
                continue

            out = asr_pipe(
                chunk,
                generate_kwargs={
                    "language": "th",
                    "task": "transcribe",
                    "no_repeat_ngram_size": 3,
                    "repetition_penalty": 1.2,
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

        t_transcribe = round(time.time() - t0, 2)
        t_total_elapsed = round(time.time() - t_total, 2)
        log.info("✅ ASR done: %d segments (%.1fs) — Total: %.1fs", len(results), t_transcribe, t_total_elapsed)

        return {
            "results": results,
            "num_speakers": num_speakers,
            "total_segments": len(results),
            "preprocessing_seconds": t_preprocess,
            "diarization_seconds": t_diarize,
            "transcription_seconds": t_transcribe,
            "total_seconds": t_total_elapsed,
        }

    finally:
        tmp_path.unlink(missing_ok=True)
        if preprocessed_path:
            preprocessed_path.unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 60)
    print("  🚀 Thai ASR Model API — GPU Inference Server")
    print(f"  CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM           : {total_mem:.1f} GB")
    print("═" * 60)
    print()
    print("  Endpoints:")
    print("    POST /preprocess  — Audio preprocessing (CPU)")
    print("    POST /diarize     — Speaker diarization (GPU)")
    print("    POST /transcribe  — Thai ASR (GPU)")
    print("    POST /pipeline    — Full pipeline (all-in-one)")
    print("    GET  /health      — Health check + GPU status")
    print()

    uvicorn.run(app, host="0.0.0.0", port=8002)
