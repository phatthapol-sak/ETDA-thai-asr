#!/usr/bin/env python3
"""
Model API — Cloud-Native API Gateway & DGX Proxy (OpenAI Compatible)
=====================================================================

Microservice บนเครื่อง Gateway VM (CPU-Only) ทำหน้าที่เป็น:
1. Audio Preprocessing Gateway (Dereverberation + Noise Reduction)
2. Diarization Proxy -> Forward ไปที่พอร์ต 7899 ของ DGX
3. ASR Proxy -> ตัดแบ่งเสียงและ Forward ไปที่พอร์ต 7898 (OpenAI Whisper Format) ของ DGX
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
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

load_dotenv()

# ── Logging Setup ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("model-api-gateway")

# ── DGX Remote Configuration (จากไฟล์ test_remote_pipeline.py) ───────────
DIARIZATION_BASE_URL = os.environ.get("DIARIZATION_BASE_URL", "http://10.8.0.6:7899").rstrip("/")
WHISPER_BASE_URL = os.environ.get("WHISPER_BASE_URL", "http://10.8.0.6:7898/v1").rstrip("/")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "whisper-pathumma")
TARGET_SR = 16_000
MIN_SEGMENT_DURATION = 0.3
MAX_SEGMENT_DURATION = 25.0


# ═══════════════════════════════════════════════════════════════════════════
# FastAPI App Lifecycle
# ═══════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    log.info("═" * 60)
    log.info("  🌐 Starting Thai ASR API Gateway (Dual-Port Proxy Mode)")
    log.info("  🎙️ Diarization Backend : %s", DIARIZATION_BASE_URL)
    log.info("  🗣️ Whisper ASR Backend : %s (Model: %s)", WHISPER_BASE_URL, WHISPER_MODEL)
    log.info("  💡 Mode                : CPU-Only Gateway (Zero-VRAM footprint)")
    log.info("═" * 60)
    yield
    log.info("🛑 API Gateway Shutting down...")

app = FastAPI(
    title="Thai ASR API Gateway & DGX Proxy",
    description="Lightweight CPU Gateway forwarding inference to NVIDIA DGX Supercomputer",
    version="2.1.0-openai-compatible",
    lifespan=lifespan,
)


# ═══════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════

def _save_upload_to_temp(upload: UploadFile) -> Path:
    import shutil as _shutil
    suffix = Path(upload.filename or "audio.wav").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    with tmp as buffer:
        _shutil.copyfileobj(upload.file, buffer)
    return Path(tmp.name)


def _split_long_segments(segments: list[dict], max_duration: float = MAX_SEGMENT_DURATION) -> list[dict]:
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


# ── Audio Processing Utilities (CPU Lightweight) ──
def load_audio(file_path: str):
    import subprocess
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
            raise RuntimeError(f"FFmpeg extract failed. Error: {e.stderr}")
            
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
    Y = stft(audio_data[None, :], size=512, shift=128).transpose(0, 2, 1)
    Z = wpe(Y, taps=10, delay=3, iterations=3, statistics_mode='full').transpose(0, 2, 1)
    return istft(Z, size=512, shift=128)[0]

def reduce_noise(audio_data: np.ndarray, sr: int, prop_decrease: float = 0.6, stationary: bool = True) -> np.ndarray:
    import noisereduce as nr
    return nr.reduce_noise(y=audio_data, sr=sr, prop_decrease=prop_decrease, stationary=stationary)

def process_audio_chunked(audio_data: np.ndarray, sr: int, prop_decrease: float = 0.6, stationary: bool = True, run_dir: str | None = None) -> np.ndarray:
    from job_state import is_canceled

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
        if is_canceled():
            log.info("🚫 Preprocessing aborted by user cancelation.")
            raise RuntimeError("PipelineCancelled")

        if run_dir:
            pct = 10 + int(20 * (start / total_samples))
            log.info("CPU Preprocessing chunk %ds... (%d%%)", start // sr, pct)
            
        end = min(start + chunk_len, total_samples)
        chunk = audio_data[start:end].copy()
        
        try:
            chunk = reduce_noise(chunk, sr, prop_decrease=prop_decrease, stationary=stationary)
        except Exception as e:
            log.warning("Chunk processing skipped due to error: %s", e)
            
        target_len = end - start
        actual_len = len(chunk)
        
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


# ═══════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    """Health check — ตรวจสอบการเชื่อมต่อไปยังทั้ง 2 พอร์ตของเครื่อง DGX"""
    dia_status, asr_status = "unknown", "unknown"
    try:
        r_dia = requests.get(f"{DIARIZATION_BASE_URL}/health", timeout=2)
        dia_status = "connected" if r_dia.status_code == 200 else f"error ({r_dia.status_code})"
    except Exception:
        dia_status = "unreachable"

    try:
        r_asr = requests.get(f"{WHISPER_BASE_URL}/models", timeout=2)
        asr_status = "connected" if r_asr.status_code == 200 else f"error ({r_asr.status_code})"
    except Exception:
        asr_status = "unreachable"

    return {
        "status": "healthy",
        "role": "API Gateway & Dual-Port Proxy",
        "diarization_backend": {"url": DIARIZATION_BASE_URL, "status": dia_status},
        "whisper_backend": {"url": WHISPER_BASE_URL, "status": asr_status, "model": WHISPER_MODEL},
        "zero_vram_mode": True
    }


@app.post("/preprocess")
def preprocess(
    audio: UploadFile = File(...),
    prop_decrease: float = Form(0.6),
    stationary_noise: bool = Form(True),
    skip_preprocess: bool = Form(True),
    run_dir: str = Form(None),
):
    tmp_path = _save_upload_to_temp(audio)
    try:
        audio_data, sr = load_audio(str(tmp_path))
        if sr != TARGET_SR:
            audio_data = resample(audio_data, sr, TARGET_SR)
            sr = TARGET_SR

        if not skip_preprocess:
            log.info("🧹 Running CPU Denoise & Dereverberation...")
            audio_data = process_audio_chunked(
                audio_data, sr, 
                prop_decrease=prop_decrease, 
                stationary=stationary_noise,
                run_dir=run_dir
            )
        else:
            log.info("⏩ Skip Preprocessing requested — Passing raw audio through.")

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
def diarize(
    audio: UploadFile = File(...),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
    run_dir: str = Form(None),
):
    """Speaker Diarization — ส่งไปที่พอร์ต 7899 ของ DGX"""
    tmp_path = _save_upload_to_temp(audio)
    target_url = f"{DIARIZATION_BASE_URL}/diarize"
    log.info("➡️ Forwarding to DGX Diarization: %s", target_url)
    try:
        with open(tmp_path, "rb") as f:
            files = {"audio": (audio.filename or "audio.wav", f, "audio/wav")}
            data = {}
            if min_speakers > 0:
                data["min_speakers"] = str(min_speakers)
            if max_speakers > 0:
                data["max_speakers"] = str(max_speakers)

            resp = requests.post(target_url, files=files, data=data, timeout=600)
            resp.raise_for_status()
            
            result = resp.json()
            # รองรับผลลัพธ์จาก DGX และจัดฟอร์แมตให้เว็บ UI ใช้ต่อได้ทันที
            segments = result.get("segments", [])
            num_speakers = result.get("num_speakers", len({s.get("speaker") for s in segments}))
            
            return {
                "segments": segments,
                "num_speakers": num_speakers,
                "num_segments": len(segments),
                "elapsed_seconds": result.get("elapsed_seconds", 0.0),
            }
    except requests.exceptions.RequestException as e:
        log.error("❌ Diarization API Error: %s", e)
        raise HTTPException(status_code=502, detail=f"Diarization Backend Error: {str(e)}")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/transcribe")
def transcribe(
    audio: UploadFile = File(...),
    segments: str = Form(...),
    batch_size: int = Form(1),
    run_dir: str = Form(None),
):
    """Thai ASR — ตัดแบ่งเสียงและส่งไปที่พอร์ต 7898 (OpenAI Whisper Format) ของ DGX"""
    try:
        seg_list = json.loads(segments)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid segments JSON format.")

    tmp_path = _save_upload_to_temp(audio)
    try:
        t0 = time.time()
        audio_data, sr = sf.read(str(tmp_path), dtype="float32")
        if sr != TARGET_SR:
            audio_data = resample(audio_data, sr, TARGET_SR)
            sr = TARGET_SR

        total_samples = len(audio_data)
        seg_list = _split_long_segments(seg_list)
        total_segs = len(seg_list)

        log.info("🗣️ Transcribing %d segments via DGX OpenAI Endpoint (%s)...", total_segs, WHISPER_BASE_URL)
        results: list[dict] = []
        target_url = f"{WHISPER_BASE_URL}/audio/transcriptions"

        for idx, seg in enumerate(seg_list):
            start_sample = int(seg["start"] * sr)
            end_sample = min(int(seg["end"] * sr), total_samples)
            chunk = audio_data[start_sample:end_sample]

            if len(chunk) < int(MIN_SEGMENT_DURATION * sr):
                continue

            # แปลงชิ้นเสียงย่อยเป็น WAV ใน Ram เพื่อส่งให้ OpenAI endpoint
            buf = io.BytesIO()
            sf.write(buf, chunk, sr, format="WAV", subtype="PCM_16")
            buf.seek(0)

            try:
                files = {"file": (f"chunk_{idx}.wav", buf, "audio/wav")}
                data = {
                    "model": WHISPER_MODEL,
                    "language": "th",
                    "response_format": "json"
                }
                resp = requests.post(target_url, files=files, data=data, timeout=60)
                resp.raise_for_status()
                text = resp.json().get("text", "").strip()
            except Exception as e:
                log.warning("Segment %d/%d transcription failed: %s", idx + 1, total_segs, e)
                text = ""

            results.append({
                "speaker": seg["speaker"],
                "start": seg["start"],
                "end": seg["end"],
                "text": text,
            })

            if (idx + 1) % 5 == 0 or (idx + 1) == total_segs:
                log.info("  Progress: %d/%d segments transcribed", idx + 1, total_segs)

        elapsed = round(time.time() - t0, 2)
        log.info("✅ Transcription complete: %d segments in %.1fs", len(results), elapsed)

        return {
            "results": results,
            "total_segments": len(results),
            "elapsed_seconds": elapsed,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/pipeline")
def full_pipeline(
    audio: UploadFile = File(...),
    batch_size: int = Form(1),
    skip_preprocess: bool = Form(False),
    prop_decrease: float = Form(0.6),
    stationary_noise: bool = Form(True),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
    run_dir: str = Form(None),
):
    """Full Pipeline Gateway — รัน Preprocess -> Diarize -> Transcribe ตามลำดับ"""
    tmp_path = _save_upload_to_temp(audio)
    try:
        t_total = time.time()
        
        # 1. Preprocess
        audio_data, sr = load_audio(str(tmp_path))
        if sr != TARGET_SR:
            audio_data = resample(audio_data, sr, TARGET_SR)
            sr = TARGET_SR
        if not skip_preprocess:
            audio_data = process_audio_chunked(audio_data, sr, prop_decrease=prop_decrease, stationary=stationary_noise, run_dir=run_dir)
            
        _tmp_pre = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        _tmp_pre.close()
        pre_path = Path(_tmp_pre.name)
        sf.write(str(pre_path), audio_data, sr, subtype="PCM_16")
        
        try:
            # 2. Diarize
            with open(pre_path, "rb") as f:
                r_dia = requests.post(f"{DIARIZATION_BASE_URL}/diarize", files={"audio": f}, timeout=600)
                r_dia.raise_for_status()
            segments = r_dia.json().get("segments", [])
            
            # 3. Transcribe
            with open(pre_path, "rb") as f:
                r_asr = transcribe(
                    audio=UploadFile(filename="audio.wav", file=f),
                    segments=json.dumps(segments),
                    batch_size=batch_size,
                    run_dir=run_dir
                )
            results = r_asr.get("results", [])
            
            return {
                "results": results,
                "num_speakers": len({r["speaker"] for r in results}),
                "total_segments": len(results),
                "total_seconds": round(time.time() - t_total, 2)
            }
        finally:
            pre_path.unlink(missing_ok=True)
    finally:
        tmp_path.unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)