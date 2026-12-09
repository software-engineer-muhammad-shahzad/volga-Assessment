"""
Simple transcription pipeline.

Audio file (any format) -> ffmpeg normalize (16 kHz mono WAV) -> chunk if long
-> faster-whisper transcription -> JSON with per-segment timestamps.

Run as API:   uvicorn app:app --reload
Run as CLI:   python app.py path/to/audio.mp3
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")          # base / small / medium / large-v3
CHUNK_SECONDS = int(os.getenv("CHUNK_SECONDS", "600"))   # split audio into 10-minute chunks
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))

_model = None
_model_lock = threading.Lock()


class AudioError(Exception):
    """Bad input (unsupported/corrupted file). Not worth retrying."""


# ---------------- Model ----------------
def get_model():
    """Load the model once and reuse it; loading is the slow part."""
    global _model
    with _model_lock:   # two jobs starting together must not load the model twice
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(MODEL_SIZE, device="auto", compute_type="int8",
                                  num_workers=MAX_CONCURRENT_JOBS)
    return _model


# ---------------- Audio handling ----------------
def normalize_audio(src: Path, workdir: Path) -> Path:
    """Convert any audio/video format to 16 kHz mono WAV using ffmpeg."""
    out = workdir / "normalized.wav"
    cmd = ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        raise AudioError("Unsupported or corrupted audio file.")
    return out


def get_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        raise AudioError("Could not read audio duration.")


def split_into_chunks(wav: Path, workdir: Path, duration: float):
    """Split long audio into fixed-size chunks. Returns [(chunk_path, offset_seconds)]."""
    if duration <= CHUNK_SECONDS:
        return [(wav, 0.0)]
    pattern = workdir / "chunk_%04d.wav"
    result = subprocess.run(["ffmpeg", "-y", "-i", str(wav), "-f", "segment",
                             "-segment_time", str(CHUNK_SECONDS), "-c", "copy", str(pattern)],
                            capture_output=True)
    if result.returncode != 0:
        raise AudioError("Could not split audio into chunks.")
    # Use each chunk's real length for the offset: ffmpeg cuts close to, but not
    # exactly at, CHUNK_SECONDS, so i * CHUNK_SECONDS would drift.
    chunks, offset = [], 0.0
    for chunk in sorted(workdir.glob("chunk_*.wav")):
        chunks.append((chunk, offset))
        offset += get_duration(chunk)
    return chunks


def load_wav(path: Path) -> np.ndarray:
    """Read our normalized 16 kHz mono 16-bit WAV into a float32 array.

    We already decode with ffmpeg, so we pass raw samples to Whisper instead of
    a file path. This skips faster-whisper's own decoder (PyAV), which avoids
    version conflicts between faster-whisper and PyAV.
    """
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_chunk(chunk: Path, offset: float):
    """Transcribe one chunk, retrying temporary failures with a growing delay."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            result, info = get_model().transcribe(load_wav(chunk), vad_filter=True)
            segments = [{"start": round(s.start + offset, 2),
                         "end": round(s.end + offset, 2),
                         "text": s.text.strip()}
                        for s in result if s.text.strip()]
            return segments, info.language
        except Exception:
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)


def transcribe_file(path: Path) -> dict:
    """Full pipeline: normalize -> chunk -> transcribe -> merge segments."""
    workdir = Path(tempfile.mkdtemp())
    try:
        wav = normalize_audio(path, workdir)
        duration = get_duration(wav)
        segments, language = [], None
        for chunk, offset in split_into_chunks(wav, workdir, duration):
            chunk_segments, chunk_lang = transcribe_chunk(chunk, offset)
            segments.extend(chunk_segments)
            language = language or chunk_lang
        for s in segments:
            s["end"] = min(s["end"], round(duration, 2))
        return {
            "language": language,
            "duration": round(duration, 2),
            "text": " ".join(s["text"] for s in segments),
            "segments": segments,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------- API ----------------
app = FastAPI(title="Transcription Service", version="1.0")
executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)
jobs: dict = {}   # in-memory for the assignment; Redis or a database in production


async def save_upload(file: UploadFile) -> Path:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")
    suffix = Path(file.filename or "audio").suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return Path(tmp.name)


def run_job(job_id: str, path: Path):
    jobs[job_id]["status"] = "processing"
    try:
        jobs[job_id]["result"] = transcribe_file(path)
        jobs[job_id]["status"] = "done"
    except AudioError as e:
        jobs[job_id].update(status="failed", error=str(e))
    except Exception:
        jobs[job_id].update(status="failed", error="Transcription failed after retries.")
    finally:
        path.unlink(missing_ok=True)


@app.post("/v1/transcriptions", status_code=202)
async def create_transcription(file: UploadFile = File(...)):
    """Async: returns a job ID immediately; poll GET /v1/transcriptions/{id}."""
    path = await save_upload(file)
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"id": job_id, "status": "queued", "filename": file.filename}
    executor.submit(run_job, job_id, path)
    return {"id": job_id, "status": "queued"}


@app.get("/v1/transcriptions/{job_id}")
def get_transcription(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found.")
    return jobs[job_id]


@app.post("/v1/transcriptions/sync")
async def transcribe_sync(file: UploadFile = File(...)):
    """Sync: waits and returns the result directly. Meant for short clips."""
    path = await save_upload(file)
    try:
        return await run_in_threadpool(transcribe_file, path)
    except AudioError as e:
        raise HTTPException(400, str(e))
    finally:
        path.unlink(missing_ok=True)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE}


# ---------------- CLI ----------------
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python app.py <audio_file>")
        sys.exit(1)
    try:
        print(json.dumps(transcribe_file(Path(sys.argv[1])), indent=2, ensure_ascii=False))
    except AudioError as e:
        print(f"Error: {e}")
        sys.exit(1)