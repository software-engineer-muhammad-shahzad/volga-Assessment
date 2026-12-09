# Transcription Pipeline

A simple service that takes an audio file (WAV, MP3 or other formats), transcribes it with an open-source speech-to-text model, and returns the text with timestamps for each segment.

**Stack:** Python, FastAPI, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (open-source Whisper), ffmpeg.

## How it works

```
Upload ──► ffmpeg (convert to 16 kHz mono WAV) ──► split into chunks if long
       ──► Whisper transcribes each chunk ──► timestamps offset and merged ──► JSON
```

## Setup

You need Python 3.9+ and ffmpeg (`sudo apt install ffmpeg` or `brew install ffmpeg`).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

**As an API**

```bash
uvicorn app:app --reload
```

Interactive docs are at http://localhost:8000/docs.

```bash
# Async (recommended): returns a job ID straight away
curl -F "file=@sample.mp3" http://localhost:8000/v1/transcriptions
curl http://localhost:8000/v1/transcriptions/<job_id>

# Sync (short clips): returns the result directly
curl -F "file=@sample.mp3" http://localhost:8000/v1/transcriptions/sync
```

**As a script**

```bash
python app.py sample.mp3
```

**Example output**

```json
{
  "language": "en",
  "duration": 42.7,
  "text": "Hello everyone, welcome to the meeting...",
  "segments": [
    { "start": 0.0, "end": 3.4, "text": "Hello everyone, welcome to the meeting." },
    { "start": 3.4, "end": 7.9, "text": "Today we'll go over the project timeline." }
  ]
}
```

**Settings (environment variables)**

| Variable | Default | What it does |
|---|---|---|
| `WHISPER_MODEL` | `base` | Model size: base, small, medium, large-v3 |
| `CHUNK_SECONDS` | `600` | Chunk length for long audio |
| `MAX_CONCURRENT_JOBS` | `2` | How many transcriptions run at once |
| `MAX_RETRIES` | `2` | Retries per chunk for temporary errors |
| `MAX_UPLOAD_MB` | `500` | Upload size limit |

## Design decisions

**Different audio formats.** I don't handle each format separately. Every file goes through ffmpeg first and is converted to 16 kHz mono WAV, which is what Whisper expects. So MP3, WAV, M4A, OGG, FLAC and even video files all follow the same path. If ffmpeg can't read a file, the API returns a clear 400 error.

**Long audio files.** Long audio is split into chunks of about 10 minutes, and each chunk is transcribed separately. The chunk's start time is added to its timestamps, so they stay correct for the whole file. This keeps memory steady. If a chunk fails with a temporary error, only that chunk is retried. VAD skips silence to save time. Long files should go through the async endpoint, so the request doesn't stay open. One trade-off is that a fixed-time split can cut a word at the boundary; an improvement would be to split at a moment of silence or overlap the chunks slightly.

**Concurrent uploads.** Transcription is heavy, so it doesn't run inside the upload request. The upload saves the file and returns a job ID straight away, and a small pool of workers processes jobs in the background. That limits how many run at once, so the server doesn't get overloaded. The model is loaded once and shared. If traffic grew, I'd move the queue to Redis with separate workers, so it scales by adding more workers.

**Storage.** Audio and transcripts are stored separately. Audio files are large, so in production they'd go to object storage like S3, and the database keeps only the path. Transcripts and job details (status, language, duration, segments) would go in a database like PostgreSQL. Old audio can be deleted after a retention period, for storage and privacy, while the transcripts stay. For this assignment, jobs are kept in memory.

**Retries and recovery.** Temporary errors (timeouts, out-of-memory errors, crashes) are retried a few times with a growing delay. Bad input, like a corrupted file, fails straight away, since retrying won't help. Retries happen per chunk, so a failure in a long file doesn't restart the whole file. With persistent storage, a failed job can be re-run from the original audio.

**API design.** The API is asynchronous and versioned (`/v1`). POST uploads and returns a job ID, and GET returns the status and result. A sync endpoint is there for short clips. Errors use clear status codes (400 for bad audio, 413 for files that are too large, 404 for an unknown job). FastAPI generates the Swagger docs automatically.

## What I'd add for production
- Redis or a database for the job store, plus a proper queue with separate worker machines
- S3 for audio storage, and PostgreSQL for transcripts
- Authentication and rate limiting
- Webhooks, so clients don't have to poll
- Speaker diarization and word-level timestamps, if needed downstream
- Tests with sample audio files, and a Dockerfile
