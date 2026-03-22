"""
FastAPI backend for YouTube Face Finder.
"""

import os
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app.pipeline import JobProgress, jobs, run_pipeline, cut_clips, create_clips_zip

app = FastAPI(title="YouTube Face Finder")

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = BASE_DIR / "workdir"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

WORK_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Serve static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/scan")
async def start_scan(
    photo: UploadFile = File(...),
    youtube_url: str = Form(...),
):
    """Start a face-finding job."""
    # Validate URL
    if "youtube.com" not in youtube_url and "youtu.be" not in youtube_url:
        return JSONResponse({"error": "Please provide a valid YouTube URL"}, status_code=400)

    # Create job
    job_id = str(uuid.uuid4())[:8]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded photo
    photo_path = job_dir / "reference.jpg"
    with open(photo_path, "wb") as f:
        content = await photo.read()
        f.write(content)

    # Initialize job
    jobs[job_id] = JobProgress(status="pending", message="Job queued...")

    # Run pipeline in background thread
    thread = threading.Thread(
        target=run_pipeline,
        args=(job_id, str(photo_path), youtube_url, str(job_dir)),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Poll job status. Returns blurred data unless unlocked."""
    if job_id not in jobs:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    job = jobs[job_id]
    response = {
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "unlocked": job.unlocked,
    }

    if job.status == "done":
        if job.unlocked:
            # Full access — real timestamps, real thumbnails
            response["segments"] = job.results
        else:
            # Free tier — blurred thumbnails, hidden timestamps, show segment count
            locked_segments = []
            for seg in job.results:
                locked_segments.append({
                    "start": None,
                    "end": None,
                    "duration": round(seg["end"] - seg["start"]),
                    "confidence": seg["confidence"],
                    "thumbnail": seg.get("blurred_thumbnail", seg["thumbnail"]),
                })
            response["segments"] = locked_segments
            response["total_segments"] = len(job.results)
            response["total_screen_time"] = round(sum(s["end"] - s["start"] for s in job.results))
    elif job.status == "error":
        response["error"] = job.error

    return response


@app.get("/api/thumbnail/{job_id}/{path:path}")
async def get_thumbnail(job_id: str, path: str):
    """Serve frame thumbnails."""
    from fastapi.responses import FileResponse

    file_path = WORK_DIR / job_id / path
    if not file_path.exists():
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(str(file_path))


@app.post("/api/unlock/{job_id}")
async def unlock_job(job_id: str):
    """Unlock a job — reveals timestamps and generates downloadable clips.
    In production, this would verify payment first.
    """
    if job_id not in jobs:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    job = jobs[job_id]
    if job.status != "done":
        return JSONResponse({"error": "Job not complete yet"}, status_code=400)

    if job.unlocked:
        return {"status": "already_unlocked"}

    # TODO: In production, verify payment (Stripe, etc.) here before unlocking

    # Cut clips from the video
    if job.video_path and os.path.exists(job.video_path):
        clip_paths = cut_clips(job.video_path, job.results, job.work_dir)
        if clip_paths:
            zip_path = os.path.join(job.work_dir, "clips.zip")
            create_clips_zip(clip_paths, zip_path)

    job.unlocked = True
    return {"status": "unlocked"}


@app.get("/api/download/{job_id}")
async def download_clips(job_id: str):
    """Download the clips ZIP for an unlocked job."""
    from fastapi.responses import FileResponse

    if job_id not in jobs:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    job = jobs[job_id]
    if not job.unlocked:
        return JSONResponse({"error": "Job not unlocked. Please unlock first."}, status_code=403)

    zip_path = os.path.join(job.work_dir, "clips.zip")
    if not os.path.exists(zip_path):
        return JSONResponse({"error": "Clips not available"}, status_code=404)

    return FileResponse(zip_path, media_type="application/zip", filename="face_finder_clips.zip")


@app.delete("/api/cleanup/{job_id}")
async def cleanup(job_id: str):
    """Clean up job files."""
    job_dir = WORK_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir)
    jobs.pop(job_id, None)
    return {"status": "cleaned"}
