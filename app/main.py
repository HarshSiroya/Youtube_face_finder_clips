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

from app.pipeline import JobProgress, jobs, run_pipeline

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
    """Poll job status."""
    if job_id not in jobs:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    job = jobs[job_id]
    response = {
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
    }

    if job.status == "done":
        response["segments"] = job.results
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


@app.delete("/api/cleanup/{job_id}")
async def cleanup(job_id: str):
    """Clean up job files."""
    job_dir = WORK_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir)
    jobs.pop(job_id, None)
    return {"status": "cleaned"}
