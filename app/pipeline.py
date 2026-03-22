"""
Core pipeline: Download YouTube video, extract frames, find face matches.
"""

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class MatchResult:
    timestamp_sec: float
    confidence: float
    frame_path: str  # path to saved thumbnail


@dataclass
class JobProgress:
    status: str = "pending"  # pending, downloading, extracting, analyzing, refining, done, error
    progress: float = 0.0  # 0-100
    message: str = ""
    results: list[dict] = field(default_factory=list)
    error: str = ""
    unlocked: bool = False
    video_path: str = ""
    work_dir: str = ""


# Global job store (in-memory, fine for single-server MVP)
jobs: dict[str, JobProgress] = {}


def download_video(url: str, output_dir: str, job_id: str) -> str:
    """Download YouTube video using yt-dlp Python API with progress. Returns path to downloaded file."""
    import yt_dlp

    jobs[job_id].status = "downloading"
    jobs[job_id].message = "Downloading video from YouTube..."
    jobs[job_id].progress = 0

    def progress_hook(d):
        if d['status'] == 'downloading':
            total = d.get('total_bytes') or d.get('total_bytes_estimate') or 0
            downloaded = d.get('downloaded_bytes', 0)
            if total > 0:
                pct = round((downloaded / total) * 100, 1)
                jobs[job_id].progress = pct
                speed = d.get('_speed_str', '?')
                eta = d.get('_eta_str', '?')
                jobs[job_id].message = f"Downloading... {pct}% (speed: {speed}, ETA: {eta})"
        elif d['status'] == 'finished':
            jobs[job_id].progress = 100
            jobs[job_id].message = "Download complete, processing..."

    output_template = os.path.join(output_dir, "video.%(ext)s")
    ydl_opts = {
        # Prefer a single pre-muxed mp4 stream <=480p to avoid huge downloads
        'format': 'best[height<=480][ext=mp4]/best[height<=480]/best[ext=mp4]/best',
        'outtmpl': output_template,
        'noplaylist': True,
        'progress_hooks': [progress_hook],
        'socket_timeout': 30,
        'retries': 3,
        'quiet': True,
        'no_warnings': True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # Find the downloaded file
    for f in os.listdir(output_dir):
        if f.startswith("video") and f.endswith((".mp4", ".webm", ".mkv")):
            return os.path.join(output_dir, f)

    raise RuntimeError("Downloaded video file not found")


def extract_frames(video_path: str, output_dir: str, fps: float = 0.5) -> list[tuple[float, str]]:
    """Extract frames at given FPS using ffmpeg. Returns list of (timestamp_sec, frame_path)."""
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", "2",
        os.path.join(frames_dir, "frame_%05d.jpg"),
        "-y", "-loglevel", "error",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[:500]}")

    # Collect frames with timestamps
    frames = []
    frame_files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    for i, fname in enumerate(frame_files):
        timestamp = i / fps  # each frame is 1/fps seconds apart
        frames.append((timestamp, os.path.join(frames_dir, fname)))

    return frames


def load_face_analyzer():
    """Load InsightFace model (cached after first call)."""
    import insightface
    app = insightface.app.FaceAnalysis(
        name="buffalo_sc",  # smallest model — fast on CPU, good enough
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


# Cache the model globally
_face_app = None


def get_face_app():
    global _face_app
    if _face_app is None:
        _face_app = load_face_analyzer()
    return _face_app


def get_face_embedding(image_path: str) -> np.ndarray:
    """Extract face embedding from an image. Raises if no face found."""
    app = get_face_app()
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    faces = app.get(img)
    if not faces:
        raise ValueError("No face detected in the uploaded photo. Please upload a clear photo with a visible face.")

    # Use the largest face (most prominent)
    largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return largest.normed_embedding


def find_face_in_frames(
    reference_embedding: np.ndarray,
    frames: list[tuple[float, str]],
    job_id: str,
    threshold: float = 0.35,
) -> list[MatchResult]:
    """Compare reference face against all frames. Returns matches."""
    app = get_face_app()
    matches = []
    total = len(frames)

    for i, (timestamp, frame_path) in enumerate(frames):
        # Update progress
        jobs[job_id].progress = round((i / total) * 100, 1)
        jobs[job_id].message = f"Analyzing frame {i + 1}/{total} ({jobs[job_id].progress}%)"

        img = cv2.imread(frame_path)
        if img is None:
            continue

        faces = app.get(img)
        for face in faces:
            similarity = np.dot(reference_embedding, face.normed_embedding)
            if similarity > threshold:
                matches.append(MatchResult(
                    timestamp_sec=round(timestamp, 2),
                    confidence=round(float(similarity), 3),
                    frame_path=frame_path,
                ))
                break  # one match per frame is enough

    return matches


def merge_nearby_matches(matches: list[MatchResult], gap_sec: float = 4.0) -> list[dict]:
    """Merge matches that are close together into segments."""
    if not matches:
        return []

    matches.sort(key=lambda m: m.timestamp_sec)
    segments = []
    current_start = matches[0].timestamp_sec
    current_end = matches[0].timestamp_sec
    best_confidence = matches[0].confidence
    best_thumbnail = matches[0].frame_path

    for m in matches[1:]:
        if m.timestamp_sec - current_end <= gap_sec:
            # Extend current segment
            current_end = m.timestamp_sec
            if m.confidence > best_confidence:
                best_confidence = m.confidence
                best_thumbnail = m.frame_path
        else:
            # Save current segment, start new one
            segments.append({
                "start": current_start,
                "end": current_end + 2.0,  # add buffer for the sampling interval
                "confidence": best_confidence,
                "thumbnail": best_thumbnail,
            })
            current_start = m.timestamp_sec
            current_end = m.timestamp_sec
            best_confidence = m.confidence
            best_thumbnail = m.frame_path

    # Don't forget the last segment
    segments.append({
        "start": current_start,
        "end": current_end + 2.0,
        "confidence": best_confidence,
        "thumbnail": best_thumbnail,
    })

    return segments


def generate_blurred_thumbnail(src_path: str, dst_path: str):
    """Create a heavily blurred version of a thumbnail for the free tier."""
    img = cv2.imread(src_path)
    if img is None:
        return
    # Heavy gaussian blur — enough to obscure details but show shape/color
    blurred = cv2.GaussianBlur(img, (71, 71), 30)
    cv2.imwrite(dst_path, blurred)


def cut_clips(video_path: str, segments: list[dict], output_dir: str) -> list[str]:
    """Cut video clips for each segment using ffmpeg. Returns list of clip paths."""
    clips_dir = os.path.join(output_dir, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    clip_paths = []
    for i, seg in enumerate(segments):
        clip_path = os.path.join(clips_dir, f"clip_{i + 1:02d}.mp4")
        cmd = [
            "ffmpeg", "-i", video_path,
            "-ss", str(seg["start"]),
            "-to", str(seg["end"]),
            "-c", "copy",
            "-y", "-loglevel", "error",
            clip_path,
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if os.path.exists(clip_path):
            clip_paths.append(clip_path)

    return clip_paths


def create_clips_zip(clip_paths: list[str], output_path: str) -> str:
    """Bundle clips into a ZIP file."""
    import zipfile
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in clip_paths:
            zf.write(path, os.path.basename(path))
    return output_path


def run_pipeline(job_id: str, photo_path: str, youtube_url: str, work_dir: str):
    """Full pipeline: download → extract → detect → match → merge."""
    try:
        # Step 1: Download video
        jobs[job_id].status = "downloading"
        jobs[job_id].progress = 0
        video_path = download_video(youtube_url, work_dir, job_id)

        # Store video path and work dir for later clip cutting
        jobs[job_id].video_path = video_path
        jobs[job_id].work_dir = work_dir

        # Step 2: Extract frames (coarse: 1 frame every 2 sec)
        jobs[job_id].status = "extracting"
        jobs[job_id].progress = 0
        jobs[job_id].message = "Extracting frames from video..."
        frames = extract_frames(video_path, work_dir, fps=0.5)

        # Step 3: Get reference face embedding
        jobs[job_id].status = "analyzing"
        jobs[job_id].message = "Encoding reference face..."
        ref_embedding = get_face_embedding(photo_path)

        # Step 4: Find matches
        matches = find_face_in_frames(ref_embedding, frames, job_id)

        # Step 5: Merge nearby matches into segments
        segments = merge_nearby_matches(matches)

        # Step 6: Generate blurred thumbnails for free tier
        blurred_dir = os.path.join(work_dir, "blurred")
        os.makedirs(blurred_dir, exist_ok=True)

        for i, seg in enumerate(segments):
            original_thumb = seg["thumbnail"]
            blurred_path = os.path.join(blurred_dir, f"blurred_{i:03d}.jpg")
            generate_blurred_thumbnail(original_thumb, blurred_path)

            # Store both paths as relative URLs
            seg["thumbnail"] = "/" + os.path.relpath(original_thumb, work_dir)
            seg["blurred_thumbnail"] = "/" + os.path.relpath(blurred_path, work_dir)

        jobs[job_id].status = "done"
        jobs[job_id].progress = 100
        jobs[job_id].message = f"Found {len(segments)} segment(s) where the person appears"
        jobs[job_id].results = segments

    except Exception as e:
        jobs[job_id].status = "error"
        jobs[job_id].error = str(e)
        jobs[job_id].message = f"Error: {e}"
