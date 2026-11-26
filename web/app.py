"""Web front-end: upload a slide recording, get the slides back as images and one PDF.

    uvicorn web.app:app --reload            # local development (no password)

Environment variables:
    DATA_DIR         where jobs are stored (default: ./outputs/web, /data in Docker)
    APP_PASSWORD     if set, every page and API call requires HTTP Basic auth (any user name)
    RETENTION_HOURS  jobs older than this are deleted (default: 6)
    MAX_UPLOAD_MB    maximum upload size (default: 2000)

Jobs run one at a time in a background thread, so a long video never blocks the server
and the VPS is never processing two videos at once.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from chalkboard_capture import io
from chalkboard_capture.slides.detect import extract_slides

DATA_DIR = Path(os.environ.get("DATA_DIR", "outputs/web"))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
RETENTION_HOURS = float(os.environ.get("RETENTION_HOURS", "6"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "2000"))
STATIC_DIR = Path(__file__).parent / "static"
JOBS_DIR = DATA_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- auth

_basic = HTTPBasic(auto_error=False)


def require_password(credentials: HTTPBasicCredentials | None = Depends(_basic)) -> None:
    if not APP_PASSWORD:
        return
    ok = credentials is not None and secrets.compare_digest(
        credentials.password.encode(), APP_PASSWORD.encode()
    )
    if not ok:
        raise HTTPException(401, "Password required", headers={"WWW-Authenticate": "Basic"})


# --------------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    filename: str
    created: float
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0  # 0..1, fraction of the video processed
    message: str = ""
    fps: float = 0.0
    slides: list[dict] = field(default_factory=list)

    @property
    def dir(self) -> Path:
        return JOBS_DIR / self.id

    def save(self) -> None:
        (self.dir / "job.json").write_text(json.dumps(asdict(self)))

    def public(self) -> dict:
        d = asdict(self)
        if self.status == "done":
            d["pdf_url"] = f"api/jobs/{self.id}/slides.pdf"
            for s in d["slides"]:
                s["url"] = f"api/jobs/{self.id}/slides/{s['index']}.png"
        return d


_jobs: dict[str, Job] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)


def _get_job(job_id: str) -> Job:
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        path = JOBS_DIR / job_id / "job.json"
        if not job_id.isalnum() or not path.is_file():
            raise HTTPException(404, "Unknown job (it may have expired)")
        job = Job(**json.loads(path.read_text()))  # finished before a restart
    return job


def _track(frames: Iterable[tuple[int, np.ndarray]], job: Job, total: int) -> Iterator[tuple[int, np.ndarray]]:
    for idx, frame in frames:
        job.progress = min(idx / max(total, 1), 1.0)
        yield idx, frame


def _run(job: Job, video: Path) -> None:
    job.status = "running"
    try:
        info = io.video_info(video)
        if info.frame_count <= 0 or info.fps <= 0:
            raise ValueError("This file is not a readable video.")
        job.fps = info.fps
        step = max(1, round(info.fps / 2))
        frames = _track(io.iter_frames(video, step=step), job, info.frame_count)
        slides = extract_slides(frames, min_frames=round(2 * info.fps))
        if not slides:
            raise ValueError("No slide found in this video.")
        out = job.dir / "slides"
        for k, s in enumerate(slides):
            io.write_image(out / f"{k}.png", s.image)
            job.slides.append(
                {"index": k, "start": s.start, "end": s.end,
                 "start_s": round(s.start / info.fps, 1), "end_s": round(s.end / info.fps, 1)}
            )
        io.write_pdf(job.dir / "slides.pdf", (s.image for s in slides))
        job.progress, job.status = 1.0, "done"
    except Exception as exc:  # reported to the user, the server keeps running
        job.status, job.message = "error", str(exc) or exc.__class__.__name__
    finally:
        video.unlink(missing_ok=True)  # the video is never kept once processed
        job.save()


def _cleanup_loop() -> None:
    while True:
        limit = time.time() - RETENTION_HOURS * 3600
        for d in JOBS_DIR.iterdir():
            if d.is_dir() and d.stat().st_mtime < limit:
                with _lock:
                    job = _jobs.get(d.name)
                    if job is not None and job.status in ("queued", "running"):
                        continue
                    _jobs.pop(d.name, None)
                shutil.rmtree(d, ignore_errors=True)
        time.sleep(600)


threading.Thread(target=_cleanup_loop, daemon=True).start()


# --------------------------------------------------------------------------- routes

app = FastAPI(title="Chalkboard Note Capture", docs_url=None, redoc_url=None)
api = APIRouter(dependencies=[Depends(require_password)])


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@api.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@api.get("/api/config")
def config() -> dict:
    return {"max_upload_mb": MAX_UPLOAD_MB, "retention_hours": RETENTION_HOURS}


@api.post("/api/jobs")
def create_job(file: UploadFile) -> dict:
    job = Job(id=uuid.uuid4().hex, filename=Path(file.filename or "video").name, created=time.time())
    job.dir.mkdir(parents=True)
    video = job.dir / ("input" + (Path(job.filename).suffix.lower() or ".mp4"))
    limit, size = MAX_UPLOAD_MB * 1024 * 1024, 0
    with video.open("wb") as f:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close()
                shutil.rmtree(job.dir, ignore_errors=True)
                raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    with _lock:
        _jobs[job.id] = job
    _executor.submit(_run, job, video)
    return job.public()


@api.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _get_job(job_id)
    d = job.public()
    if job.status == "queued":
        with _lock:
            d["queue_position"] = sum(
                1 for j in _jobs.values() if j.status == "queued" and j.created < job.created
            )
    return d


@api.get("/api/jobs/{job_id}/slides.pdf")
def get_pdf(job_id: str) -> FileResponse:
    job = _get_job(job_id)
    path = job.dir / "slides.pdf"
    if job.status != "done" or not path.is_file():
        raise HTTPException(404, "PDF not ready")
    name = Path(job.filename).stem + "_slides.pdf"
    return FileResponse(path, media_type="application/pdf", filename=name)


@api.get("/api/jobs/{job_id}/slides/{index}.png")
def get_slide(job_id: str, index: int) -> FileResponse:
    path = _get_job(job_id).dir / "slides" / f"{index}.png"
    if not path.is_file():
        raise HTTPException(404, "Unknown slide")
    return FileResponse(path, media_type="image/png")


app.include_router(api)
