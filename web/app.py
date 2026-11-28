"""Website: accounts, the three stages (slides, board photo, lecture video), dev statistics.

    uvicorn web.app:app --reload            # local development

Environment variables:
    DATA_DIR          database and jobs (default: ./outputs/web, /data in Docker)
    INVITE_CODE       code asked when creating an account (no code: sign-up is closed)
    DEV_ACCOUNTS      "livo:password,jiwon:password,..." passwords of the dev accounts;
                      a dev account without one gets a random password, written once to
                      DATA_DIR/dev_accounts.txt
    RETENTION_HOURS   output files older than this are deleted (default: 48); the job
                      history and its statistics are kept
    MAX_UPLOAD_MB     maximum video size (default: 2000)
    MAX_PHOTO_MB      maximum photo size (default: 30)
    STAGE3_MAX_FRAMES frames processed at most per lecture video (default: 1200)
    REPORTS_DIR       extra HTML reports shown to devs (default: web/reports)
    OCR_URL, OCR_MODEL, OCR_API_KEY   optional OCR (see chalkboard_capture/ocr.py)

Jobs run one at a time in a background thread: a long video never blocks the server
and the VPS never processes two videos at once. Uploaded videos and photos are
deleted as soon as they are processed.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from web import jobs as runners
from web.db import Database, UserError

DATA_DIR = Path(os.environ.get("DATA_DIR", "outputs/web"))
INVITE_CODE = os.environ.get("INVITE_CODE", "")
RETENTION_HOURS = float(os.environ.get("RETENTION_HOURS", "48"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "2000"))
MAX_PHOTO_MB = int(os.environ.get("MAX_PHOTO_MB", "30"))
STAGE3_MAX_FRAMES = int(os.environ.get("STAGE3_MAX_FRAMES", "1200"))
WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", WEB_DIR / "reports"))
JOBS_DIR = DATA_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

DEV_USERS = ("livo", "jinyoung", "jiwon", "jeongwon")
COOKIE = "session"
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

db = Database(DATA_DIR / "app.db")
db.interrupt_unfinished()


def _seed_dev_accounts() -> None:
    """Create the dev accounts. A bad DEV_ACCOUNTS entry is reported, never fatal."""
    from web.db import MIN_PASSWORD

    given = {}
    for pair in os.environ.get("DEV_ACCOUNTS", "").split(","):
        if ":" not in pair:
            continue
        name, password = (part.strip() for part in pair.split(":", 1))
        name = name.lower()
        if name not in DEV_USERS:
            print(f"DEV_ACCOUNTS: '{name}' is not a dev account ({', '.join(DEV_USERS)}), ignored")
        elif len(password) < MIN_PASSWORD:
            print(f"DEV_ACCOUNTS: the password of '{name}' is shorter than {MIN_PASSWORD} characters, ignored")
        else:
            given[name] = password
    generated = []
    for name in DEV_USERS:
        exists = db.one("SELECT 1 FROM users WHERE username = ?", (name,))
        if name in given:
            if exists:
                db.set_password(name, given[name])  # the environment is the source of truth
            else:
                db.create_user(name, given[name], role="dev")
        elif not exists:
            password = secrets.token_urlsafe(12)
            db.create_user(name, password, role="dev")
            generated.append(f"{name}: {password}")
        db.execute("UPDATE users SET role = 'dev' WHERE username = ?", (name,))
    if generated:
        path = DATA_DIR / "dev_accounts.txt"
        with path.open("a") as f:
            f.write("\n".join(generated) + "\n")
        path.chmod(0o600)
        print(f"dev accounts without a valid DEV_ACCOUNTS password: generated, written to {path}")


_seed_dev_accounts()

# --------------------------------------------------------------------------- queue

_progress: dict[str, float] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)


def _job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _run(job_id: str, kind: str, source: Path, params: dict) -> None:
    folder = _job_dir(job_id)
    db.update_job(job_id, status="running", started=time.time())

    def progress(x: float) -> None:
        _progress[job_id] = x

    try:
        if kind == "slides":
            result = runners.run_slides(folder, source, params, progress)
        elif kind == "board":
            result = runners.run_board(folder, source, params, progress)
        else:
            result = runners.run_video(folder, source, params, progress, STAGE3_MAX_FRAMES)
        db.update_job(job_id, status="done", result=result, finished=time.time())
    except Exception as exc:  # reported to the user, the server keeps running
        db.update_job(job_id, status="error", message=str(exc) or exc.__class__.__name__,
                      finished=time.time())
    finally:
        source.unlink(missing_ok=True)  # inputs are never kept once processed
        _progress.pop(job_id, None)


def _submit(job_id: str, kind: str, source: Path, params: dict) -> None:
    db.update_job(job_id, status="queued", params=params)
    _executor.submit(_run, job_id, kind, source, params)


def _cleanup_loop() -> None:
    while True:
        limit = time.time() - RETENTION_HOURS * 3600
        for row in db.query(
            "SELECT id FROM jobs WHERE created < ? AND status IN ('done', 'error', 'needs_corners')", (limit,)
        ):
            shutil.rmtree(_job_dir(row["id"]), ignore_errors=True)
            db.update_job(row["id"], status="expired")
        time.sleep(600)


threading.Thread(target=_cleanup_loop, daemon=True).start()

# --------------------------------------------------------------------------- auth

_failures: dict[str, list[float]] = {}


def _too_many_failures(key: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(key, []) if now - t < 600]
    _failures[key] = recent
    return len(recent) >= 10


def current_user(request: Request) -> dict:
    user = db.session_user(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(401, "Please sign in")
    return dict(user)


def dev_user(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "dev":
        raise HTTPException(403, "Developers only")
    return user


def _start_session(request: Request, response: Response, user_id: int) -> None:
    secure = request.url.scheme == "https"
    response.set_cookie(COOKIE, db.new_session(user_id), max_age=30 * 86400, httponly=True,
                        samesite="lax", secure=secure)


class Credentials(BaseModel):
    username: str
    password: str
    invite_code: str = ""


app = FastAPI(title="Chalkboard Capture", docs_url=None, redoc_url=None)
api = APIRouter(prefix="/api")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@api.post("/auth/signup")
def signup(body: Credentials, request: Request, response: Response) -> dict:
    if not INVITE_CODE:
        raise HTTPException(403, "Sign-up is closed")
    key = "signup:" + (request.client.host if request.client else "?")
    if _too_many_failures(key):
        raise HTTPException(429, "Too many attempts, try again in a few minutes")
    if not secrets.compare_digest(body.invite_code.strip().encode(), INVITE_CODE.encode()):
        _failures.setdefault(key, []).append(time.time())
        raise HTTPException(400, "Wrong invitation code")
    try:
        user_id = db.create_user(body.username, body.password)
    except UserError as error:
        raise HTTPException(400, str(error)) from None
    _start_session(request, response, user_id)
    return {"ok": True}


@api.post("/auth/login")
def login(body: Credentials, request: Request, response: Response) -> dict:
    key = "login:" + (request.client.host if request.client else "?")
    if _too_many_failures(key):
        raise HTTPException(429, "Too many attempts, try again in a few minutes")
    user = db.authenticate(body.username, body.password)
    if user is None:
        _failures.setdefault(key, []).append(time.time())
        raise HTTPException(400, "Wrong user name or password")
    _start_session(request, response, user["id"])
    return {"ok": True}


@api.post("/auth/logout")
def logout(request: Request, response: Response) -> dict:
    db.end_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE)
    return {"ok": True}


@api.get("/me")
def me(user: dict = Depends(current_user)) -> dict:
    from chalkboard_capture import ocr

    return {
        "username": user["username"], "role": user["role"],
        "ocr_configured": ocr.available(),
        "ocr_available": ocr.reachable(),
        "limits": {"max_upload_mb": MAX_UPLOAD_MB, "max_photo_mb": MAX_PHOTO_MB,
                   "retention_hours": RETENTION_HOURS, "stage3_max_frames": STAGE3_MAX_FRAMES},
    }


@api.get("/signup-open")
def signup_open() -> dict:
    return {"open": bool(INVITE_CODE)}


# --------------------------------------------------------------------------- jobs


def _public(job: dict) -> dict:
    d = {k: job[k] for k in ("id", "kind", "filename", "status", "message", "created", "started",
                             "finished", "username", "params")}
    d["progress"] = _progress.get(job["id"], 1.0 if job["status"] == "done" else 0.0)
    result = job["result"]
    if job["status"] == "done":
        base = f"/api/jobs/{job['id']}/files"
        d["items"] = [{**item, "url": f"{base}/{item['index']}.png"} for item in result.get("items", [])]
        d["pdf_url"] = f"{base}/slides.pdf" if result.get("pdf") else None
        d["stats"] = result.get("stats", {})
    if job["status"] == "queued":
        d["queue_position"] = db.one(
            "SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued' AND created < ?", (job["created"],)
        )["n"]
    if job["status"] == "needs_corners":
        d["detection"] = result.get("detection")
        d["photo_url"] = f"/api/jobs/{job['id']}/files/photo"
    return d


def _get_job(job_id: str, user: dict) -> dict:
    job = db.job(job_id) if job_id.isalnum() else None
    if job is None or (job["user_id"] != user["id"] and user["role"] != "dev"):
        raise HTTPException(404, "Unknown job")
    return job


def _save_upload(file: UploadFile, folder: Path, name: str, limit_mb: int) -> int:
    limit, size = limit_mb * 1024 * 1024, 0
    with (folder / name).open("wb") as f:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close()
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(413, f"File larger than {limit_mb} MB")
            f.write(chunk)
    return size


def _new_job(user: dict, kind: str, file: UploadFile, types: set[str], limit_mb: int) -> tuple[str, Path, int]:
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in types:
        raise HTTPException(400, f"Unsupported file type {suffix or '(none)'}: use {', '.join(sorted(types))}")
    busy = db.one("SELECT COUNT(*) AS n FROM jobs WHERE user_id = ? AND status IN ('queued', 'running')",
                  (user["id"],))["n"]
    if busy >= 2 and user["role"] != "dev":
        raise HTTPException(429, "You already have jobs waiting: wait for them to finish")
    job_id = uuid.uuid4().hex
    folder = _job_dir(job_id)
    folder.mkdir(parents=True)
    size = _save_upload(file, folder, "input" + suffix, limit_mb)
    db.add_job(job_id, user["id"], kind, filename, size, "uploading", {})
    return job_id, folder / ("input" + suffix), size


@api.post("/jobs/slides")
def create_slides(file: UploadFile, ocr: bool = Form(False), user: dict = Depends(current_user)) -> dict:
    job_id, source, _ = _new_job(user, "slides", file, VIDEO_TYPES, MAX_UPLOAD_MB)
    _submit(job_id, "slides", source, {"ocr": ocr})
    return _public(db.job(job_id))


@api.post("/jobs/video")
def create_video(file: UploadFile, ocr: bool = Form(False), mask: str = Form("offline"),
                 preset: str = Form("P1"), user: dict = Depends(current_user)) -> dict:
    if mask not in ("offline", "rolling"):
        raise HTTPException(400, "mask must be offline or rolling")
    if preset not in ("P1", "P3"):
        raise HTTPException(400, "preset must be P1 or P3")
    job_id, source, _ = _new_job(user, "video", file, VIDEO_TYPES, MAX_UPLOAD_MB)
    _submit(job_id, "video", source, {"ocr": ocr, "mask": mask, "preset": preset})
    return _public(db.job(job_id))


@api.post("/jobs/board")
def create_board(file: UploadFile, ocr: bool = Form(False), user: dict = Depends(current_user)) -> dict:
    """Upload a photo: the board corners are detected now, the user checks them next."""
    job_id, source, _ = _new_job(user, "board", file, PHOTO_TYPES, MAX_PHOTO_MB)
    try:
        detection = runners.detect_corners(source)
    except Exception as exc:  # noqa: BLE001 - an unreadable photo is the user's problem
        shutil.rmtree(_job_dir(job_id), ignore_errors=True)
        db.update_job(job_id, status="error", message=f"Cannot read this photo ({exc})", finished=time.time())
        raise HTTPException(400, "Cannot read this photo") from None
    db.update_job(job_id, status="needs_corners", params={"ocr": ocr, "source": source.name},
                  result={"detection": detection})
    return _public(db.job(job_id))


class Corners(BaseModel):
    corners: list[list[float]] | None = None   # 4 x (x, y) in photo pixels, or None: keep the photo
    source: str = "manual"                     # 'detected' | 'manual' | 'none'


@api.post("/jobs/{job_id}/corners")
def set_corners(job_id: str, body: Corners, user: dict = Depends(current_user)) -> dict:
    job = _get_job(job_id, user)
    if job["status"] != "needs_corners":
        raise HTTPException(409, "This job is not waiting for corners")
    if body.corners is not None and (len(body.corners) != 4 or any(len(p) != 2 for p in body.corners)):
        raise HTTPException(400, "Give exactly 4 corners (x, y)")
    params = {**job["params"], "corners": body.corners,
              "corners_source": "none" if body.corners is None else body.source}
    source = _job_dir(job_id) / job["params"]["source"]
    _submit(job_id, "board", source, params)
    return _public(db.job(job_id))


@api.get("/jobs")
def list_jobs(every: bool = Query(False, alias="all"), user: dict = Depends(current_user)) -> list[dict]:
    if every and user["role"] != "dev":
        raise HTTPException(403, "Developers only")
    return [_public(j) for j in db.jobs(None if every else user["id"])]


@api.get("/jobs/{job_id}")
def get_job(job_id: str, user: dict = Depends(current_user)) -> dict:
    return _public(_get_job(job_id, user))


@api.delete("/jobs/{job_id}")
def delete_job(job_id: str, user: dict = Depends(current_user)) -> dict:
    job = _get_job(job_id, user)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "This job is still running")
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    db.update_job(job_id, status="expired")
    return {"ok": True}


@api.get("/jobs/{job_id}/files/{name}")
def get_file(job_id: str, name: str, user: dict = Depends(current_user)) -> FileResponse:
    job = _get_job(job_id, user)
    folder = _job_dir(job_id)
    if name == "photo" and job["status"] == "needs_corners":
        return FileResponse(folder / job["params"]["source"])
    if name == "slides.pdf":
        download = Path(job["filename"]).stem + "_capture.pdf"
        path = folder / "out" / "slides.pdf"
        if path.is_file():
            return FileResponse(path, media_type="application/pdf", filename=download)
    elif name.endswith(".png") and name[:-4].isdigit():
        path = folder / "out" / name
        if path.is_file():
            return FileResponse(path, media_type="image/png")
    raise HTTPException(404, "File not found (it may have expired)")


# --------------------------------------------------------------------------- dev


def _disk_usage() -> int:
    return sum(p.stat().st_size for p in JOBS_DIR.rglob("*") if p.is_file())


@api.get("/dev/stats")
def dev_stats(user: dict = Depends(dev_user)) -> dict:
    users = db.query("SELECT role, COUNT(*) AS n FROM users GROUP BY role")
    by_kind = db.query(
        "SELECT kind, COUNT(*) AS jobs, SUM(status = 'done' OR status = 'expired') AS done, "
        "SUM(status = 'error') AS errors, AVG(CASE WHEN status IN ('done', 'expired') AND finished "
        "THEN finished - started END) AS avg_seconds, SUM(size) AS bytes FROM jobs GROUP BY kind"
    )
    per_user = db.query(
        "SELECT users.username, users.role, users.created, users.last_login, COUNT(jobs.id) AS jobs, "
        "MAX(jobs.created) AS last_job FROM users LEFT JOIN jobs ON jobs.user_id = users.id "
        "GROUP BY users.id ORDER BY jobs DESC, users.username"
    )
    week = time.time() - 7 * 86400
    per_day = db.query(
        "SELECT date(created, 'unixepoch') AS day, COUNT(*) AS n FROM jobs WHERE created > ? "
        "GROUP BY day ORDER BY day", (week,)
    )
    errors = db.query(
        "SELECT jobs.id, jobs.kind, jobs.filename, jobs.message, jobs.created, users.username FROM jobs "
        "JOIN users ON users.id = jobs.user_id WHERE status = 'error' ORDER BY jobs.created DESC LIMIT 10"
    )
    queue = db.query("SELECT status, COUNT(*) AS n FROM jobs WHERE status IN ('queued', 'running') GROUP BY status")
    free = shutil.disk_usage(DATA_DIR)
    return {
        "users": {r["role"]: r["n"] for r in users},
        "by_kind": [dict(r) for r in by_kind],
        "per_user": [dict(r) for r in per_user],
        "per_day": [dict(r) for r in per_day],
        "errors": [dict(r) for r in errors],
        "queue": {r["status"]: r["n"] for r in queue},
        "disk": {"jobs_bytes": _disk_usage(), "free_bytes": free.free, "total_bytes": free.total},
        "settings": {"retention_hours": RETENTION_HOURS, "stage3_max_frames": STAGE3_MAX_FRAMES,
                     "signup_open": bool(INVITE_CODE)},
    }


@api.get("/dev/results")
def dev_results(user: dict = Depends(dev_user)) -> dict:
    path = REPORTS_DIR / "results.json"
    results = json.loads(path.read_text()) if path.is_file() else {}
    # Every HTML page in the folder (subfolders too, so a report can keep its images next to it).
    pages = sorted(p.relative_to(REPORTS_DIR).as_posix() for p in REPORTS_DIR.rglob("*.html")) \
        if REPORTS_DIR.is_dir() else []
    return {"results": results, "reports": [{"name": n, "url": f"/api/dev/reports/{n}"} for n in pages]}


@api.get("/dev/reports/{name:path}")
def dev_report(name: str, user: dict = Depends(dev_user)) -> FileResponse:
    """A report page or one of its files (images...), only inside REPORTS_DIR."""
    root = REPORTS_DIR.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "Unknown report")
    return FileResponse(path)


app.include_router(api)


@app.exception_handler(HTTPException)
def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)


# --------------------------------------------------------------------------- pages

@app.get("/static/{name}", include_in_schema=False)
def static(name: str) -> FileResponse:
    path = STATIC_DIR / Path(name).name
    if not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path)


@app.get("/{path:path}", include_in_schema=False)
def page(path: str) -> FileResponse:
    """Single-page app: every other path serves index.html (the router is in app.js)."""
    if path.startswith("api/"):
        raise HTTPException(404, "Not found")
    return FileResponse(STATIC_DIR / "index.html")
