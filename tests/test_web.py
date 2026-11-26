"""End-to-end test of the web API on a small synthetic recording (skipped without the web extra)."""

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from chalkboard_capture import io  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    import importlib

    import web.app

    importlib.reload(web.app)
    from fastapi.testclient import TestClient

    return TestClient(web.app.app)


def make_video(path):
    frames = []
    for k in range(3):  # 3 slides of 3 s at 10 fps
        img = np.ones((72, 128, 3), np.float32)
        img[10 + 15 * k : 20 + 15 * k, 10:110] = 0.1
        frames += [img] * 30
    io.write_video(path, frames, fps=10)


def test_upload_and_results(client, tmp_path):
    video = tmp_path / "lecture.mp4"
    make_video(video)
    with video.open("rb") as f:
        r = client.post("/api/jobs", files={"file": ("lecture.mp4", f, "video/mp4")})
    assert r.status_code == 200
    job_id = r.json()["id"]

    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert len(job["slides"]) == 3
    assert client.get("/" + job["pdf_url"]).content.startswith(b"%PDF")
    assert client.get("/" + job["slides"][0]["url"]).headers["content-type"] == "image/png"


def test_password(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("APP_PASSWORD", "secret")
    import importlib

    import web.app

    importlib.reload(web.app)
    from fastapi.testclient import TestClient

    c = TestClient(web.app.app)
    assert c.get("/health").status_code == 200
    assert c.get("/").status_code == 401
    assert c.get("/", auth=("anyone", "wrong")).status_code == 401
    assert c.get("/", auth=("anyone", "secret")).status_code == 200
