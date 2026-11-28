"""End-to-end tests of the website (skipped without the web extra)."""

import importlib
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from chalkboard_capture import io  # noqa: E402

DEV = "livo:dev-password-1,jiwon:dev-password-2"


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("INVITE_CODE", "cau-2026")
    monkeypatch.setenv("DEV_ACCOUNTS", DEV)
    monkeypatch.delenv("OCR_URL", raising=False)
    import web.app

    return importlib.reload(web.app)


def client(module):
    from fastapi.testclient import TestClient

    return TestClient(module.app)


def signed_in(module, username="alice", password="password-a", dev=False):
    c = client(module)
    if dev:
        r = c.post("/api/auth/login", json={"username": username, "password": password})
    else:
        r = c.post("/api/auth/signup", json={"username": username, "password": password, "invite_code": "cau-2026"})
    assert r.status_code == 200, r.text
    return c


def wait(c, job_id, statuses=("done", "error")):
    for _ in range(300):
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.1)
    raise AssertionError(job)


def slide_video(path):
    frames = []
    for k in range(3):  # 3 slides of 3 s at 10 fps
        img = np.ones((72, 128, 3), np.float32)
        img[10 + 15 * k: 20 + 15 * k, 10:110] = 0.1
        frames += [img] * 30
    io.write_video(path, frames, fps=10)


def test_pages_and_health(web):
    c = client(web)
    assert c.get("/health").json() == {"ok": True}
    for path in ("/", "/login", "/dev/usage", "/job/abc"):
        assert "<div id=\"app\">" in c.get(path).text
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/api/nothing").status_code == 404
    assert c.get("/api/me").status_code == 401
    assert c.get("/api/jobs").status_code == 401


def test_signup_needs_the_invitation_code(web):
    c = client(web)
    assert c.get("/api/signup-open").json() == {"open": True}
    bad = c.post("/api/auth/signup", json={"username": "bob", "password": "password-b", "invite_code": "nope"})
    assert bad.status_code == 400 and "invitation" in bad.json()["detail"]
    short = c.post("/api/auth/signup", json={"username": "bob", "password": "short", "invite_code": "cau-2026"})
    assert short.status_code == 400
    ok = c.post("/api/auth/signup", json={"username": "Bob", "password": "password-b", "invite_code": "cau-2026"})
    assert ok.status_code == 200
    assert c.get("/api/me").json()["username"] == "bob"
    again = client(web).post("/api/auth/signup", json={"username": "bob", "password": "password-c", "invite_code": "cau-2026"})
    assert again.status_code == 400 and "taken" in again.json()["detail"]


def test_signup_closed_without_code(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("INVITE_CODE", raising=False)
    import web.app

    module = importlib.reload(web.app)
    c = client(module)
    assert c.get("/api/signup-open").json() == {"open": False}
    assert c.post("/api/auth/signup", json={"username": "bob", "password": "password-b"}).status_code == 403


def test_login_logout_and_dev_accounts(web, tmp_path):
    c = client(web)
    assert c.post("/api/auth/login", json={"username": "livo", "password": "wrong"}).status_code == 400
    assert c.post("/api/auth/login", json={"username": "livo", "password": "dev-password-1"}).status_code == 200
    assert c.get("/api/me").json()["role"] == "dev"
    c.post("/api/auth/logout")
    assert c.get("/api/me").status_code == 401
    # The two devs without a password in DEV_ACCOUNTS got a generated one, written once.
    written = (tmp_path / "data" / "dev_accounts.txt").read_text()
    assert "jinyoung:" in written and "jeongwon:" in written and "livo" not in written


def test_slides_job_and_isolation(web, tmp_path):
    alice = signed_in(web)
    video = tmp_path / "lecture.mp4"
    slide_video(video)
    with video.open("rb") as f:
        r = alice.post("/api/jobs/slides", files={"file": ("lecture.mp4", f, "video/mp4")})
    assert r.status_code == 200, r.text
    job = wait(alice, r.json()["id"])
    assert job["status"] == "done", job
    assert len(job["items"]) == 3
    assert alice.get(job["pdf_url"]).content.startswith(b"%PDF")
    assert alice.get(job["items"][0]["url"]).headers["content-type"] == "image/png"
    assert job["stats"]["outputs"] == 3
    assert not (tmp_path / "data" / "jobs" / job["id"] / "input.mp4").exists()  # input deleted
    assert [j["id"] for j in alice.get("/api/jobs").json()] == [job["id"]]

    bob = signed_in(web, "bob", "password-b")
    assert bob.get(f"/api/jobs/{job['id']}").status_code == 404
    assert bob.get(job["pdf_url"]).status_code == 404
    assert bob.get("/api/jobs").json() == []
    assert bob.get("/api/jobs?all=1").status_code == 403

    livo = signed_in(web, "livo", "dev-password-1", dev=True)
    assert livo.get(f"/api/jobs/{job['id']}").json()["username"] == "alice"  # devs see every job
    assert len(livo.get("/api/jobs?all=1").json()) == 1

    assert alice.delete(f"/api/jobs/{job['id']}").json() == {"ok": True}
    assert alice.get(f"/api/jobs/{job['id']}").json()["status"] == "expired"
    assert alice.get(job["pdf_url"]).status_code == 404


def test_wrong_file_type(web, tmp_path):
    alice = signed_in(web)
    r = alice.post("/api/jobs/slides", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_board_job_with_corners(web, tmp_path):
    alice = signed_in(web)
    photo = np.full((120, 160, 3), 0.25, np.float32)
    photo[40:44, 30:130] = 0.9
    path = tmp_path / "board.png"
    io.write_image(path, photo)
    with path.open("rb") as f:
        r = alice.post("/api/jobs/board", files={"file": ("board.png", f, "image/png")})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "needs_corners"
    assert job["detection"]["width"] == 160 and job["detection"]["height"] == 120
    assert alice.get(job["photo_url"]).status_code == 200
    bad = alice.post(f"/api/jobs/{job['id']}/corners", json={"corners": [[0, 0], [1, 1]]})
    assert bad.status_code == 400
    corners = [[10, 10], [150, 12], [148, 110], [12, 108]]
    r = alice.post(f"/api/jobs/{job['id']}/corners", json={"corners": corners, "source": "manual"})
    assert r.status_code == 200
    done = wait(alice, job["id"])
    assert done["status"] == "done", done
    assert [i["label"] for i in done["items"]] == ["Enhanced board", "Black and white"]
    assert done["stats"]["rectified"] is True and done["stats"]["corners_source"] == "manual"
    again = alice.post(f"/api/jobs/{job['id']}/corners", json={"corners": None})
    assert again.status_code == 409


def test_board_job_without_rectification(web, tmp_path):
    alice = signed_in(web)
    path = tmp_path / "board.jpg"
    io.write_image(path, np.full((60, 80, 3), 0.25, np.float32))
    with path.open("rb") as f:
        job = alice.post("/api/jobs/board", files={"file": ("board.jpg", f, "image/jpeg")}).json()
    alice.post(f"/api/jobs/{job['id']}/corners", json={"corners": None})
    done = wait(alice, job["id"])
    assert done["status"] == "done" and done["stats"]["rectified"] is False


def test_video_job(web, tmp_path):
    alice = signed_in(web)
    frames = []
    for k in range(40):
        img = np.full((90, 160, 3), 0.2, np.float32)
        for line in range(min(k // 5 + 1, 5)):
            img[10 + 12 * line: 12 + 12 * line, 20:140] = 0.85
        frames.append(img)
    path = tmp_path / "lecture.mp4"
    io.write_video(path, frames, fps=10)
    with path.open("rb") as f:
        r = alice.post("/api/jobs/video", files={"file": ("lecture.mp4", f, "video/mp4")}, data={"mask": "offline"})
    assert r.status_code == 200, r.text
    job = wait(alice, r.json()["id"])
    assert job["status"] == "done", job
    assert job["items"] and job["pdf_url"]
    assert job["stats"]["mask"] == "offline P1" and job["stats"]["step"] == 5
    assert alice.post("/api/jobs/video", files={"file": ("a.mp4", b"x", "video/mp4")},
                      data={"mask": "magic"}).status_code == 400
    assert alice.post("/api/jobs/video", files={"file": ("a.mp4", b"x", "video/mp4")},
                      data={"preset": "P9"}).status_code == 400


def test_dev_pages(web, tmp_path):
    alice = signed_in(web)
    assert alice.get("/api/dev/stats").status_code == 403
    assert alice.get("/api/dev/results").status_code == 403
    livo = signed_in(web, "livo", "dev-password-1", dev=True)
    stats = livo.get("/api/dev/stats").json()
    assert stats["users"] == {"dev": 4, "user": 1}
    assert {u["username"] for u in stats["per_user"]} == {"livo", "jinyoung", "jiwon", "jeongwon", "alice"}
    results = livo.get("/api/dev/results").json()
    assert results["results"]["sections"]
    # Report pages: any HTML in REPORTS_DIR, only inside it.
    assert livo.get("/api/dev/reports/../app.py").status_code == 404
    assert livo.get("/api/dev/reports/results.json").status_code == 200
    assert alice.get("/api/dev/reports/results.json").status_code == 403


def test_restart_marks_unfinished_jobs(web, tmp_path, monkeypatch):
    alice = signed_in(web)
    user = web.db.one("SELECT id FROM users WHERE username = 'alice'")
    web.db.add_job("abc123", user["id"], "slides", "x.mp4", 1, "running", {})
    import web.app

    module = importlib.reload(web.app)  # same DATA_DIR: a server restart
    job = module.db.job("abc123")
    assert job["status"] == "error" and "restart" in job["message"]
    assert alice is not None


def test_bad_dev_passwords_do_not_stop_the_server(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEV_ACCOUNTS", "livo:abcd,jiwon:long-enough-1,stranger:password-x")
    import web.app

    module = importlib.reload(web.app)  # must not raise
    out = capsys.readouterr().out
    assert "'livo' is shorter" in out and "'stranger' is not a dev account" in out
    c = client(module)
    assert c.post("/api/auth/login", json={"username": "jiwon", "password": "long-enough-1"}).status_code == 200
    assert c.post("/api/auth/login", json={"username": "livo", "password": "abcd"}).status_code == 400
    assert "livo:" in (tmp_path / "dev_accounts.txt").read_text()  # got a generated one
