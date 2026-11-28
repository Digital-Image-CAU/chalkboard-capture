import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from chalkboard_capture import io, ocr


class FakeModel(BaseHTTPRequestHandler):
    """Answers like Ollama's OpenAI-compatible /v1/chat/completions."""

    requests: list = []
    reply = "$y = ax^2 + bx + c$"

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeModel.requests.append((self.path, dict(self.headers), body))
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": f"  {self.reply}\n"}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data.encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeModel.requests = []
    httpd = HTTPServer(("127.0.0.1", 0), FakeModel)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def image():
    img = np.full((40, 60, 3), 0.2, np.float32)
    img[10:12, 5:55] = 0.9
    return img


def test_not_configured(monkeypatch):
    monkeypatch.delenv("OCR_URL", raising=False)
    monkeypatch.delenv("OCR_MODEL", raising=False)
    assert ocr.OcrConfig.from_env() is None
    assert not ocr.available()
    assert ocr.read_text(image()) is None


def test_request_and_answer(server, monkeypatch):
    monkeypatch.setenv("OCR_URL", server + "/")
    monkeypatch.setenv("OCR_MODEL", "gemma4")
    monkeypatch.setenv("OCR_API_KEY", "secret")
    assert ocr.read_text(image()) == FakeModel.reply
    path, headers, body = FakeModel.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    assert body["model"] == "gemma4"
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "text"
    url = content[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    # The image that arrives is the one we sent.
    sent = base64.b64decode(url.split(",", 1)[1])
    assert sent.startswith(b"\x89PNG")


def test_unreachable_server_is_skipped(capsys):
    config = ocr.OcrConfig(url="http://127.0.0.1:9", model="m", timeout=2)
    assert ocr.read_text(image(), config) is None
    assert "OCR skipped" in capsys.readouterr().out


def test_write_texts_and_stop_at_first_failure(server, tmp_path):
    config = ocr.OcrConfig(url=server, model="m")
    n = ocr.write_texts([("a", image()), ("b", image())], tmp_path, config)
    assert n == 2
    assert (tmp_path / "a.txt").read_text().strip() == FakeModel.reply
    assert "## b" in (tmp_path / "text.md").read_text()

    down = ocr.OcrConfig(url="http://127.0.0.1:9", model="m", timeout=2)
    assert ocr.write_texts([("c", image()), ("d", image())], tmp_path / "down", down) == 0
    assert not (tmp_path / "down" / "text.md").exists()


def test_encode_image_reduces_large_images():
    big = np.zeros((300, 2000, 3), np.float32)
    small = io.encode_image(big, ".png", max_side=500)
    assert small.startswith(b"\x89PNG")
    assert len(small) < len(io.encode_image(big, ".png"))


def test_cli_board_ocr(server, tmp_path, monkeypatch):
    from chalkboard_capture.__main__ import main

    monkeypatch.setenv("OCR_URL", server)
    monkeypatch.setenv("OCR_MODEL", "m")
    photo = tmp_path / "photo.png"
    io.write_image(photo, np.full((60, 80, 3), 0.2, np.float32))
    main(["board", str(photo), "-o", str(tmp_path / "out" / "board.png"), "--no-select", "--ocr"])
    assert (tmp_path / "out" / "board.txt").read_text().strip() == FakeModel.reply


def test_cli_ocr_without_model(tmp_path, monkeypatch, capsys):
    from chalkboard_capture.__main__ import main

    monkeypatch.delenv("OCR_URL", raising=False)
    photo = tmp_path / "photo.png"
    io.write_image(photo, np.full((60, 80, 3), 0.2, np.float32))
    main(["board", str(photo), "-o", str(tmp_path / "board.png"), "--no-select", "--ocr"])
    assert (tmp_path / "board.png").exists()
    assert "OCR skipped" in capsys.readouterr().out


class Models(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        ok = self.path == "/v1/models"
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, *args):
        pass


def test_reachable():
    httpd = HTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        up = ocr.OcrConfig(url=f"http://127.0.0.1:{httpd.server_address[1]}/v1", model="m")
        assert ocr.reachable(up, cache_seconds=0)
    finally:
        httpd.shutdown()
    down = ocr.OcrConfig(url="http://127.0.0.1:9/v1", model="m")
    assert not ocr.reachable(down, timeout=1, cache_seconds=0)
