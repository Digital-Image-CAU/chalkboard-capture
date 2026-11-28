"""Optional OCR: turn an output board or slide into text with a vision model.

Supplementary tool, not part of the image processing: our contribution is the
clean board that is sent to the model. The model runs elsewhere and is reached
through an OpenAI-compatible chat API, so the code does not change with where it
runs (Ollama on a teammate's PC for the demo, a hosted endpoint later):

    OCR_URL      base URL, e.g. http://192.168.1.20:11434/v1 (Ollama) or https://api.openai.com/v1
    OCR_MODEL    model name, e.g. gemma4 (Ollama) or the provider's model id
    OCR_API_KEY  optional, sent as "Authorization: Bearer ..." (not needed for Ollama)
    OCR_TIMEOUT  optional, seconds per image (default 120)

Without OCR_URL / OCR_MODEL, or when the server does not answer, `read_text`
returns None and the caller simply skips the text: nothing else depends on OCR.
No extra dependency: the request uses the standard library.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from dataclasses import dataclass

import numpy as np

from chalkboard_capture import io

PROMPT = (
    "This image is a lecture board or slide. Transcribe all the text and formulas "
    "it contains, in reading order. Write formulas in LaTeX between $...$. "
    "Output only the transcription, no comments. If there is no text, output nothing."
)
MAX_SIDE = 1600  # longer side sent to the model (enough to read a board, smaller upload)


@dataclass(frozen=True)
class OcrConfig:
    url: str
    model: str
    api_key: str | None = None
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> OcrConfig | None:
        """Configuration from the environment, or None when OCR is not set up."""
        url, model = os.environ.get("OCR_URL", "").strip(), os.environ.get("OCR_MODEL", "").strip()
        if not url or not model:
            return None
        return cls(
            url=url.rstrip("/"),
            model=model,
            api_key=os.environ.get("OCR_API_KEY") or None,
            timeout=float(os.environ.get("OCR_TIMEOUT", "120")),
        )


def request_body(img: np.ndarray, model: str, prompt: str = PROMPT) -> dict:
    """OpenAI chat-completions request with the image inlined as a PNG data URL."""
    data = base64.b64encode(io.encode_image(img, ".png", max_side=MAX_SIDE)).decode("ascii")
    return {
        "model": model,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
            ],
        }],
    }


def read_text(img: np.ndarray, config: OcrConfig | None = None, prompt: str = PROMPT) -> str | None:
    """Text of one image, or None when OCR is not configured or the model is unreachable."""
    config = config or OcrConfig.from_env()
    if config is None:
        return None
    body = json.dumps(request_body(img, config.model, prompt)).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    request = urllib.request.Request(f"{config.url}/chat/completions", body, headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:  # noqa: S310
            answer = json.loads(response.read().decode("utf-8"))
        return str(answer["choices"][0]["message"]["content"]).strip()
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:  # URLError, timeouts, bad JSON
        print(f"OCR skipped ({type(error).__name__}: {error})")
        return None


def write_texts(
    images: list[tuple[str, np.ndarray]], folder, config: OcrConfig | None = None
) -> int:
    """OCR each (name, image): writes <name>.txt and one text.md with all of them.

    Stops at the first failure (a server that is down would otherwise make every
    image wait for the timeout). Returns the number of images read.
    """
    from pathlib import Path

    config = config or OcrConfig.from_env()
    if config is None:
        return 0
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, img in images:
        text = read_text(img, config)
        if text is None:
            break
        (folder / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        sections.append(f"## {name}\n\n{text}\n")
        print(f"OCR {name}: {len(text)} characters")
    if sections:
        (folder / "text.md").write_text("\n".join(sections), encoding="utf-8")
    return len(sections)


def available(config: OcrConfig | None = None) -> bool:
    """True when OCR is configured (it may still fail if the server is down)."""
    return (config or OcrConfig.from_env()) is not None


_reachable_cache: dict[str, tuple[float, bool]] = {}


def reachable(config: OcrConfig | None = None, timeout: float = 2.0, cache_seconds: float = 60.0) -> bool:
    """True when the model server answers now (GET <url>/models), cached for a minute.

    For a model on a teammate's PC: the website only offers OCR while that PC is on.
    """
    import time

    config = config or OcrConfig.from_env()
    if config is None:
        return False
    now = time.time()
    cached = _reachable_cache.get(config.url)
    if cached and now - cached[0] < cache_seconds:
        return cached[1]
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    try:
        request = urllib.request.Request(f"{config.url}/models", headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            ok = response.status == 200
    except (OSError, ValueError):
        ok = False
    _reachable_cache[config.url] = (now, ok)
    return ok
