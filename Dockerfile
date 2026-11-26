FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    TMPDIR=/data/tmp

WORKDIR /app

COPY web/requirements.txt web/requirements.txt
RUN pip install --no-cache-dir -r web/requirements.txt

COPY pyproject.toml README.md ./
COPY chalkboard_capture chalkboard_capture
COPY web web
# --no-deps: keep opencv-python-headless instead of the opencv-python listed in pyproject
RUN pip install --no-cache-dir --no-deps .

# Non-root user; /data is created with its ownership so a fresh Docker volume inherits it.
RUN useradd --create-home --uid 1000 app && mkdir -p /data/tmp && chown -R app:app /data
USER app
VOLUME /data

EXPOSE 8000
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
