# syntax=docker/dockerfile:1.7
# Mad Scientist's Model Factory: one image with the API, the training worker and the built front end.

# ---------- 1. Build the front end ----------
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run typecheck && npm run build

# ---------- The Kokoro voices, 340 MB: a layer of its own, so that they are fetched once ----------
FROM python:3.12-slim AS voices
COPY msmf/voice_files.py /voice_files.py
RUN python /voice_files.py /opt/kokoro

# ---------- 2. Python with PyTorch for CUDA 12.8 ----------
FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300 \
    UV_CONCURRENT_DOWNLOADS=4 \
    UV_COMPILE_BYTECODE=1 \
    MSMF_WORKSPACE=/workspace \
    MSMF_ALLOWED_ROOTS=/data \
    MSMF_WEB_DIST=/app/web/dist \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/models/torch \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# UV_COMPILE_BYTECODE: every run starts a fresh Python process, and compiled packages load in a fraction of the time.
WORKDIR /app

# PyTorch first: it is the largest layer and changes least often. The version lives in the msmf folder.
COPY msmf/requirements-torch.txt msmf/requirements-torch.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r msmf/requirements-torch.txt

COPY --from=voices /opt/kokoro /opt/kokoro

COPY pyproject.toml README.md ./
COPY msmf/ msmf/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e ".[dev]"

COPY tests/ tests/
COPY plugins/ plugins/
COPY --from=web /web/dist web/dist

RUN mkdir -p /workspace /data /models
VOLUME ["/workspace", "/models"]
EXPOSE 8740

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8740/api/system', timeout=4)" || exit 1

# Listens on every interface inside the container; docker-compose.yml publishes it on 127.0.0.1 only.
# The web app is at /, the REST API at /api, and the MCP server (Streamable HTTP) at /mcp.
CMD ["msmf", "up", "--host", "0.0.0.0", "--port", "8740"]
