# CUDA-enabled base image
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04

# --- env setup ---
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# --- system dependencies for olmocr and PDF rendering ---
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip git curl build-essential \
        poppler-utils gsfonts \
        ttf-mscorefonts-installer fonts-crosextra-caladea fonts-crosextra-carlito \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- install uv (now goes to ~/.local/bin) ---
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# --- ensure uv is on PATH for this and following layers ---
ENV PATH="/root/.local/bin:${PATH}"

# --- dependency install (pyproject.toml and optional lock file) ---
COPY pyproject.toml uv.lock* ./
RUN uv sync

# --- activate .venv for runtime ---
ENV PATH="/app/.venv/bin:/root/.local/bin:${PATH}"

# --- copy application code last for Docker cache efficiency ---
COPY app.py ./

# --- expose FastAPI port ---
EXPOSE 8000

# --- launch FastAPI (without reload for prod) ---
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
