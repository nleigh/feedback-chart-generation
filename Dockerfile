FROM node:22-alpine AS frontend
WORKDIR /gui
COPY gui/package*.json ./
RUN npm ci
COPY gui/ ./
RUN npm run build

# NVIDIA CUDA 13.0 runtime base image for PyTorch ML execution
FROM nvidia/cuda:13.0.2-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV UV_PROJECT_ENVIRONMENT=/opt/feedback-venv
ENV PATH="/opt/feedback-venv/bin:${PATH}"

# Install system dependencies
RUN rm -rf /var/lib/apt/lists/* \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        software-properties-common \
        ca-certificates \
        gnupg2 \
        curl \
        wget \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
        python3-pip \
        build-essential \
        ffmpeg \
        git \
        libgdiplus \
    && rm -rf /var/lib/apt/lists/*

# Set python3.11 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

RUN useradd --create-home --shell /bin/bash --uid 10001 appuser

WORKDIR /app

# Install pinned uv matching CI
COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

# Copy dependency definition and package metadata required by pyproject.toml
COPY integrations/basic-pitch-onnx ./integrations/basic-pitch-onnx
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY licenses ./licenses
COPY uv.lock ./
COPY feedback_chart_generation ./feedback_chart_generation
COPY src ./src
COPY scripts ./scripts
COPY skills ./skills

# Install the locked ML environment with the image's Python.
RUN uv sync --locked --no-dev --extra ml --no-cache --python /usr/bin/python3.11

# Copy project files
COPY . .
COPY --from=frontend /gui/dist ./gui/dist
RUN mkdir -p /app/data/output /app/data/input /app/logs /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser/.cache

USER appuser

VOLUME ["/app/data/output", "/app/data/input"]

CMD ["feedback-chart-generation", "--help"]
