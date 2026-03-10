# ── Stage 1: Base ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Stage 2: Dependencies ────────────────────────────────────────────────────
FROM base AS deps

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 3: Application ─────────────────────────────────────────────────────
FROM deps AS app

COPY . .
RUN pip install -e .

# Create output directories
RUN mkdir -p outputs/gradcam checkpoints

# ── Runtime ──────────────────────────────────────────────────────────────────
EXPOSE 8000

ENV CONFIG_PATH=configs/default.yaml
ENV DEVICE=cpu

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
