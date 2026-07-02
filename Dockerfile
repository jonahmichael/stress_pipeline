# ── Stress Pipeline — Docker Image ────────────────────────────────────────────
# Serves the FastAPI dashboard (api/server.py) on port 8000.
# Live EmotiBit capture stays on the host — this container handles
# Stages 0-4 processing, LDA inference, the agent layer, and the dashboard.
#
# Build:
#   docker build -t stress-pipeline .
#
# Run (with host data + model volumes so new sessions/retraining flow through):
#   docker run -p 8000:8000 \
#     --env-file .env \
#     -v D:/stress_pipeline/data:/app/data \
#     -v D:/stress_pipeline/models:/app/models \
#     -v D:/stress_pipeline/logs:/app/logs \
#     stress-pipeline
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.13-slim

# ── System dependencies ────────────────────────────────────────────────────────
# libgomp1   : OpenMP required by torch, faiss, xgboost
# libsndfile1: required by soundfile (heartpy dependency)
# gcc/g++    : needed to build any C extensions at install time
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .

# Install torch CPU-only FIRST — prevents pip from pulling the ~2 GB CUDA
# build from PyPI when it later processes requirements.txt.
# Adjust version tag if torch 2.12.0 isn't on the CPU index yet; fall back
# to the latest CPU wheel: torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir \
        torch==2.12.0 \
        --index-url https://download.pytorch.org/whl/cpu

# Install everything else; pip sees torch already satisfied and skips it.
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
# data/ and logs/ are intentionally NOT copied — mount them at runtime
# so new recordings and session history flow through without rebuilding.
# models/ IS copied so the image works standalone; mount to override with
# a freshly retrained model.
COPY config.py        ./config.py
COPY main.py          ./main.py
COPY pipeline/        ./pipeline/
COPY models/          ./models/
COPY agent/           ./agent/
COPY api/             ./api/
COPY train/           ./train/

# Create mount-point stubs so Docker doesn't auto-create them as root-owned
RUN mkdir -p /app/data/labeled_sessions /app/logs

# ── Runtime ───────────────────────────────────────────────────────────────────
EXPOSE 8000

# ASSUMPTION: FastAPI instance is named `app` in api/server.py.
# If it's named differently (e.g. `application`), change `api.server:app` below.
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
