# NVIDIA official CUDA 12.1 + cuDNN 8 runtime image on Ubuntu 22.04.
# "runtime" (not "devel") is sufficient because we run pre-built PaddlePaddle
# binaries rather than compiling CUDA kernels.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install Python 3.10, pip, curl (for container health/debug checks), and OpenCV/PaddlePaddle system runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first so Docker caches the heavy dependency layer across
# application code edits.
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code.
COPY ocr_engine.py app.py ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

