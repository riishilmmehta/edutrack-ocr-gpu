# EDUTrack OCR — GPU-Accelerated ID Card Reader

A GPU-accelerated OCR microservice that reads text fields off EDUTrack Smart NFC ID cards (student/staff names, ID numbers, departments, and other printed fields), built with PaddleOCR and served over a FastAPI HTTP API, running on NVIDIA CUDA.

## What it does

Upload an image of an ID card to the `/ocr` endpoint; the service detects text regions using a GPU-accelerated deep learning model, runs angle classification and text recognition on each region, and returns the detected text, confidence scores, and bounding boxes as JSON. Built to plug into the **EDUTrack Pro University Management System** Smart NFC ID Card workflow, and usable standalone for any ID-card or document OCR use case.

## Supported NVIDIA GPUs

Any CUDA-capable NVIDIA GPU with CUDA 12.1+ and cuDNN 8 support, including:

- **Consumer GPUs:** GTX 10-series and newer, all RTX series
- **Data-center GPUs:** T4, A10, A100, H100

## Project structure

```text
edutrack-ocr-gpu/
├── README.md
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── app.py
├── ocr_engine.py
├── .gitignore
├── LICENSE
├── examples/
│   └── sample_id_card.jpg
├── tests/
│   └── test_app.py
└── .github/
    └── workflows/
        └── docker-publish.yml
```

## Quick start (Docker + GPU)

> ⚠️ **Container GPU status:** the OCR engine (`ocr_engine.py` / `app.py`) has been
> verified end-to-end on a real NVIDIA Tesla T4 GPU (Google Colab), confirming
> `gpu_enabled: true`, 15/15 sample card fields detected, and GPU-resident inference
> (`2838 MiB` VRAM in `nvidia-smi`).
> The Docker container itself (`docker run --gpus all ...`) has not yet been
> run on a GPU host — this is the next verification step before NGC submission.

Pull the pre-built image from GHCR and run with GPU access:

```bash
docker pull ghcr.io/riishilmmehta/edutrack-ocr-gpu:latest
docker run --gpus all -p 8000:8000 ghcr.io/riishilmmehta/edutrack-ocr-gpu:latest
```

Or build locally:

```bash
docker build -t edutrack-ocr-gpu:latest .
docker run --gpus all -p 8000:8000 edutrack-ocr-gpu:latest
```

Verify the service is running:

```bash
curl http://localhost:8000/health
```

Run OCR on the included sample ID card:

```bash
curl -X POST http://localhost:8000/ocr -F "file=@examples/sample_id_card.jpg"
```

Example response:

```json
{
  "filename": "sample_id_card.jpg",
  "fields_detected": 6,
  "results": [
    {
      "text": "EDUTrack Pro",
      "confidence": 0.985,
      "box": [[12.0, 8.0], [180.0, 8.0], [180.0, 30.0], [12.0, 30.0]]
    },
    {
      "text": "Student ID: 20231045",
      "confidence": 0.962,
      "box": [[12.0, 45.0], [210.0, 45.0], [210.0, 67.0], [12.0, 67.0]]
    }
  ]
}
```

## Local development & tests

Install dependencies in a Python 3.10/3.11 virtual environment (requires CUDA 12.x if running with GPU):

```bash
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger UI is available at `http://localhost:8000/docs`.

Run unit tests (uses mocked PaddleOCR so tests run on CPU-only machines too):

```bash
pytest
```

## API reference

- `GET /` — Service metadata and endpoint links
- `GET /health` — Service and GPU status check (`{"status": "ok", "gpu_enabled": true}`)
- `POST /ocr` — Upload a JPEG/PNG image (`multipart/form-data` field `file`), returns detected text fields, confidence scores, and bounding boxes

## Environment variables

- `USE_GPU` (default: `true`) — Set to `false` for CPU-only fallback during local development.

## Built with

- NVIDIA CUDA 12.1 / cuDNN 8 (`nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04`)
- PaddlePaddle-GPU 2.6.1 (CUDA 12 wheel) & PaddleOCR 2.8.1
- FastAPI + Uvicorn
- Pillow & NumPy

## License

MIT

