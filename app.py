"""FastAPI microservice exposing GPU-accelerated ID card OCR for EDUTrack Pro."""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from ocr_engine import IDCardOCR

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}

ocr_engine: IDCardOCR | None = None


def _env_use_gpu() -> bool:
    return os.getenv("USE_GPU", "true").strip().lower() in {"1", "true", "yes"}


def get_ocr_engine() -> IDCardOCR:
    """Return the singleton OCR engine, initializing it once on first access."""
    global ocr_engine
    if ocr_engine is None:
        ocr_engine = IDCardOCR(use_gpu=_env_use_gpu())
    return ocr_engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-load the OCR model once when the server starts."""
    get_ocr_engine()
    yield


app = FastAPI(
    title="EDUTrack ID Card OCR",
    description="GPU-accelerated OCR service for reading EDUTrack Smart NFC ID cards",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    """Service metadata and helpful links."""
    return {
        "service": "EDUTrack ID Card OCR",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    """Confirm the service and OCR engine are up."""
    engine = get_ocr_engine()
    return {"status": "ok", "gpu_enabled": engine.use_gpu}


@app.post("/ocr")
async def read_id_card(file: UploadFile = File(...)):  # noqa: B008
    """Accept an uploaded ID card image and return detected text fields as JSON."""
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPEG or PNG.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read image file.")

    engine = get_ocr_engine()
    fields = engine.read_card(image)

    return JSONResponse(
        content={
            "filename": file.filename,
            "fields_detected": len(fields),
            "results": fields,
        }
    )
