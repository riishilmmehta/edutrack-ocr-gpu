"""Unit tests for ocr_engine and FastAPI app without requiring GPU or PaddleOCR."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


def _install_fake_paddleocr(mock_cls: MagicMock) -> None:
    """Provide a lightweight stub for paddleocr when running on CPU-only test hosts."""
    fake_module = types.ModuleType("paddleocr")
    fake_module.PaddleOCR = mock_cls
    sys.modules["paddleocr"] = fake_module


@pytest.fixture
def ocr_modules(monkeypatch):
    """Import ocr_engine and app cleanly with a mocked PaddleOCR backend."""
    mock_paddle_instance = MagicMock()
    mock_paddle_instance.ocr.return_value = [
        [
            (
                [[12, 8], [180, 8], [180, 30], [12, 30]],
                ("EDUTrack Pro", np.float32(0.98456)),
            ),
            (
                [[12, 45], [210, 45], [210, 67], [12, 67]],
                ("Student ID: 20231045", np.float32(0.95123)),
            ),
        ]
    ]
    mock_paddle_cls = MagicMock(return_value=mock_paddle_instance)
    _install_fake_paddleocr(mock_paddle_cls)

    for mod_name in ("ocr_engine", "app"):
        sys.modules.pop(mod_name, None)

    import app as app_module
    import ocr_engine as ocr_engine_module

    app_module.ocr_engine = None
    yield ocr_engine_module, app_module, mock_paddle_cls, mock_paddle_instance

    app_module.ocr_engine = None


def test_id_card_ocr_read_card(ocr_modules):
    ocr_engine_module, _, mock_paddle_cls, mock_paddle_instance = ocr_modules
    engine = ocr_engine_module.IDCardOCR(use_gpu=True, lang="en")

    mock_paddle_cls.assert_called_once_with(
        use_angle_cls=True,
        lang="en",
        use_gpu=True,
        show_log=False,
    )

    sample = Image.new("RGBA", (120, 80), color=(255, 255, 255, 255))
    fields = engine.read_card(sample)

    assert len(fields) == 2
    assert fields[0] == {
        "text": "EDUTrack Pro",
        "confidence": 0.9846,
        "box": [[12.0, 8.0], [180.0, 8.0], [180.0, 30.0], [12.0, 30.0]],
    }
    passed_array = mock_paddle_instance.ocr.call_args.args[0]
    assert isinstance(passed_array, np.ndarray)
    assert passed_array.shape == (80, 120, 3)
    assert mock_paddle_instance.ocr.call_args.kwargs == {"cls": True}


def test_id_card_ocr_empty_result(ocr_modules):
    ocr_engine_module, _, _, mock_paddle_instance = ocr_modules
    mock_paddle_instance.ocr.return_value = [None]
    engine = ocr_engine_module.IDCardOCR(use_gpu=False)

    fields = engine.read_card(Image.new("RGB", (50, 50)))
    assert fields == []


def test_health_and_root_endpoints(ocr_modules):
    _, app_module, _, _ = ocr_modules
    with TestClient(app_module.app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["service"] == "EDUTrack ID Card OCR"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "gpu_enabled": True}


def test_ocr_endpoint_with_sample_image(ocr_modules):
    _, app_module, _, _ = ocr_modules
    sample_path = Path(__file__).resolve().parents[1] / "examples" / "sample_id_card.jpg"
    assert sample_path.exists()

    with TestClient(app_module.app) as client, sample_path.open("rb") as f:
        resp = client.post(
            "/ocr",
            files={"file": ("sample_id_card.jpg", f, "image/jpeg")},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["filename"] == "sample_id_card.jpg"
    assert payload["fields_detected"] == 2
    assert len(payload["results"]) == 2
    assert payload["results"][0]["text"] == "EDUTrack Pro"


def test_ocr_endpoint_rejects_invalid_content_type(ocr_modules):
    _, app_module, _, _ = ocr_modules
    with TestClient(app_module.app) as client:
        resp = client.post(
            "/ocr",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        )
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]


def test_ocr_endpoint_rejects_corrupt_image(ocr_modules):
    _, app_module, _, _ = ocr_modules
    with TestClient(app_module.app) as client:
        resp = client.post(
            "/ocr",
            files={"file": ("broken.png", io.BytesIO(b"not-an-image"), "image/png")},
        )
    assert resp.status_code == 400
    assert "Could not read image file" in resp.json()["detail"]
