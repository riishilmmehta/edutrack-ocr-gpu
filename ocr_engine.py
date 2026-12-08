"""GPU-accelerated OCR engine wrapper built on PaddleOCR for ID card reading."""

from __future__ import annotations

from typing import Any

import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageOps


class IDCardOCR:
    """
    Wraps PaddleOCR for reading text off ID card images using the GPU.

    The model is loaded ONCE when the class is instantiated, not on every
    request — loading a deep learning model takes seconds, while running
    inference on an already-loaded model takes milliseconds.
    """

    def __init__(self, use_gpu: bool = True, lang: str = "en") -> None:
        self.use_gpu = use_gpu
        self.lang = lang
        # use_angle_cls=True corrects rotated text common on photographed ID cards.
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            use_gpu=use_gpu,
            show_log=False,
        )

    def read_card(self, image: Image.Image) -> list[dict[str, Any]]:
        """
        Run OCR on a PIL Image and return detected text fields with
        confidence scores and bounding-box corner coordinates.
        """
        # Normalize EXIF phone orientation and convert to 3-channel RGB matrix.
        normalized = ImageOps.exif_transpose(image).convert("RGB")
        image_array = np.array(normalized)

        # cls=True applies the angle classifier loaded during initialization.
        result = self.ocr.ocr(image_array, cls=True)

        fields: list[dict[str, Any]] = []
        if result and result[0]:
            for detection in result[0]:
                box, (text, confidence) = detection
                fields.append(
                    {
                        "text": str(text),
                        "confidence": round(float(confidence), 4),
                        "box": [[float(x), float(y)] for x, y in box],
                    }
                )
        return fields
