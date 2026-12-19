"""Web app: upload a solar image, get a ranked fault list.

    MODELS_DIR=models uvicorn webapp.app:app --port 7860

Images are analysed in memory and never stored.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from solar_fault.pipeline import MODES, Pipeline

MAX_BYTES, MAX_PIXELS = 20_000_000, 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
app = FastAPI(title="Solar fault prioritization", docs_url=None, redoc_url=None)
pipe = Pipeline(Path(os.environ.get("MODELS_DIR", "models")))


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "modes": pipe.available()}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), mode: str = Form(...), previous: UploadFile | None = File(None),
            days: float | None = Form(None)):
    if mode not in MODES:
        raise HTTPException(400, "Unknown image type.")
    if not pipe.available()[mode]:
        raise HTTPException(503, "The model for this image type is not installed yet.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 20 MB.")
    try:
        img = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "BMP", "TIFF"])
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "The image has more than 40 megapixels.")
        img.load()
        img = ImageOps.exif_transpose(img)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "This file could not be read as a JPEG, PNG, BMP or TIFF image.")
    if min(img.size) < 16:
        raise HTTPException(400, "The image is too small to analyse.")
    old = None
    if previous is not None and previous.filename:
        try:
            old = json.loads(previous.file.read(MAX_BYTES))
            if days is not None and not 0 < days < 36500:
                raise ValueError
        except ValueError:
            raise HTTPException(400, "The earlier report or the number of days is not valid.")
    try:
        return pipe.analyze(img, mode, old, days)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        if old is not None:
            raise HTTPException(400, f"The earlier report could not be used: {e}")
        raise
