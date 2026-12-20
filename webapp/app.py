"""Web app: upload a solar image, get a ranked fault list.

    uvicorn webapp.app:app --port 7860        # reads MODELS_DIR (models) and EXAMPLES_DIR (runs/examples)

Images are analysed in memory and never stored.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from solar_fault.pipeline import MODES, Pipeline

MAX_BYTES, MAX_PIXELS = 20_000_000, 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
app = FastAPI(title="Solar fault prioritization", docs_url=None, redoc_url=None)
pipe = Pipeline(Path(os.environ.get("MODELS_DIR", "models")))
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")
EXAMPLES = Path(os.environ.get("EXAMPLES_DIR", "runs/examples"))


def read_image(file: UploadFile) -> Image.Image:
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
    return img


def examples() -> list[dict]:
    path = EXAMPLES / "examples.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "modes": pipe.available(), "hosted": bool(os.environ.get("HOSTED")), "gpu": os.environ.get("HOSTED") == "gpu"}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), mode: str = Form(...), previous: UploadFile | None = File(None),
            days: float | None = Form(None)):
    if mode not in MODES:
        raise HTTPException(400, "Unknown image type.")
    if not pipe.available()[mode]:
        raise HTTPException(503, "The model for this image type is not installed yet.")
    img = read_image(file)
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


@app.post("/api/preview")
def preview(file: UploadFile = File(...)):
    """The photo as a JPEG, for file types that browsers cannot show."""
    buf = io.BytesIO()
    read_image(file).convert("RGB").save(buf, "JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


@app.post("/api/guess")
def guess(file: UploadFile = File(...)):
    return {"mode": pipe.guess_mode(read_image(file))}


@app.get("/api/examples")
def example_list():
    """Test photos with their true answer. The photos themselves are not part of the repository."""
    keep = ("mode", "file", "source", "true", "mask")
    return [{"id": n, **{k: e[k] for k in keep if k in e}, "true_panels": len(e.get("boxes_xywhn", []))} for n, e in enumerate(examples())]


@app.get("/api/examples/{n}/{kind}")
def example_file(n: int, kind: str):
    items = examples()
    if not 0 <= n < len(items) or kind not in ("file", "mask") or kind not in items[n]:
        raise HTTPException(404, "There is no such example.")
    return FileResponse(EXAMPLES / items[n][kind])


@app.get("/api/planner")
def planner():
    """What the repair planner needs: the scoring rules and the advice for every fault."""
    return {"weights": pipe.rules["weights"], "bands": pipe.rules["bands"],
            "faults": {f: {**r, "advice": pipe.advice[f], "manual_advice": pipe.manual.get(f)} for f, r in pipe.rules["faults"].items() if f != "normal"}}


@app.post("/api/score")
def score(body: dict = Body(...)):
    """Score a list of faults again with other weights: {weights, safety, items: [{fault, area, previous, days}]}."""
    try:
        items = body["items"]
        if len(items) > 3000:
            raise ValueError("too many faults")
        out = []
        for i in items:
            old, days = i.get("previous"), float(i.get("days") or 365)
            area = None if i.get("area") is None else float(i["area"])
            if not 0 < days < 36500 or not 0 <= (area or 0) <= 1:
                raise ValueError("the area or the number of days is not valid")
            out.append(pipe.score(i["fault"], area, body.get("weights"), old and (old["fault"], float(old["area"])), days,
                                  bool(body.get("safety", True))))
        return out
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise HTTPException(400, f"The score could not be calculated: {e}")


@app.get("/api/results")
def results():
    """Test results of the models, as written by the training job."""
    path = pipe.dir / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
