"""The website on a free Hugging Face Space (Gradio SDK, ZeroGPU).

Same page and code as on a PC. Only the analysis is different: it runs on the shared GPU, through Gradio's queue. If no GPU is free or a
visitor's daily GPU time is used up, the page sends the photo to /api/analyze, which runs on the CPU.
"""
import os

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ["HOSTED"] = "gpu"

import spaces  # noqa: E402  must come before torch

import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402
from fastapi import UploadFile  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from gradio import Server  # noqa: E402

from solar_fault.pipeline import FILES, Pipeline  # noqa: E402
from webapp import app as web  # noqa: E402

gpu = Pipeline(web.pipe.dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
for key in FILES:
    gpu._get(key)  # load now, so that no GPU time is spent on it
    if key.startswith("det"):
        gpu.loaded[key].to(gpu.dev)

server = Server(title="Solar fault prioritization", docs_url=None, redoc_url=None, openapi_url=None)
server.include_router(web.app.router)
server.mount("/static", StaticFiles(directory="webapp/static"), name="page")


@spaces.GPU(duration=15)
def on_gpu(data: bytes, mode: str, previous: dict | None, days: float) -> dict:
    return gpu.analyze(web.read_image(UploadFile(io.BytesIO(data))), mode, previous, days)


@server.api(name="analyze")
def analyze(photo: str, mode: str, previous: str, days: float) -> str:
    """photo: the file as base64 text, so that nothing is written to disk. previous: an earlier report, or empty."""
    if len(photo) > web.MAX_BYTES * 4 / 3 + 8:
        raise ValueError("The image is larger than 20 MB.")
    return json.dumps(on_gpu(base64.b64decode(photo), mode, json.loads(previous) if previous else None, days))


if __name__ == "__main__":
    server.launch(ssr_mode=False)
