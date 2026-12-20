"""The website on Streamlit Community Cloud (free). Main file path there: deploy/streamlit/streamlit_app.py

Our own page and API run under /site/. page.py is the Streamlit page around them: it fetches the model files once, then shows /site/.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = Path(tempfile.gettempdir()) / "solar_files"
os.environ.setdefault("MODELS_DIR", str(FILES / "models"))
os.environ.setdefault("EXAMPLES_DIR", str(FILES / "examples"))
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["HOSTED"] = "1"
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from starlette.routing import Mount  # noqa: E402

from webapp.app import app as site  # noqa: E402

app = st.App(Path(__file__).with_name("page.py"), routes=[Mount("/site", app=site)])
