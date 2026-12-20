"""Fetch the models and example photos once, then show our own page over the whole window."""
import os
from pathlib import Path

import streamlit as st
from huggingface_hub import snapshot_download

REPO, REVISION = "MaulikS27/solar-fault-models", "c10675556f37965fbc50be67ca6b3a35c322d0c2"

st.set_page_config(page_title="Solar fault prioritization", layout="wide")


@st.cache_resource(show_spinner=False)
def fetch() -> None:
    snapshot_download(REPO, revision=REVISION, local_dir=Path(os.environ["MODELS_DIR"]).parent, allow_patterns=["models/*", "examples/**"])


with st.spinner("Starting the website. The first start takes a minute or two."):
    fetch()

# Streamlit Community Cloud serves the app below /~/+/, a PC serves it at /. The script makes the frame, because st.html removes frame tags.
st.html("""
<script>
  if (!document.getElementById('site')) {
    const frame = document.createElement('iframe');
    frame.id = 'site';
    frame.title = 'Solar fault prioritization';
    frame.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;border:0;z-index:999999;background:#fff';
    frame.src = (location.pathname.startsWith('/~/+/') ? '/~/+/' : '/') + 'site/';
    document.body.append(frame);
  }
</script>
""", unsafe_allow_javascript=True)
