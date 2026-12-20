"""Put the models and the allowed example photos on a public Hugging Face model page: python deploy/streamlit/upload_files.py

Log in first with "hf auth login". Afterwards write the printed revision into page.py, so that the website uses exactly these files.
"""
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "huggingface"))
from build_space import ROOT, build  # noqa: E402


def collect(tmp: Path) -> Path:
    build(tmp / "all")
    out = tmp / "files"
    out.mkdir()
    (tmp / "all/models").rename(out / "models")
    (tmp / "all/runs/examples").rename(out / "examples")
    credits = (ROOT / "deploy/huggingface/space/README.md").read_text(encoding="utf-8").split("---\n", 2)[2]
    (out / "README.md").write_text(f"---\nlicense: agpl-3.0\ntags:\n- solar\n- thermal\n---\n# Solar fault models\n{credits}", encoding="utf-8")
    return out


if __name__ == "__main__":
    api = HfApi()
    repo = f"{api.whoami()['name']}/solar-fault-models"
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        print("revision:", api.upload_folder(repo_id=repo, folder_path=collect(Path(t)), commit_message="Models and example photos").oid)
