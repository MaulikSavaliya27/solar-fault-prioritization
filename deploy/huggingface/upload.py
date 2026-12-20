"""Put the website on Hugging Face: python deploy/huggingface/upload.py [space name]

Log in first with "hf auth login". Builds the folder, creates the public Space on free ZeroGPU hardware, uploads, and waits until it runs.
Running it again updates the same Space. It never switches to paid hardware.
"""
import sys
import tempfile
import time
from pathlib import Path

from build_space import build
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError


def main(name: str = "solar-fault-prioritization") -> int:
    api = HfApi()
    try:
        repo = f"{api.whoami()['name']}/{name}"
    except (LocalTokenNotFoundError, HfHubHTTPError):
        print("Not logged in, or the login has expired. Run: hf auth login")
        return 1
    if not api.repo_exists(repo, repo_type="space"):
        try:
            api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=False)
        except HfHubHTTPError as e:
            print("Hugging Face did not create the Space:", e.server_message or e)
            return 1
    with tempfile.TemporaryDirectory() as tmp:
        print("Uploading", build(Path(tmp) / "space"))
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=Path(tmp) / "space", commit_message="Update the website", delete_patterns="*")
    print("Uploaded. Hugging Face now installs it, which can take 10 minutes or more.")
    for _ in range(90):
        time.sleep(20)  # first, so that an update is not mistaken for the old version still running
        run = api.get_space_runtime(repo)
        if run.stage == "RUNNING" or "ERROR" in run.stage:
            break
    print(f"State: {run.stage}. Page: https://huggingface.co/spaces/{repo}")
    return 0 if run.stage == "RUNNING" else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
