"""Solar fault pipeline: models, scoring and reporting."""
import os

# YOLO must never install packages by itself, neither in a Slurm job nor on the web server
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
