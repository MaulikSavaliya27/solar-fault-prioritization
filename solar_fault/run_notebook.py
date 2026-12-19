"""Execute the model notebook and save it with its results, as .ipynb and .html, in runs/report/."""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    nb = nbformat.read(REPO / "notebooks/solar_fault_models.ipynb", as_version=4)
    out = REPO / "runs/report"
    out.mkdir(parents=True, exist_ok=True)
    NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": str(REPO)}}).execute()
    nbformat.write(nb, out / "solar_fault_models.ipynb")
    from nbconvert import HTMLExporter
    html, _ = HTMLExporter().from_notebook_node(nb)
    (out / "solar_fault_models.html").write_text(html, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
