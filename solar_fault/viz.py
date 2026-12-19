"""Charts and tables for the notebook."""
from __future__ import annotations

import csv
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11, "text.color": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "figure.dpi": 110,
        "legend.frameon": False, "figure.constrained_layout.use": True})


def table(rows: list[dict], caption: str = ""):
    from IPython.display import HTML

    def cell(v):
        num = isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        text = f"{v:,.3f}" if isinstance(v, (float, np.floating)) else f"{v:,}" if num else str(v)
        return f"<td style='text-align:{'right' if num else 'left'}'>{html.escape(text)}</td>"

    if not rows:
        return HTML("<p>No rows.</p>")
    head = "".join(f"<th style='text-align:left'>{html.escape(str(k))}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(cell(v) for v in r.values()) + "</tr>" for r in rows)
    return HTML(f"<p><b>{html.escape(caption)}</b></p><table><tr>{head}</tr>{body}</table>")


def read_history(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def curves(h: dict, loss: list[tuple[str, str]], metric: list[tuple[str, str]], title: str):
    """Loss and metric side by side, each on its own axis."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, series, name in ((axes[0], loss, "loss"), (axes[1], metric, "validation score")):
        for (key, label), color in zip(series, (BLUE, ORANGE)):
            ax.plot(h["epoch"], h[key], color=color, label=label, marker="o" if len(h["epoch"]) < 15 else None, markersize=5)
        ax.set(xlabel="epoch", title=f"{title}: {name}")
        ax.xaxis.get_major_locator().set_params(integer=True)
        if len(series) > 1:
            ax.legend()
    axes[1].set_ylim(0, 1)
    return fig


def bars(labels, values, title: str, fmt: str = "{:.2f}", xmax: float | None = None):
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(labels) + 1))
    ax.barh(range(len(labels)), values, color=BLUE, height=0.62)
    top = xmax or max(max(values), 1e-9)
    for i, v in enumerate(values):
        ax.text(v + top * 0.01, i, fmt.format(v), va="center", color=INK)
    ax.set(yticks=range(len(labels)), yticklabels=labels, title=title, xlim=(0, top * 1.12))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    return fig


def confusion(conf, classes, title: str):
    c = np.asarray(conf, float)
    share = np.divide(c, c.sum(1, keepdims=True), out=np.zeros_like(c), where=c.sum(1, keepdims=True) > 0)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1 + 0.85 * n, 1 + 0.62 * n))
    im = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(n):
        for j in range(n):
            if c[i, j]:
                ax.text(j, i, f"{int(c[i, j])}", ha="center", va="center", color="white" if share[i, j] > 0.5 else INK, fontsize=10)
    ax.set(xticks=range(n), yticks=range(n), xlabel="predicted", ylabel="true", title=title)
    ax.set_xticklabels(classes, rotation=40, ha="right")
    ax.set_yticklabels(classes)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="share of the true class", shrink=0.8)
    return fig


def images(items, cols: int = 6, size: float = 1.8, title: str = ""):
    """items: list of (image, caption)."""
    rows = -(-len(items) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * (size + 0.35)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (im, cap) in zip(axes.flat, items):
        ax.imshow(im, cmap="gray")
        ax.set_title(cap, fontsize=8.5, fontweight="normal", loc="center")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    return fig


def overlay(gray: np.ndarray, masks: dict[str, np.ndarray], colors=((0.96, 0.45, 0.19), (0.15, 0.49, 0.88))) -> np.ndarray:
    """Colour up to two masks on a grey image: first orange, second blue."""
    rgb = np.repeat(gray[..., None].astype(float) / 255, 3, 2)
    for m, c in zip(masks.values(), colors):
        rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(c)
    return rgb
