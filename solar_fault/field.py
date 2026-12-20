"""Panels in a field photo: cut each one out upright and compare it with the other panels of the same photo.

The fault model learned from tight, upright pictures of single panels. In a field photo panels are often tilted, so a plain box
also holds parts of the neighbours and the ground, and every panel shows the same warm junction box. Both look like faults to the
model. Most panels in a photo are healthy, so a panel only counts as suspicious when it differs from the typical one.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

H, W = 40, 24      # comparison size of a panel
EDGE = 2           # border pixels ignored in the comparison: frames and small box errors
MIN_PANELS = 6     # fewer panels do not show what is typical
SPOT, LEVEL = 10.0, 6.0  # limits for "differs"; chosen on 12 test photos by eye, so check them on photos from your own camera


def tilt(gray: np.ndarray, boxes: np.ndarray) -> float:
    """Main direction of the panel edges in degrees, -45 to 45 (0 = upright), from the gradients inside the boxes."""
    gy, gx = np.gradient(gray.astype(np.float32))
    inside = np.zeros(gray.shape, bool)
    for x0, y0, x1, y1 in boxes[:, :4].round().astype(int):
        inside[max(y0, 0):y1, max(x0, 0):x1] = True
    mag = np.hypot(gx, gy) * inside
    strong = mag > np.percentile(mag[inside], 92) if inside.any() else inside  # panel edges, not noise
    if not strong.any():
        return 0.0
    ang = np.degrees(np.arctan2(gy[strong], gx[strong])) % 90
    hist = np.histogram(ang, 90, (0, 90), weights=np.minimum(mag[strong], np.percentile(mag[strong], 90)))[0]
    k = np.arange(-3, 4)
    smooth = sum(np.roll(hist, int(i)) * (4 - abs(i)) for i in k)
    top = int(smooth.argmax())
    near = hist[(top + k) % 90]
    a = top + 0.5 + float((near * k).sum() / max(near.sum(), 1e-6))
    return (a + 45) % 90 - 45


def upright(img: Image.Image, boxes: np.ndarray) -> tuple[list[Image.Image], float]:
    """One grey crop per box, turned upright when the panels are tilted."""
    g = img.convert("L")
    a = tilt(np.asarray(g.filter(ImageFilter.GaussianBlur(1.5))), boxes) if len(boxes) else 0.0
    if abs(a) < 8:  # nearly upright: the plain box is cleaner than a turned one
        return [g.crop([int(round(v)) for v in b[:4]]) for b in boxes], 0.0
    c, s = np.cos(np.radians(abs(a))), np.sin(np.radians(abs(a)))
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    # a box around a panel of size p x q turned by a: w = p*c + q*s, h = p*s + q*c
    ratio = np.clip(np.median((w - h) / (w + h)) * (c + s) / max(c - s, 0.15), -0.6, 0.6)  # (p - q) / (p + q), shared by the photo
    total = (w + h) / (c + s)
    out = []
    for b, t in zip(boxes, total):
        p, q = t * (1 + ratio) / 2, t * (1 - ratio) / 2
        cx, cy, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, np.radians(a)
        ux, uy = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
        corner = [np.array([cx, cy]) + i * p / 2 * ux + j * q / 2 * uy for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        size = (max(int(round(p)), 4), max(int(round(q)), 4))
        out.append(g.transform(size, Image.QUAD, [float(v) for pt in corner for v in pt], Image.BILINEAR))
    return out, a


def whole(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """True for panels that can be judged: not cut off by the edge of the photo and not a second box of the same panel."""
    b = boxes[:, :4]
    ok = (b[:, 0] > 3) & (b[:, 1] > 3) & (b[:, 2] < width - 3) & (b[:, 3] < height - 3)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i in np.flatnonzero(ok):
        w = np.minimum(b[i, 2], b[:, 2]) - np.maximum(b[i, 0], b[:, 0])
        h = np.minimum(b[i, 3], b[:, 3]) - np.maximum(b[i, 1], b[:, 1])
        inside = np.clip(w, 0, None) * np.clip(h, 0, None) / area[i]
        ok[i] = not ((inside > 0.8) & (area > 1.5 * area[i])).any() and not ((inside > 0.6) & (boxes[:, 4] > boxes[i, 4])).any()
    return ok


def compare(crops: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
    """(spot, level) per panel: how far its warmest spot and its overall warmth are above the typical panel, in noise units."""
    x = np.stack([np.asarray((c.transpose(Image.ROTATE_90) if c.width > c.height else c).resize((W, H), Image.BILINEAR), np.float32) for c in crops])
    level = np.median(x, (1, 2))
    x = x - level[:, None, None]
    # the junction box is at the top in some rows and at the bottom in others: turn all panels the same way round
    uneven = (np.clip(x, *np.percentile(x, (1, 99))) - np.clip(x, *np.percentile(x, (1, 99)))[:, ::-1]).reshape(len(x), -1)
    uneven /= np.linalg.norm(uneven, axis=1, keepdims=True) + 1e-6  # every panel gets the same say, however hot it is
    side = np.linalg.svd(uneven, full_matrices=False)[0][:, 0]
    x = np.where((side < 0)[:, None, None], x[:, ::-1], x)
    typical = np.median(x, 0)
    d = (x - typical)[:, EDGE:-EDGE, EDGE:-EDGE]
    d = (d[:, :-1, :-1] + d[:, 1:, :-1] + d[:, :-1, 1:] + d[:, 1:, 1:]) / 4
    noise = max(1.4826 * float(np.median(np.abs(d - np.median(d)))), 1.0)
    mid = np.median(level)
    spread = max(1.4826 * float(np.median(np.abs(level - mid))), 2.0)
    return np.sort(d.reshape(len(d), -1), 1)[:, -4] / noise, (level - mid) / spread
