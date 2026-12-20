import numpy as np
from PIL import Image, ImageDraw

from solar_fault import field


def photo(angle=0.0, hot=(), rows=2, cols=6, p=44, q=72):
    """Panels with a warm junction box each, some with a hot cell, on dark ground."""
    im = Image.new("L", (640, 512), 60)
    d, boxes = ImageDraw.Draw(im), []
    r = np.radians(angle)
    turn = lambda x, y: (320 + (x * np.cos(r) - y * np.sin(r)), 256 + (x * np.sin(r) + y * np.cos(r)))
    for n in range(rows * cols):
        x, y = (n % cols - cols / 2) * (p + 3), (n // cols - rows / 2) * (q + 3)
        rect = lambda a, b, w, h: [turn(x + a, y + b), turn(x + a + w, y + b), turn(x + a + w, y + b + h), turn(x + a, y + b + h)]
        d.polygon(rect(0, 0, p, q), fill=150)
        d.polygon(rect(p / 2 - 4, q - 9 if n < cols else 3, 8, 6), fill=170)  # junction box, turned in the second row
        if n in hot:
            d.polygon(rect(8, 30, 9, 9), fill=230)
        c = np.array(rect(0, 0, p, q))
        boxes.append([*c.min(0), *c.max(0), 0.9])
    a = np.asarray(im, np.float32) + np.random.default_rng(0).normal(0, 2, (512, 640))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)), np.array(boxes)


def test_only_the_hot_panels_stand_out():
    for angle in (0, 20, -28):
        im, boxes = photo(angle, hot=(3, 8))
        crops, found = field.upright(im, boxes)
        assert abs(found - angle) < 2
        spot, level = field.compare(crops)
        assert set(np.flatnonzero(spot > field.SPOT)) == {3, 8} and (level < field.LEVEL).all()


def test_healthy_photo_has_no_faults():
    im, boxes = photo(22)
    spot, level = field.compare(field.upright(im, boxes)[0])
    assert (spot < field.SPOT).all() and (level < field.LEVEL).all()


def test_cut_off_panels_and_slices_are_not_judged():
    b = np.array([[0, 10, 50, 90, .9], [60, 10, 110, 90, .9], [95, 10, 110, 90, .5], [120, 10, 170, 90, .9]], float)
    assert field.whole(b, 400, 300).tolist() == [False, True, False, True]
