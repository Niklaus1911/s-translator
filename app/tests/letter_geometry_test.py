"""Exact CPU controls for the lettering windows, mask fill and RGB bounds.
From app/: .venv/bin/python -I tests/letter_geometry_test.py
"""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import letter  # noqa: E402


def windows(rng):
    page = rng.integers(0, 256, (91, 127, 3), dtype=np.uint8)
    for rect in (None, (0, 0, 1, 1), (111, 88, 127, 91), (21, 35, 59, 57), (0, 0, 127, 91)):
        ink = np.zeros(page.shape[:2], np.uint8)
        if rect:
            x0, y0, x1, y1 = rect
            ink[y0:y1, x0:x1] = rng.integers(1, 256, (y1 - y0, x1 - x0), dtype=np.uint8)
        for angle in (0, 31, -55):
            foot = Image.fromarray(ink).rotate(angle, resample=Image.NEAREST)
            mask = np.asarray(foot) > 0
            assert np.array_equal(letter.background_pixels(page, mask), page[mask])
            for r in (0, 1, 6, 19):
                a = letter.under_ink(page, foot, foot.getbbox(), r)
                assert np.array_equal(a, page[letter.dilate(mask, r)])


def cavities(rng):
    # Every 3×3 topology, including a hole that reaches the exterior only diagonally.
    for i in range(512):
        m = ((i >> np.arange(9)) & 1).reshape(3, 3).astype(bool)
        assert np.array_equal(letter.fill_holes(m), binary_fill_holes(m))
    for h, w in ((57, 97), (1, 257), (32765, 3), (3, 32766), (70001, 2)):
        m = (rng.random((h, w)) < 0.6)[:, ::-1]
        assert np.array_equal(letter.fill_holes(m), binary_fill_holes(m))


def colours(rng):
    # Include every channel level, half-pixel medians, both sides of each strict cut, strided views.
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    page = rng.integers(0, 256, (53, 63, 3), dtype=np.uint8)
    for tol in (16, 20, 25, 30):
        for rgb in (ramp, page[::2, ::-1], page[:0]):
            for col in ([0, 0, 0], [255, 255, 255], [100.5, 100.5, 100.5],
                        [0.5, 200, 254.5], [np.nan, 0, 0], [1, 2, np.inf]):
                ref = np.abs(rgb.astype(np.float64) - col).max(2) < tol
                actual = letter.near_colour(rgb, col, tol)
                assert actual.dtype == bool and np.array_equal(actual, ref), (tol, col)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rng = np.random.default_rng(167)
    windows(rng)
    cavities(rng)
    colours(rng)
    print("ok   exact background and ink windows, four-neighbour holes and RGB bounds")
