"""Lettering's ownership map: exact distances, tie order, clipped boxes and dtype boundaries.
From app/: .venv/bin/python -I tests/block_owners_test.py (no GPU or network).
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import letter  # noqa: E402


def reference(shape, boxes):
    # Independent definition: first minimum in the stack of distances, not the running-minimum algorithm.
    distances = []
    for x0, y0, x1, y1 in boxes:
        mask = np.ones(shape, np.uint8)
        mask[y0:y1, x0:x1] = 0
        distances.append(cv2.distanceTransform(mask, cv2.DIST_L2, 3))
    return np.argmin(distances, axis=0)


def check(shape, boxes):
    got = letter.block_owners(shape, boxes)
    assert np.array_equal(got, reference(shape, boxes))
    assert not (got == -1).any()  # no unowned pixels
    return got


assert letter.block_owners((7, 9), []) is None
assert not check((3, 5), [[1, 0, 3, 1]]).any()
tie = check((3, 7), [[1, 0, 2, 3], [5, 0, 6, 3]])
assert (tie[:, 3] == 0).all()
overlap = check((8, 8), [[0, 0, 5, 5], [0, 0, 5, 5], [2, 2, 10, 10]])
assert not (overlap == 1).any() and overlap[4, 4] == 0 and overlap[-1, -1] == 2
for n, dtype in ((256, np.uint8), (257, np.uint16)):
    line = check((1, n), [[i, 0, i + 1, 1] for i in range(n)])
    assert line.dtype == dtype and line[0, -1] == n - 1
print("ok: no boxes, singletons, ties, overlapping and clipped boxes, 256/257 owners")

rng = random.Random(919)
for _ in range(300):
    h, w = rng.randint(1, 160), rng.randint(1, 160)
    boxes = []
    for i in range(rng.randint(1, 24)):
        x, y = rng.randrange(w), rng.randrange(h)
        boxes.append([x, y, x + rng.randint(0, w // 3 + 1), y + rng.randint(0, h // 3 + 1)])
    check((h, w), boxes)
print("ok: every pixel on 300 seeded pages, including zero-area boxes")
print("all passed")
