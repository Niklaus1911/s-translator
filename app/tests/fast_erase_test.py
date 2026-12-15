"""Fast inpainting: do not flatten a thick text outline to a solid blob, and don't blur clean art
all the way to the edge of LaMa's safety margin. CPU, no weights: a solid fill makes every mask
and blend error visible. For a real model comparison see benchmarks/fast_art.py.
Run from app/: .venv/bin/python -I tests/fast_erase_test.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import erase  # noqa: E402

ART = np.random.default_rng(42).integers(65, 195, (182, 232, 3), dtype=np.uint8)


def solid(src, mask):
    return np.full_like(src, 250)


def text_case(text, size, stroke, colour, tag=False):
    """Same letters and detector box, on art with an outline or on a real close-fitting label."""
    opts = dict(xy=(116, 91), text=text, anchor="mm", font=ImageFont.truetype(
        str(ROOT / "fonts/DejaVuSans-Bold.ttf"), size))
    core = Image.new("L", (232, 182))
    ImageDraw.Draw(core).text(**opts, fill=255)
    g = np.asarray(core) > 127
    x, y, w, h = cv2.boundingRect(g.astype(np.uint8))
    page = Image.fromarray(ART)
    if tag:
        ImageDraw.Draw(page).rounded_rectangle(
            (x - stroke, y - stroke, x + w + stroke - 1, y + h + stroke - 1),
            radius=stroke if tag == "round" else 0, fill=colour)
    expected = np.asarray(page).copy()
    ImageDraw.Draw(page).text(**opts, fill=0, stroke_width=0 if tag else stroke, stroke_fill=colour)
    return np.asarray(page), g, [{"box_i": [x, y, x + w, y + h]}], expected


def outlines():
    for text, size, stroke, colour in (("M", 60, 8, "white"), ("88", 62, 10, (90, 150, 240))):
        src, g, boxes, bg = text_case(text, size, stroke, colour)
        out, mask, log = erase.ours(src, boxes, g, [], solid)
        ink = np.any(src != bg, axis=2)
        assert log[0]["method"] == "lama" and mask[ink].all()
        assert (out[ink] == 250).all() and np.array_equal(src[~mask], out[~mask])
        # The new routing belongs to Fast, not a change to the diffusion path.
        _, _, quality = erase.ours(src, boxes, g, [], solid, art_inpaint=solid)
        assert quality[0]["method"] == "card"
    print("  ok   white and coloured outlines removed whole by Fast; other erasers' routing unchanged")
    for tag in ("round", "rect"):
        for text, size in (("!", 58), ("M", 60), ("88", 62)):
            src, g, boxes, expected = text_case(text, size, 10, "white", tag)
            out, mask, log = erase.ours(src, boxes, g, [], solid)
            assert log[0]["method"] == "card" and np.array_equal(out, expected), (tag, text, log)
    print("  ok   actual rectangular and rounded tags stay intact, even around a single exclamation mark")


def compositing():
    g = np.zeros(ART.shape[:2], bool)
    g[56:92, 85:92] = True
    box = {"box_i": [85, 56, 92, 92]}
    src = ART.copy()
    src[g] = 0
    calls = []

    def spy(img, m):
        calls.append(m.copy())
        return solid(img, m)

    out, mask, log = erase.ours(src, [box], g, [], spy)
    assert log[0]["method"] == "lama" and len(calls) == 1
    assert np.array_equal(calls[0], erase.dilate(g, 16)) and np.array_equal(calls[0], mask)
    assert (out[erase.dilate(g, 12)] == 250).all() and np.array_equal(src[~mask], out[~mask])
    # On a straight edge the first three pixels ease from the source to the fill.
    ratio = (out[70, 69:73, 0].astype(float) - src[70, 69:73, 0]) / (250 - src[70, 69:73, 0])
    assert 0 < ratio[0] < ratio[1] < ratio[2] < ratio[3] == 1
    print("  ok   16 px inference margin unchanged, soft edge, no leak into glyphs or outside the mask")

    # The balloon's allowed area starts on the first column of the text: not an edge to fade.
    bubble = np.zeros_like(g)
    bubble[12:-12, 81:202] = True
    out, mask, log = erase.ours(src, [box], g, [bubble], solid)
    assert log[0]["in_bubble"] and not mask[~bubble].any() and (out[g] == 250).all()
    # Each letter lies in the other's safety margin. The stronger coverage wins in both orders.
    g[56:92, 106:113] = True
    src[g] = 0
    other = {"box_i": [106, 56, 113, 92]}
    for boxes in ([box, other], [other, box]):
        calls.clear()
        out, mask, log = erase.ours(src, boxes, g, [], spy)
        assert len(calls) == 2 and (out[g] == 250).all()
    print("  ok   overlapping masks and clipping to a balloon never soften the type itself")


if __name__ == "__main__":
    outlines()
    compositing()
    print("all passed")
