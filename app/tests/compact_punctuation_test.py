"""Regression for a punctuation mask that used to eat the surrounding artwork.

Run from app/: .venv/bin/python -I tests/compact_punctuation_test.py
For real LaMa output, run benchmarks/fast_art.py --set zh.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import languages  # noqa: E402,F401  (before Pillow's fonts: our FriBiDi on Windows, raqm layout as on Linux)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

import erase  # noqa: E402
import fast_art  # noqa: E402


def main():
    _, original, src, core, ink = next(
        case for case in fast_art.cases("zh") if case[0] == "06p04-0")
    x, y, w, h = cv2.boundingRect(core.astype(np.uint8))
    box = [x, y, x + w, y + h]

    def run(img, *, glyph=core, ocr="?", flux=None, **flags):
        calls = []

        def spy(rgb, mask):
            calls.append(mask.copy())
            return np.full_like(rgb, 127)

        out, mask, log = erase.ours(img, [dict(box_i=box, ocr=ocr, **flags)],
                                    glyph, [], spy, art_inpaint=spy if flux else None)
        if not flux:
            assert np.array_equal(img[~mask], out[~mask])
        return calls, mask, log[0]

    for ocr in ("?", "？"):
        calls, mask, result = run(src, ocr=ocr)
        assert len(calls) == 1 and calls[0].sum() == mask.sum()
        assert result["method"] == "lama" and result["grow_px"] == 3, result
        assert mask[ink].all() and (mask & ~ink).sum() < ink.sum() / 3

    # The real glyph model recognises the hook but misses the detached dot.
    # A colour recovery is safe only while the whole pair fits the OCR box.
    only_hook = core.copy()
    only_hook[205:] = False
    _, restored, result = run(src, glyph=only_hook)
    assert result["grow_px"] == 3 and restored[ink].all()
    assert (restored & ~ink).sum() < ink.sum() / 2

    for opts in (dict(ocr="hello"), dict(ocr=""), dict(ocr=None), dict(sfx=True), dict(hint=[0, 0, 380, 380]),
                 dict(glyph=np.zeros_like(core)), dict(flux=True)):
        _, mask, result = run(src, **opts)
        assert result["grow_px"] != 3, (opts.keys(), result)
        if opts.get("sfx"):
            assert result["method"] == "keep-sfx" and not mask.any()
        else:
            assert mask.sum() > 2 * ink.sum(), (opts.keys(), result)

    for colour in ("white", "black", "#afa771", "#9e1d7f", "#382c42"):
        for width in (2, 4, 8):
            img = Image.fromarray(original)
            ImageDraw.Draw(img).text((192, 192), "?", anchor="mm", fill="#202735",
                                     font=ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 84),
                                     stroke_width=width, stroke_fill=colour)
            _, _, result = run(np.asarray(img))
            assert result["grow_px"] != 3, (colour, width, result)
    # On a real artwork edge these do not fill a whole ring. They used
    # to be left behind by the narrow mask even though the glyph was gone.
    font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 84)
    for (dx, dy), opacity, blur in (((5, 3), 255, 0), ((-11, 6), 145, 0), ((0, 13), 175, 1.3)):
        shadow = Image.new("L", (384, 384))
        ImageDraw.Draw(shadow).text((192 + dx, 192 + dy), "?", anchor="mm", font=font, fill=opacity)
        if blur:
            shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
        img = Image.composite(Image.new("RGB", shadow.size, "#5a3c4e"), Image.fromarray(original), shadow)
        ImageDraw.Draw(img).text((192, 192), "?", anchor="mm", font=font, fill="#202735")
        calls, _, result = run(np.asarray(img))
        assert result["method"] == "lama" and result["grow_px"] == 16 and len(calls) == 1, result

    # A thin clipped hook still looks like a valid pair, but its edge can fall outside
    # a narrow mask. Recover it with the original wide mask rather than leave black pixels.
    clipped_hook = core.copy()
    clipped_hook[:y + 3] = False
    calls, mask, result = run(src, glyph=clipped_hook)
    assert result["method"] == "lama" and result["grow_px"] == 16 and len(calls) == 1, result
    assert mask[ink].all()

    # With a tiny offset there may be too little exposed shadow on the dot for
    # a shape match. Connected ink-coloured spill still must not be left behind.
    for (dx, dy), colour, opacity in (((2, 2), "#141414", 120), ((2, 1), "#141414", 120),
                                     ((2, 2), "#1e1e1e", 140)):
        shade = Image.new("L", (384, 384))
        ImageDraw.Draw(shade).text((192 + dx, 192 + dy), "?", anchor="mm", font=font, fill=opacity)
        img = Image.composite(Image.new("RGB", shade.size, colour), Image.fromarray(original), shade)
        ImageDraw.Draw(img).text((192, 192), "?", anchor="mm", font=font, fill="#202735")
        calls, mask, result = run(np.asarray(img))
        strong = np.abs(np.asarray(img).astype(np.int16) - original).max(2) >= 64
        assert result["method"] == "lama" and len(calls) == 1 and mask[strong].all(), result

    for (dx, dy), opacity, blur, colour in (
        ((4, 1), 90, 2.4, (140, 72, 56)),
        ((0, 10), 90, 1.3, (218, 201, 125)),
        ((-13, 10), 118, 2.4, (140, 72, 56)),
    ):
        tint = Image.new("L", (384, 384))
        ImageDraw.Draw(tint).text((192 + dx, 192 + dy), "?", anchor="mm", font=font, fill=opacity)
        tint = tint.filter(ImageFilter.GaussianBlur(blur))
        img = Image.composite(Image.new("RGB", tint.size, colour), Image.fromarray(original), tint)
        ImageDraw.Draw(img).text((192, 192), "?", anchor="mm", font=font, fill="#202735")
        for glyph in (core, only_hook):
            calls, _, result = run(np.asarray(img), glyph=glyph)
            assert result["method"] == "lama" and result["grow_px"] == 16 and len(calls) == 1, result

    print("ok compact punctuation, clipped hooks, OCR fallback, outlines, short and long shadows, alternate eraser")


if __name__ == "__main__":
    main()
