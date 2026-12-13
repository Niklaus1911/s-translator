"""A balloon with a soft edge and no outline (a white cloud on a pale background): the second detector finds its
box, but there is no line for the edge-based tracing to follow. The letterer must still take it for a balloon
(tracing by its colour inside that box) and keep the English inside it; it used to set the text as free text, in
two long lines wider than the balloon. A synthetic page, no GPU and no model. Run from app/:
  .venv/bin/python -I tests/soft_balloon_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import letter  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    W, H, cx, cy, a, b = 1000, 800, 500, 380, 300, 170
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2)
    alpha = np.clip((1.12 - r) / 0.24, 0, 1)[..., None]  # white inside, fading out over about 40 px
    page = (alpha * 255 + (1 - alpha) * np.array([190, 205, 170])).astype(np.uint8)
    text_box = [330, 340, 670, 420]
    glyph = np.zeros((H, W), bool)
    for row in range(2):  # two lines of "characters"
        for k in range(8):
            glyph[346 + row * 38:376 + row * 38, 342 + k * 40:372 + k * 40] = True
    orig = page.copy()
    orig[glyph] = 20
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("detect", "erase", "crops/p", "pages", "letter"):
            (tmp / d).mkdir(parents=True)
        Image.fromarray(orig).save(tmp / "pages/p.png")
        Image.fromarray(page).save(tmp / "erase/p.ours.png")
        Image.fromarray((glyph * 255).astype(np.uint8)).save(tmp / "detect/p.glyphs.png")
        np.savez(tmp / "detect/p.masks.npz")
        (tmp / "detect/p.json").write_text(json.dumps({"page": "p.png", "size": [W, H], "koharu": [
            {"cls": "text", "box": text_box, "score": 0.9}], "ogkalu": [
            {"cls": "bubble", "box": [cx - a - 5, cy - b - 5, cx + a + 5, cy + b + 5], "score": 0.9}]}))
        (tmp / "crops/p/boxes.json").write_text(json.dumps([{"file": "00.png", "box": text_box}]))
        (tmp / "crops/p/ocr_routed.json").write_text(json.dumps({"00.png": {"lang": "zh", "text": "字" * 16}}))
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
        script = {"lang": "en", "skipped": [], "blocks": [
            {"files": ["00.png"], "text": "As mayor of this town, I hereby declare the great potion contest open!"}]}
        canvas, layout = letter.letter_page("p", script)
        e = layout[0]
        ink = np.abs(np.asarray(canvas.convert("RGB")).astype(int) - page.astype(int)).max(2) > 40
        ys, xs = np.nonzero(ink)
        inside = ((xs - cx) / a) ** 2 + ((ys - cy) / b) ** 2 <= 1.0  # the balloon's solid white
        print(f"     kind {e['kind']}, {len(e['lines'])} lines at {e['size']} px, ink from x {xs.min()} to {xs.max()} "
              f"(the balloon's white: {cx - a} to {cx + a})")
        expect("the soft balloon is taken for a balloon, not for free text", e["kind"] == "traced")
        expect("every letter is inside the balloon's white", bool(inside.all()))
        expect("no outline is drawn around the letters", e["outline"] is None)
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
