"""A balloon the translator gave no English (translate.py marks it "no_english", its text empty): letter.py puts its
original text back, as when no English fits, and letters the rest of the page; the layout says why ("why": "no
English"), so the desktop and web apps can say so and Edit text can give it English. Synthetic page, no GPU and no
model. Run from app/:
  .venv/bin/python -I tests/keep_source_test.py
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
W, H = 900, 700
BOXES = [[100, 100, 400, 140], [100, 400, 400, 440]]  # two lines of text on a flat white page


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def page(tmp, stem):
    """The page in the job folder: its glyphs drawn in black (the original), the erased page white."""
    img = np.full((H, W, 3), 255, np.uint8)
    glyph = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in BOXES:
        for k in range((x1 - x0) // 26):
            glyph[y0 + 4:y1 - 4, x0 + 3 + 26 * k:x0 + 21 + 26 * k] = True
    orig = img.copy()
    orig[glyph] = 0
    for d in ("detect", "erase", f"crops/{stem}", "pages", "letter"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    Image.fromarray(orig).save(tmp / f"pages/{stem}.png")
    Image.fromarray(img).save(tmp / f"erase/{stem}.ours.png")
    Image.fromarray((glyph * 255).astype(np.uint8)).save(tmp / f"detect/{stem}.glyphs.png")
    np.savez(tmp / f"detect/{stem}.masks.npz")
    (tmp / f"detect/{stem}.json").write_text(json.dumps({"page": f"{stem}.png", "size": [W, H], "koharu": [
        {"cls": "text", "box": b, "score": 0.9} for b in BOXES], "ogkalu": []}))
    (tmp / f"crops/{stem}/boxes.json").write_text(json.dumps([{"file": f"{i:02d}.png", "box": b}
                                                              for i, b in enumerate(BOXES)]))
    (tmp / f"crops/{stem}/ocr_routed.json").write_text(json.dumps(
        {f"{i:02d}.png": {"lang": "ja", "text": "字" * 10} for i in range(len(BOXES))}))
    return orig, img


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
        orig, erased = page(tmp, "p1")
        script = {"lang": "en", "skipped": [], "blocks": [
            {"files": ["00.png"], "src": "字" * 10, "text": "Hello there, my friend."},
            {"files": ["01.png"], "src": "字" * 10, "text": "", "no_english": True}]}
        _, size = letter.letter_page("p1", script, measure_only=True)
        expect("the measuring pass still finds the page's size (from the balloon with English)", size is not None)
        canvas, layout = letter.letter_page("p1", script)
        out = np.asarray(canvas.convert("RGB"))
        kinds = [(e["kind"], e.get("why")) for e in layout]
        print("     layout:", kinds)
        x0, y0, x1, y1 = BOXES[1]
        expect("the balloon with no English: its original text is put back, and the layout says why",
               ("source-kept", "no English") in kinds and np.array_equal(out[y0:y1, x0:x1], orig[y0:y1, x0:x1]))
        x0, y0, x1, y1 = BOXES[0]
        lettered = [e for e in layout if e["kind"] != "source-kept"]
        expect("the other balloon is lettered in English, not given its original back",
               len(lettered) == 1 and lettered[0].get("text_box")
               and not np.array_equal(out[y0:y1, x0:x1], orig[y0:y1, x0:x1]))
        script["blocks"][1]["text"] = "Fixed by hand."  # Edit text gave it English
        _, layout = letter.letter_page("p1", script)
        expect("once it has English (Edit text), it is lettered like any other",
               [e["kind"] for e in layout].count("source-kept") == 0)
        script["blocks"][0]["text"] = ""
        script["blocks"][1]["text"] = ""
        _, size = letter.letter_page("p1", script, measure_only=True)
        canvas, layout = letter.letter_page("p1", script)
        expect("a page with no English at all: its original text everywhere, no size of its own",
               size is None and [e.get("why") for e in layout] == ["no English", "no English"]
               and np.array_equal(np.asarray(canvas.convert("RGB")), orig))
    print("keep source test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
