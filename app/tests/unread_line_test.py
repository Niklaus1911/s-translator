"""Text in a covered box that nobody reads: a line of which the first detector boxed only one end (two sentences
side by side in a subtitle strip) while the second detector boxed the whole line. The whole-line box counted as
covered, so the other sentence was never read, erased or translated, and the English of the one that was read was
set on top of it. make_crops.merged_boxes now takes the whole line's box in place of the piece (unread_line).
Synthetic boxes and glyph masks, no GPU and no model. Run from app/:
  .venv/bin/python -I tests/unread_line_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import make_crops  # noqa: E402
from make_crops import merged_boxes  # noqa: E402

fails = []
W, H = 1280, 675
LINE = [201, 617, 1078, 666]   # the second detector's box: the whole line, padded
RIGHT = [867, 630, 1063, 655]  # the first detector's: the sentence at the right end
LEFT = [216, 630, 748, 656]    # where the other sentence's letters are
WHOLE = [201, 629, 1078, 657]  # the line: as long as the second detector's box, as thick as its letters


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def letters(*boxes):
    """A glyph mask with a row of letters (20 px wide, every 26 px) in each box."""
    g = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        for k in range((x1 - x0) // 26):
            g[y0 + 2:y1 - 2, x0 + 3 + 26 * k:x0 + 23 + 26 * k] = True
    return g


def det(texts, line=LINE, sfx=()):
    return {"page": "p.png", "size": [W, H],
            "koharu": [{"cls": "text", "score": 0.27, "box": list(b)} for b in texts]
            + [{"cls": "onomatopoeia", "score": 0.24, "box": list(b)} for b in sfx],
            "ogkalu": [{"cls": "text_free", "score": 0.85, "box": list(line)}]}


def got(d, **kw):
    return [(b["src"], b["box"]) for b in merged_boxes(d, **kw)]


def main():
    g = letters(LEFT, RIGHT)
    d = det([RIGHT])
    piece = [("koharu", RIGHT)]

    # the page that showed it: one sentence boxed, the whole line "covered"
    expect("without the glyph mask the boxes are what they were: the boxed sentence alone",
           got(d) == piece and got(d, union=True) == piece)
    for union, what in ((False, "to read"), (True, "to erase")):
        expect(f"{what}: the whole line, in place of the piece", got(d, union=union, glyph=g) == [("ogkalu-line", WHOLE)])

    # nothing to change
    for name, dd, gg in (
            ("both sentences boxed", det([RIGHT, LEFT]), g),
            ("the other letters are a sound effect of the first detector's", det([RIGHT], sfx=[[200, 600, 760, 670]]), g),
            ("two letters beside a box that holds the rest of the line (under a quarter of it)",
             det([[400, 630, 1063, 655]]), letters([340, 630, 392, 656], [400, 630, 1063, 655])),
            ("no letters outside the box", d, letters(RIGHT))):
        expect(f"{name}: the boxes stay as they are",
               got(dd, glyph=gg) == got(dd) and got(dd, union=True, glyph=gg) == got(dd, union=True))

    # a box about the size of the line's: to erase it grew to the line's box already; to read, the line's box now
    big = [500, 622, 1063, 662]
    g2 = letters(LEFT[:2] + [476, 656], [510, 630, 1063, 656])
    expect("a box about the line's size with a part unread: the whole line to read, the grown box to erase",
           got(det([big]), glyph=g2) == [("ogkalu-line", WHOLE)] and got(det([big]), union=True, glyph=g2) == [("union", LINE)])

    # a box that reaches out of the line's (text above it too) is not a piece of the line: it stays
    tall = [867, 600, 1063, 660]
    expect("a box that reaches out of the line's stays, beside the whole line",
           got(det([tall]), glyph=g) == [("koharu", tall), ("ogkalu-line", WHOLE)])

    # a column of text (the line runs down the page): the same along y
    def turned(b):
        return [b[1], b[0], b[3], b[2]]
    dv = det([turned(RIGHT)], line=turned(LINE))
    dv["size"] = [H, W]
    expect("a column of which the lower end is boxed: the whole column",
           got(dv, glyph=np.ascontiguousarray(g.T)) == [("ogkalu-line", turned(WHOLE))] and got(dv) == [("koharu", turned(RIGHT))])

    # crop_page: one crop, the whole line
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_crops.DET, make_crops.OUT, make_crops.PAGES = tmp / "detect", tmp / "crops", tmp / "pages"
        for f in ("detect", "pages"):
            (tmp / f).mkdir()
        img = np.zeros((H, W, 3), np.uint8)
        img[g] = 255
        Image.fromarray(img).save(tmp / "pages/p.png")
        (tmp / "detect/p.json").write_text(json.dumps(d))
        Image.fromarray((g * 255).astype(np.uint8)).save(tmp / "detect/p.glyphs.png")
        boxes = make_crops.crop_page("p", sheet=False)
        listed = json.loads((tmp / "crops/p/boxes.json").read_text())
        expect("crop_page: one crop, listed with its file", len(boxes) == 1 and listed[0]["box"] == WHOLE
               and (tmp / "crops/p" / listed[0]["file"]).exists())
        crop = np.asarray(Image.open(tmp / "crops/p" / listed[0]["file"]).convert("L"))
        expect("...and it shows both sentences whole", int((crop > 128).sum()) == int(g.sum()))
        (tmp / "detect/p.glyphs.png").unlink()
        old = make_crops.crop_page("p", sheet=False)
        expect("crop_page without a glyph mask: the piece, as before", [b["box"] for b in old] == [RIGHT])
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
