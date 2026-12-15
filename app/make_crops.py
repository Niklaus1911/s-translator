"""Merge both detectors' text boxes per page and cut OCR crops + a numbered contact sheet.

Usage: .venv/bin/python -I make_crops.py <page_stem> [...]
Reads out/detect/<stem>.json, writes out/crops/<stem>/NN.png, boxes.json and sheet.jpg
"""
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
PAGES = Path(os.environ.get("PAGES_DIR") or ROOT.parent / "samples" / "demo" / "full")
DET = OUT_ROOT / "detect"
OUT = OUT_ROOT / "crops"


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


PART_SHARE = 0.25  # of an ogkalu text box's glyph pixels: less than this in no box is not a part left unread


def unread_line(box, hits, held, sfx, glyph):
    """The line an ogkalu text box holds, when part of its text is in no box: a line of which Koharu boxed only
    one end (two sentences side by side in a subtitle strip: the box of the second one "covered" the whole line,
    and the first was never read, erased or translated). Along the box's length, a stretch beside the boxes that
    hit it (hits) is unread text when the glyph pixels in it that no box holds (held: every box so far; sfx:
    Koharu's sound effects) are at least PART_SHARE of the box's and run at least twice as far along it as across.
    Returns the box as long as it is and as thick as its glyphs (the detector pads it by half a line, and the
    letterer takes a block's character size from its area), or None. Measured in FINDINGS, "Two sentences in one
    subtitle strip"."""
    import numpy as np
    H, W = glyph.shape
    X0, Y0 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    X1, Y1 = min(W, int(round(box[2]))), min(H, int(round(box[3])))
    if X1 - X0 < 2 or Y1 - Y0 < 2:
        return None
    g = glyph[Y0:Y1, X0:X1]
    total = int(g.sum())
    if total < 40:
        return None

    def wider(b):  # a text box is tight: the glyph mask of its own text spills a little past it
        pad = max(2, min(12, int(0.25 * min(b[2] - b[0], b[3] - b[1]))))
        return int(b[0]) - pad, int(b[1]) - pad, int(b[2]) + pad, int(b[3]) + pad
    free = g.copy()
    for x0, y0, x1, y1 in [wider(b) for b in held] + [[int(v) for v in b] for b in sfx]:
        free[max(0, y0 - Y0):max(0, y1 - Y0), max(0, x0 - X0):max(0, x1 - X0)] = False
    k = 0 if X1 - X0 >= Y1 - Y0 else 1  # the box's length runs along x, or along y
    lo, hi = (X0, X1) if k == 0 else (Y0, Y1)
    taken = np.zeros(hi - lo, bool)
    for b in hits:
        wb = wider(b)
        taken[max(0, wb[k] - lo):max(0, wb[k + 2] - lo)] = True
    a = None
    for i, t in enumerate(list(taken) + [True]):
        if not t and a is None:
            a = i
        if t and a is not None:
            part = free[:, a:i] if k == 0 else free[a:i]
            if part.sum() >= PART_SHARE * total:
                ys, xs = np.nonzero(part)
                along, across = (xs, ys) if k == 0 else (ys, xs)
                if np.ptp(along) + 1 >= 2 * (np.ptp(across) + 1):
                    rows = np.nonzero(g.any(1 - k))[0]  # across the line: where the box has glyphs at all
                    c0, c1 = max(0, int(rows.min()) - 3), int(rows.max()) + 4
                    return ([X0, min(Y0 + c0, Y1), X1, min(Y0 + c1, Y1)] if k == 0 else
                            [min(X0 + c0, X1), Y0, min(X0 + c1, X1), Y1])
            a = None
    return None


def stop_at_neighbours(old, grown, existing, overlaps):
    """Keep the original box and as much of the extension as fits between separate readings."""
    clipped = list(grown)
    for other in existing:
        if inter(clipped, other) <= inter(old, other) or overlaps(old, other):
            continue
        choices = []
        for lo, hi in ((0, 2), (1, 3)):
            candidate = list(clipped)
            if old[hi] <= other[lo]:
                candidate[hi] = other[lo]
            elif other[hi] <= old[lo]:
                candidate[lo] = other[hi]
            else:
                continue
            choices.append(candidate)
        if not choices:  # Existing partial intersection: there is no clean cut that keeps the original box.
            return old
        # A diagonal neighbour admits two cuts. Discard the smaller part of the extension.
        clipped = max(choices, key=area)
    return clipped


def merged_boxes(det, union=False, glyph=None):
    """union=False: koharu boxes plus ogkalu boxes nobody covers (used for OCR crops).
    union=True: grow overlapping boxes to their union (for erasing), without growing into
    a separate reading. A box that only caught part of the text (e.g. the ッ of フッ) grows to the full extent.
    glyph: the page's glyph mask; with it, a covered ogkalu box with text that no box holds is the box
    (unread_line), in place of the boxes inside it."""
    def overlaps(a, b):
        return inter(a, b) / max(1, min(area(a), area(b))) >= 0.5

    kor = [x for x in det["koharu"] if x["cls"] == "text"]
    ogk = [x for x in det["ogkalu"] if x["cls"] in ("text_bubble", "text_free")]
    ono = [x["box"] for x in det["koharu"] if x["cls"] == "onomatopoeia"]
    boxes = [dict(box=list(x["box"]), src="koharu") for x in kor]
    for x in ogk:
        hits = [b for b in boxes if overlaps(x["box"], b["box"])]
        if not hits:
            boxes.append(dict(box=list(x["box"]), src="ogkalu"))
            continue
        if union:
            existing = [b["box"] for b in boxes]
            for b in hits:
                # only grow a box to a similar-sized partner: one big ogkalu box over a whole column of text
                # must not inflate every line box to the full column (that erased the drawings in it)
                if area(x["box"]) > 2.5 * area(b["box"]):
                    continue
                old = b["box"]
                grown = [min(old[0], x["box"][0]), min(old[1], x["box"][1]),
                         max(old[2], x["box"][2]), max(old[3], x["box"][3])]
                # Clip an extension at a separate reading, rather than dropping its punctuation
                # solely because the second detector crossed the neighbour's box.
                clipped = stop_at_neighbours(old, grown, existing, overlaps)
                if clipped == old:
                    continue
                b["box"] = clipped
                b["src"] = "union"
        line = glyph is not None and unread_line(x["box"], [b["box"] for b in hits], [b["box"] for b in boxes],
                                                 ono, glyph)
        if line:
            # Read, erase and translate the whole line: splitting it beside the piece risks giving two
            # halves of a sentence separate translations, or asking for the end before the beginning.
            inside = [b for b in hits if inter(x["box"], b["box"]) >= 0.85 * area(b["box"])]
            boxes = [b for b in boxes if not any(b is h for h in inside)]
            boxes.append(dict(box=line, src="ogkalu-line"))
    uniq = []
    for b in boxes:  # drop exact duplicates created by merging
        if not any(all(abs(p - q) < 2 for p, q in zip(b["box"], u["box"])) for u in uniq):
            uniq.append(b)
    return uniq


def glyph_mask(stem):
    """The page's glyph mask (detect.py), or None when there is none."""
    import numpy as np
    f = DET / f"{stem}.glyphs.png"
    return np.asarray(Image.open(f)) > 0 if f.exists() else None


def main(stems):
    for stem in stems:
        boxes = crop_page(stem)
        print(stem, len(boxes), "crops", {s: sum(b["src"] == s for b in boxes) for s in ("koharu", "ogkalu")})


def crop_page(stem, sheet=True):
    """Crop every text box of one page into out/crops/<stem>/NN.png plus boxes.json; sheet: also a contact
    sheet for looking at. Returns the boxes."""
    det = json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))
    page = Image.open(PAGES / det["page"]).convert("RGB")
    detected = merged_boxes(det, glyph=glyph_mask(stem))
    detected.sort(key=lambda b: (round(b["box"][1] / 200), -b["box"][0]))  # rough top-to-bottom, right-to-left
    d = OUT / stem
    d.mkdir(parents=True, exist_ok=True)
    cells, boxes = [], []
    for i, b in enumerate(detected):
        # Clip *after* numbering: even a box wholly outside the page has a slot in old
        # scripts and skip.json. The visible box is what the eraser could have kept.
        x0, y0, x1, y1 = b["box"]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(page.width, x1), min(page.height, y1)
        if round(x1) <= round(x0) or round(y1) <= round(y0):
            continue
        b["box"] = [x0, y0, x1, y1]
        pad = max(4, int(0.04 * max(x1 - x0, y1 - y0)))
        crop = page.crop((max(0, int(x0) - pad), max(0, int(y0) - pad),
                          min(page.width, int(x1) + pad), min(page.height, int(y1) + pad)))
        name = f"{i:02d}.png"
        crop.save(d / name)
        b["file"] = name
        boxes.append(b)
        cells.append((name, crop))
    (d / "boxes.json").write_text(json.dumps(boxes, indent=1), encoding="utf-8")
    if not sheet:
        return boxes
    W, H, cols = 260, 300, 8
    rows = (len(cells) + cols - 1) // cols
    contact = Image.new("RGB", (cols * W, max(1, rows) * (H + 18)), "white")
    dr = ImageDraw.Draw(contact)
    for i, (n, c) in enumerate(cells):
        c = c.copy()
        c.thumbnail((W - 8, H - 8))
        x, y = (i % cols) * W, (i // cols) * (H + 18)
        contact.paste(c, (x + 4, y + 4))
        dr.text((x + 4, y + H + 2), n, fill="red")
    contact.save(d / "sheet.jpg", quality=90)
    return boxes


if __name__ == "__main__":
    main(sys.argv[1:])
