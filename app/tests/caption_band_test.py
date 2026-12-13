"""Text in a band of one flat colour (a black subtitle strip under the picture, a caption box): the English is set
in the band, around where the text was. The band's colour often runs on into the artwork (a dark picture above a
black strip); the letterer took all of it for the text's area, so the lines were centred up in the picture, or
nothing fitted and the original text was put back ("No English fitted this balloon"). Other text still on the page
(a second sentence in the strip that was never read, a line under it) is not part of the band: the English was
centred in the strip, on top of it. Synthetic pages, no GPU and no model. Run from app/:
  .venv/bin/python -I tests/caption_band_test.py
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
W, H, TOP, STRIP = 1280, 675, 65, 611  # a picture between a black bar and a black subtitle strip
LONG = "The ferry leaves at dawn? Then we have one night, and not a single hour of it to waste here."


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def page(tmp, stem, box, dark=0, line_at=None, patch=False, other=None, strip=STRIP):
    """One page into the job folder tmp: grey artwork, the strip, the text box's glyphs. dark: the side of a black
    square in the picture (hair, a shadow) joined to the strip by a black neck; line_at: a 1 px light line in the
    strip at that column; patch: a patch the eraser left at the text's left end; other: the box of text that no
    block holds, so it is still on the erased page; strip: where the strip starts."""
    yy, xx = np.mgrid[0:H, 0:W]
    art = (120 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0)).astype(np.uint8)  # not flat, never black
    img = np.stack([art, art, art], 2)
    img[:TOP] = 0
    img[strip:] = 0
    if dark:
        img[280:280 + dark, 655 - dark // 2:655 + dark // 2] = 0
        img[280 + dark:STRIP, 600:710] = 0
    if line_at:
        img[STRIP + 14:H - 14, line_at] = 200
    x0, y0, x1, y1 = box
    glyph = np.zeros((H, W), bool)
    for k in range((x1 - x0) // 26):
        glyph[y0 + 2:y1 - 2, x0 + 3 + 26 * k:x0 + 23 + 26 * k] = True
    orig = img.copy()
    orig[glyph] = 255
    erased = img.copy()
    if patch:
        erased[y0:y1, x0 - 3:x0 + 22] = 70
    if other:
        ox0, oy0, ox1, oy1 = other
        for k in range((ox1 - ox0) // 26):
            glyph[oy0 + 2:oy1 - 2, ox0 + 3 + 26 * k:ox0 + 23 + 26 * k] = True
        orig[glyph] = 255
        erased[oy0:oy1, ox0:ox1][glyph[oy0:oy1, ox0:ox1]] = 255
    for d in ("detect", "erase", f"crops/{stem}", "pages", "letter"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    Image.fromarray(orig).save(tmp / f"pages/{stem}.png")
    Image.fromarray(erased).save(tmp / f"erase/{stem}.ours.png")
    Image.fromarray((glyph * 255).astype(np.uint8)).save(tmp / f"detect/{stem}.glyphs.png")
    np.savez(tmp / f"detect/{stem}.masks.npz")
    (tmp / f"detect/{stem}.json").write_text(json.dumps({"page": f"{stem}.png", "size": [W, H], "koharu": [
        {"cls": "panel", "box": [0, TOP, W - 3, strip], "score": 0.9}, {"cls": "text", "box": box, "score": 0.9}],
        "ogkalu": [{"cls": "text_free", "box": [box[0] - 10, box[1] - 8, box[2] + 10, box[3] + 6], "score": 0.9}]}))
    (tmp / f"crops/{stem}/boxes.json").write_text(json.dumps([{"file": "00.png", "box": box}]))
    (tmp / f"crops/{stem}/ocr_routed.json").write_text(json.dumps(
        {"00.png": {"lang": "zh", "text": "字" * ((x1 - x0) // 26)}}))
    return erased if other else img


def lettered(tmp, stem, text):
    canvas, layout = letter.letter_page(stem, {"lang": "en", "skipped": [], "blocks": [{"files": ["00.png"], "text": text}]})
    return np.asarray(canvas.convert("RGB")), layout[0]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
        box = [379, 630, 903, 656]

        def where(e):
            if not e.get("text_box"):
                return f"{e['kind']}: no English"
            x0, y0, x1, y1 = e["text_box"]
            return f"{e['kind']}, {e['size']} px (page {e['page_size']}), x {x0}-{x1}, y {y0}-{y1}"

        def in_strip(e):
            return e["kind"] == "free" and e["text_box"][1] >= STRIP and e["text_box"][3] <= H

        def centred(e, on=W / 2):
            return e["kind"] == "free" and abs((e["text_box"][0] + e["text_box"][2]) / 2 - on) <= 30

        # the strip on its own
        page(tmp, "clean", box)
        _, clean = lettered(tmp, "clean", LONG)
        print("     clean strip:", where(clean))
        expect("a strip on its own: the English is in the strip, centred, not small",
               in_strip(clean) and centred(clean) and clean["size"] >= 0.95 * clean["page_size"])

        # the strip's black runs on into the picture. With a smaller dark shape the lines' centre fell on the
        # neck between the two (nothing fits there: the original text was put back); with a larger one it fell
        # in the shape (the English was set up in the picture)
        for name, dark in (("a dark shape above it", 240), ("a larger one", 300)):
            img = page(tmp, f"dark{dark}", box, dark=dark)
            out, e = lettered(tmp, f"dark{dark}", LONG)
            print(f"     {name}:", where(e))
            expect(f"{name}: the English is lettered (the original text is not put back)", e["kind"] == "free")
            expect("...in the strip, exactly where it is without the dark shape",
                   (e["kind"], e["size"], e.get("text_box")) == ("free", clean["size"], clean["text_box"]))
            expect("...and nothing is drawn on the picture", bool((out[TOP:STRIP] == img[TOP:STRIP]).all()))

        # a line much longer than a third of the strip: two lines at the page's size, not one small line
        wide = [70, 630, 1210, 656]
        page(tmp, "wide", wide, dark=240)
        _, e = lettered(tmp, "wide", LONG + " Because I do not, and neither does anyone else in this whole town!")
        print("     a long line:", where(e))
        expect("a long line is set in the strip at the page's size", in_strip(e) and e["size"] >= 0.95 * e["page_size"])

        # marks in the strip: a 1 px line beside the text, a patch the eraser left at the text's end
        page(tmp, "marks", box, dark=240, line_at=930, patch=True)
        _, e = lettered(tmp, "marks", LONG)
        print("     a thin line and an eraser's patch beside the text:", where(e))
        expect("a thin line or a leftover patch beside the text does not push the English aside",
               in_strip(e) and centred(e))

        # a short text at the strip's right end keeps to the strip too
        short = [900, 630, 1056, 656]
        page(tmp, "short", short, dark=240)
        _, e = lettered(tmp, "short", "Not yet.")
        print("     a short line:", where(e))
        expect("a short line stays in the strip", in_strip(e))

        # text that is still on the page. A second sentence in the strip that no block holds (the detector boxed
        # only the one at the right end): the English was centred in the strip, on top of it
        right, left = [867, 630, 1063, 656], [216, 630, 800, 656]
        img = page(tmp, "two", right, dark=240, other=left)
        out, e = lettered(tmp, "two", "Ken: Wait, what?")
        print("     a sentence still on the page beside the text:", where(e))
        expect("a sentence still on the page beside the text: the English is in the strip, clear of it",
               in_strip(e) and e["text_box"][0] > left[2])
        expect("...and that sentence is as it was", bool((out[left[1]:left[3], left[0]:left[2]]
                                                         == img[left[1]:left[3], left[0]:left[2]]).all()))
        expect("...at the size it has with the strip to itself", e["size"] >= 0.95 * e["page_size"])
        # ...the same with the text to the left of it
        page(tmp, "two_l", [216, 630, 412, 656], dark=240, other=[480, 630, 1064, 656])
        _, e = lettered(tmp, "two_l", "Ken: Wait, what?")
        print("     ...the other way round:", where(e))
        expect("...the other way round: clear of it too", in_strip(e) and e["text_box"][2] < 480)
        # a line of text still on the page under the text, in a caption band two lines high: the English was
        # centred in the band, on that line
        top, under = [379, 540, 903, 566], [379, 590, 903, 616]
        img = page(tmp, "under", top, other=under, strip=520)
        out, e = lettered(tmp, "under", LONG)
        print("     a line still on the page under the text:", where(e))
        expect("a line still on the page under the text: the English is above it",
               e["kind"] == "free" and e["text_box"][1] >= 520 and e["text_box"][3] < under[1])
        expect("...and that line is as it was", bool((out[under[1]:under[3], under[0]:under[2]]
                                                     == img[under[1]:under[3], under[0]:under[2]]).all()))
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
