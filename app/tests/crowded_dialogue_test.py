"""A long line in an oval at a fixed chapter size. More readable without clipping, rewriting
or calling the translator. From app/: .venv/bin/python -I tests/crowded_dialogue_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import group  # noqa: E402
import letter  # noqa: E402

W, H = 540, 330
BOX = [180, 142, 360, 188]
TEXT = "Please leave the door open, my friend."


def page(tmp, art=False):
    y, x = np.ogrid[:H, :W]
    balloon = ((y - 165) / 73) ** 2 + ((x - 270) / 204) ** 2 <= 1
    glyph = np.zeros((H, W), bool)
    for left in range(183, 348, 18):
        glyph[145:185, left:left + 12] = True
    erased = np.full((H, W, 3), 255, np.uint8)
    if art:
        erased[:, 269:271] = 46
    orig = erased.copy()
    orig[glyph] = 20
    Image.fromarray(orig).save(tmp / "pages/p.png")
    Image.fromarray(erased).save(tmp / "erase/p.ours.png")
    Image.fromarray(glyph).save(tmp / "detect/p.glyphs.png")
    np.savez(tmp / "detect/p.masks.npz", bubble=balloon)
    det = [{"cls": "text", "box": BOX, "score": 0.9},
           {"cls": "bubble", "box": [66, 92, 474, 238], "score": 0.9, "mask_id": "bubble"}]
    (tmp / "detect/p.json").write_text(json.dumps({"page": "p.png", "size": [W, H], "koharu": det, "ogkalu": []}))
    (tmp / "crops/p/boxes.json").write_text(json.dumps([{"file": "00.png", "box": BOX}]))
    (tmp / "crops/p/ocr_routed.json").write_text(json.dumps({"00.png": {"lang": "ja", "text": "おはようございます"}}))
    return erased, balloon


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("detect", "erase", "pages", "crops/p"):
            (tmp / d).mkdir(parents=True)
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES = tmp / "erase", tmp / "pages"
        erased, balloon = page(tmp)
        script = {"lang": "en", "blocks": [{"files": ["00.png"], "text": TEXT}]}
        measured = {}
        letter.letter_page("p", script, measured=measured, measure_only=True)
        normal, = measured.values()
        _, (ordinary,) = letter.letter_page("p", script, page_size_override=36, measured=measured)
        assert ordinary["size"] == normal and not ordinary["tight"]

        out, (e,) = letter.letter_page("p", script, page_size_override=48, measured=measured)
        assert e["kind"] == "bubble" and not e["outline"] and not e["crossing"]
        assert normal < 36 <= e["size"] and not e["tight"] and list(measured.values()) == [normal]
        assert " ".join(e["lines"]) == TEXT.upper()
        ink = (np.asarray(out) != erased).any(2)
        assert ink.any() and not ink[~letter.erode(balloon, 10)].any()
        gaps = np.diff(np.flatnonzero(ink.any(1))) - 1
        gaps = gaps[gaps > 0]
        assert len(gaps) == 2 and min(gaps) >= 3
        print(f"  {normal} -> {e['size']} px; blank rows between lines: {gaps.tolist()}")

        page(tmp, art=True)  # the proposed placement crosses art and needs an outline; keep the normal fit
        _, (over_art,) = letter.letter_page("p", script, page_size_override=48)
        assert over_art["size"] == normal and over_art["tight"] and over_art["outline"]
    print("crowded dialogue test: all passed")


if __name__ == "__main__":
    main()
