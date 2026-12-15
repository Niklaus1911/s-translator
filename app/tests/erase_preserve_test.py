"""Erasing one line must not damage the next, even when its safety margin reaches a crop explicitly
left alone. CPU, synthetic pages and fake inpainting. Run from app/:
  .venv/bin/python -I tests/erase_preserve_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import erase  # noqa: E402

BOX = [64, 50, 100, 98]
KEEP = [98, 55, 120, 93]  # 2 px overlap the actual text, not just its safety margin
TEXT = np.zeros((160, 240), bool)
TEXT[56:92, 75:82] = TEXT[56:92, 93:100] = True
LOGO = np.zeros_like(TEXT)
LOGO[60:85, 103:108] = LOGO[60:85, 113:118] = True


def neighbours():
    paper = np.full((*TEXT.shape, 3), 255, np.uint8)
    art = np.random.default_rng(42).integers(65, 195, paper.shape, dtype=np.uint8)
    for src, method in ((paper, "flat"), (art, "lama")):
        src[TEXT | LOGO] = 10
        for flag, keep_method in (("sfx", "keep-sfx"), ("latin", "skip-english")):
            boxes = [{"box_i": BOX}, {"box_i": KEEP, flag: True}]
            for order in (boxes, boxes[::-1]):
                calls = []

                def solid(img, m):
                    calls.append(m)
                    return np.full_like(img, 250)

                out, mask, log = erase.ours(src, order, TEXT | LOGO, [], solid)
                assert {r["method"] for r in log} == {method, keep_method}
                if method == "lama":
                    assert len(calls) == 1 and calls[0][LOGO].all()  # still hidden from LaMa
                assert (out[TEXT] >= 250).all() and mask[TEXT].all()
                assert np.array_equal(out[LOGO], src[LOGO]) and not mask[LOGO].any()
        print(f"  ok   {method}: sound and English kept in both orders; overlap with the erased line stays erased")


def skipped():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        erase.OUT_ROOT, erase.DET, erase.PAGES, erase.OUT = tmp, tmp / "detect", tmp / "pages", tmp / "erase"
        crops = tmp / "crops/p"
        for folder in (erase.DET, erase.PAGES, crops):
            folder.mkdir(parents=True)
        page = np.random.default_rng(42).integers(65, 195, (*TEXT.shape, 3), dtype=np.uint8)
        page[TEXT | LOGO] = 10
        Image.fromarray(page).save(erase.PAGES / "p.png")
        regions = [BOX, [102.7, 55, 108.1, 93], [112.8, 55, 118, 93]]
        det = {"page": "p.png", "koharu": [{"cls": "text", "box": b} for b in regions], "ogkalu": []}
        (erase.DET / "p.json").write_text(json.dumps(det))
        Image.fromarray((TEXT | LOGO).astype(np.uint8) * 255).save(erase.DET / "p.glyphs.png")
        np.savez(erase.DET / "p.masks.npz")
        (crops / "boxes.json").write_text(json.dumps([{"file": str(i), "box": b} for i, b in enumerate(regions)]))
        (crops / "skip.json").write_text(json.dumps(["1"]))
        (crops / "ocr_routed.json").write_text(json.dumps({"0": {"lang": "zh", "text": "你好世界"},
                                                           "2": {"lang": "zh", "text": "", "not_text": True}}))

        def solid(img, m):
            assert m[LOGO].all()  # both skipped crops fall within the model's margin
            return np.full_like(img, 255)

        erase.erase_page("p", solid, "lama", None, None, None)
        out = np.asarray(Image.open(erase.OUT / "p.ours.png"))
        mask = np.asarray(Image.open(erase.OUT / "p.ours_mask.png")) > 0
        assert (out[TEXT] == 255).all() and mask[TEXT].all()
        assert (out[LOGO] == 10).all() and not mask[LOGO].any()

        # A tiny false detection *inside* the dialogue was rejected. Its own box stays out, but
        # the matching valid line must still be erased, with only the line's reading in the log.
        tiny = [73, 58, 84, 70]
        det["koharu"] = [{"cls": "text", "box": b} for b in (BOX, tiny)]
        (erase.DET / "p.json").write_text(json.dumps(det))
        page[:] = 255
        page[TEXT] = 10
        Image.fromarray(page).save(erase.PAGES / "p.png")
        Image.fromarray(TEXT.astype(np.uint8) * 255).save(erase.DET / "p.glyphs.png")
        (crops / "boxes.json").write_text(json.dumps([{"file": "0", "box": BOX}, {"file": "1", "box": tiny}]))
        (crops / "skip.json").write_text("[]")
        (crops / "ocr_routed.json").write_text(json.dumps({"0": {"lang": "zh", "text": "你好世界"},
                                                           "1": {"lang": "ja", "text": "ロ", "not_text": True}}))
        erase.erase_page("p", None, "lama", None, None, None)
        log = json.loads((erase.OUT / "p.regions.json").read_text())
        assert [(r["box"], r["ocr"]) for r in log] == [(BOX, "你好世界")]
        assert (np.asarray(Image.open(erase.OUT / "p.ours.png")) == 255).all()
        # With no stronger valid match even a box grown by the second detector must stay out.
        assert erase.skipped_region(BOX, [[70, 55, 90, 90]], [])
        assert erase.skipped_region(BOX, [BOX], [BOX])
        assert not erase.skipped_region(BOX, [tiny], [BOX])
    print("  ok   skip.json and OCR not_text both protect nearby drawings in the saved page and mask")
    print("  ok   a rejected sub-box does not suppress its dialogue or contribute to the reading")


def punctuation():
    # A dot the glyph mask missed, a line starting one white pixel away and continuing well
    # beyond the search area, and a dot-sized coloured detail. Only the black dot should go.
    page = np.full((*TEXT.shape, 3), 255, np.uint8)
    dot = np.zeros_like(TEXT)
    dot[71:74, 115:117] = True
    page[TEXT | dot] = 10
    page[67:80, 118:166] = 10
    page[85:88, 115:117] = (220, 30, 30)
    expected = page.copy()
    expected[TEXT | dot] = 255
    bubble = np.zeros_like(TEXT)
    bubble[8:-8, 8:-8] = True
    for regions, bubbles in (([{"box_i": BOX}], [bubble]),
                             ([{"box_i": BOX, "hint": [8, 8, 232, 152]}], [])):
        out, mask, log = erase.ours(page, regions, TEXT, bubbles, None)
        assert log[0]["method"] == "flat" and mask[dot].all()
        assert not mask[67:80, 118:166].any() and np.array_equal(out, expected)
    print("  ok   both balloon paths erase missed punctuation, not the nearby drawing or coloured detail")


if __name__ == "__main__":
    neighbours()
    skipped()
    punctuation()
    print("all passed")
