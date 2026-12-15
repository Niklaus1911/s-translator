"""Erasing one line must not damage the next, even when its safety margin reaches a crop explicitly
left alone. CPU, synthetic pages and fake inpainting. Run from app/:
  .venv/bin/python -I tests/erase_preserve_test.py
"""
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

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


@contextmanager
def page_job():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        crops = tmp / "crops/p"
        with patch.multiple(erase, OUT_ROOT=tmp, DET=tmp / "detect", PAGES=tmp / "pages", OUT=tmp / "erase"):
            for folder in (erase.DET, erase.PAGES, crops):
                folder.mkdir(parents=True)
            yield crops


def skipped():
    with page_job() as crops:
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

        # An explicit manual selection still wins where its bounding box overlaps the read line;
        # the automatic not_text fallback below must not veto an otherwise valid reading.
        adjacent = [92, 54, 118, 94]
        det["koharu"] = [{"cls": "text", "box": b} for b in (BOX, adjacent)]
        (erase.DET / "p.json").write_text(json.dumps(det))
        (crops / "boxes.json").write_text(json.dumps([{"file": "0", "box": BOX}, {"file": "1", "box": adjacent}]))
        (crops / "ocr_routed.json").write_text(json.dumps({"0": {"lang": "zh", "text": "你好世界"},
                                                           "1": {"lang": "en", "text": "OFF"}}))
        page = np.full((*TEXT.shape, 3), 255, np.uint8)
        page[TEXT | LOGO] = 10
        Image.fromarray(page).save(erase.PAGES / "p.png")
        erase.erase_page("p", None, "lama", None, None, None)
        out = np.asarray(Image.open(erase.OUT / "p.ours.png"))
        mask = np.asarray(Image.open(erase.OUT / "p.ours_mask.png")) > 0
        win = np.s_[54:94, 92:118]
        assert np.array_equal(page[win], out[win]) and not mask[win].any()
        assert (out[56:92, 75:82] == 255).all() and mask[56:92, 75:82].all()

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
    print("  ok   a manual selection wins inside an overlapping read box")
    print("  ok   an automatically rejected sub-box does not suppress its dialogue or contribute to the reading")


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


def distinct_readings():
    # A wide ogkalu detection hits both the small logo and a nearby line. Only the
    # line can grow to the full box under the 2.5x rule. Growing it would erase
    # OFF without translating it, or mistake the whole line for a sound effect.
    logo, line = [36, 69, 101, 99], [111, 69, 241, 99]
    page = np.full((160, 280, 3), 255, np.uint8)
    left = np.zeros(page.shape[:2], bool)
    right = np.zeros_like(left)
    left[72:96, 40:48] = left[72:96, 97:101] = True
    right[72:96, 111:117] = right[72:96, 202:215] = True
    page[left | right] = 10
    with page_job() as crops:
        Image.fromarray(page).save(erase.PAGES / "p.png")
        Image.fromarray((left | right).astype(np.uint8) * 255).save(erase.DET / "p.glyphs.png")
        np.savez(erase.DET / "p.masks.npz")
        boxes = [{"file": "a", "box": logo}, {"file": "b", "box": line}]
        (crops / "boxes.json").write_text(json.dumps(boxes))
        for order in ((logo, line), (line, logo)):
            det = {"page": "p.png", "koharu": [{"cls": "text", "box": b} for b in order]}
            for x0 in (36, 75):  # includes less than half of the logo in the second case
                det["ogkalu"] = [{"cls": "text_free", "box": [x0, 69, 241, 99]}]
                (erase.DET / "p.json").write_text(json.dumps(det))
                for mode in ("latin", "sfx", "manual", "not_text"):
                    a = {"lang": "en", "text": "OFF"} if mode == "latin" else {"lang": "ja", "text": "ドドド"}
                    if mode == "not_text":
                        a["not_text"] = True
                    (crops / "skip.json").write_text(json.dumps(["a"] if mode == "manual" else []))
                    routed = {"a": a, "b": {"lang": "zh", "text": "你好世界"}}
                    (crops / "ocr_routed.json").write_text(json.dumps(routed))
                    erase.erase_page("p", None, "lama", None, None, None)
                    out = np.asarray(Image.open(erase.OUT / "p.ours.png"))
                    mask = np.asarray(Image.open(erase.OUT / "p.ours_mask.png")) > 0
                    log = json.loads((erase.OUT / "p.regions.json").read_text())
                    assert (out[left] == 10).all() and not mask[left].any()
                    assert (out[right] == 255).all() and mask[right].all()
                    assert [(r["box"], r["ocr"]) for r in log if r["method"] == "flat"] == [
                        ([logo[2], *line[1:]], "你好世界")]
    # The same reading boxed twice can still grow into a neighbouring missed letter.
    nested = {"koharu": [{"cls": "text", "box": b} for b in (line, [112, 70, 236, 98])],
              "ogkalu": [{"cls": "text_free", "box": [93, 69, 241, 99]}]}
    assert erase.merged_boxes(nested, union=True) == [{"src": "union", "box": [93, 69, 241, 99]}]
    print("  ok   separate readings survive broad and partial unions in either order; duplicates still merge")


def close_readings():
    # The second detector picked up trailing punctuation 16 px beyond the first
    # crop. Fractional and larger box intersections must neither drop it nor reassign a logo.
    line, logo = [28, 49, 146, 78], [175, 49, 295, 78]
    glyph = np.zeros((160, 310), bool)
    glyph[52:75, 35:145:10] = True
    glyph[52:68, 162:168] = glyph[71:75, 162:168] = True
    glyph[52:75, 176:185] = glyph[52:75, 193:202] = True
    page = np.where(glyph[:, :, None], 10, 255).astype(np.uint8).repeat(3, 2)
    from make_crops import area, inter
    for vertical in (False, True):
        # The same boxes and ink on the other axis exercise vertical lettering.
        def orient(b):
            return [b[1], b[0], b[3], b[2]] if vertical else b
        src, ink = (page.transpose(1, 0, 2).copy(), glyph.T.copy()) if vertical else (page, glyph)
        owned = orient(logo)
        for stop in (175, 175.01, 176, 177, 178, 185, 202, 240):
            for order in ((line, logo), (logo, line)):
                det = {"koharu": [{"cls": "text", "box": orient(b)} for b in order],
                       "ogkalu": [{"cls": "text_free", "box": orient([28, 49, stop, 78])}]}
                regions = erase.merged_boxes(det, union=True, glyph=ink)
                for r in regions:
                    r["box_i"] = list(map(round, r["box"]))
                    r["latin"] = inter(r["box"], owned) >= 0.5 * area(owned)
                out, mask, _ = erase.ours(src, regions, ink, [], None)
                if vertical:
                    out, mask = out.transpose(1, 0, 2), mask.T
                assert (out[:, :175] == 255).all() and mask[glyph & (np.arange(310) < 175)].all(), (stop, order)
                assert np.array_equal(page[:, 175:], out[:, 175:]) and not mask[49:78, 175:295].any(), (stop, order)
    print("  ok   clipping at a neighbour erases a missed mark without touching the next reading")


def no_ink():
    # OCR can return a confident-looking reading of an entirely blank area.
    # Otsu should still recover a real mark with an empty segmenter mask.
    empty = np.zeros_like(TEXT)
    for level in (0, 20, 127, 245, 255):
        src = np.full((*TEXT.shape, 3), level, np.uint8)
        region = [{"box_i": BOX, "ocr": "字"}]
        out, mask, log = erase.ours(src, region, empty, [], None)
        assert log[0]["method"] == "keep-no-ink" and not mask.any() and np.array_equal(out, src)
        src[TEXT] = 0 if level >= 128 else 255
        out, mask, log = erase.ours(src, region, empty, [], None)
        assert log[0]["method"] == "flat" and mask[TEXT].all() and (out[TEXT] == level).all()
    art = np.random.default_rng(2).integers(60, 185, src.shape, dtype=np.uint8)
    art[50:98, 64:100] = 120
    out, mask, log = erase.ours(art, region, empty, [], None)
    assert log[0]["method"] == "keep-no-ink" and not mask.any() and np.array_equal(out, art)
    print("  ok   no ghost lettering or empty inpainting calls; Otsu still recovers actual letters")

    # Only the padding sees the next label. Even a small dot there can look like punctuation.
    label = [110, 40, 156, 70]
    reading = {"box_i": [30, 40, 108, 70], "ocr": "回来"}
    for width in (1, 3):
        glyph = np.zeros_like(TEXT)
        glyph[45:65, 112:112 + width] = glyph[45:65, 123:126] = True
        for kind in ("latin", "sfx", "skipped", "protected"):
            boxes = [reading]
            kwargs = {}
            if kind in ("latin", "sfx"):
                boxes.append({"box_i": label, kind: True})
            else:
                kwargs[kind] = [label]
            for order in (boxes, boxes[::-1]):
                src = np.full((*TEXT.shape, 3), 255, np.uint8)
                src[glyph] = 0
                out, mask, log = erase.ours(src, order, glyph, [], None, **kwargs)
                assert log[order.index(reading)]["method"] == "keep-no-ink", (kind, log)
                assert not mask.any() and np.array_equal(out, src)
                src[45:65, 50:55] = 0  # a real letter missed by the segmenter
                out, mask, log = erase.ours(src, order, glyph, [], None, **kwargs)
                assert log[order.index(reading)]["method"] == "flat" and mask[45:65, 50:55].all()
                assert (out[45:65, 50:55] == 255).all() and (out[glyph] == 0).all()


def gradient_sound():
    page = np.broadcast_to(np.arange(240, dtype=np.uint8)[None, :, None], (*TEXT.shape, 3)).copy()
    page[TEXT] = 255
    _, mask, log = erase.ours(page, [{"box_i": BOX}], TEXT, [], None)
    assert log[0]["method"] == "gradient" and mask[TEXT].all()
    out, mask, log = erase.ours(page, [{"box_i": BOX, "sfx": True}], TEXT, [], None)
    assert log[0]["method"] == "keep-sfx" and not mask.any() and np.array_equal(page, out)
    print("  ok   non-balloon sound effects survive gradients just like flat paper and busy artwork")


def clipped_edges():
    # A detector can centre a valid partial word at x == width or y == height.
    # A negative crop index mustn't wrap; a balloon lookup mustn't go off-page.
    with page_job() as crops:
        (crops / "ocr_routed.json").write_text(json.dumps({"a": {"lang": "zh", "text": "你好世界"}}))
        np.savez(erase.DET / "p.masks.npz", bubble=np.ones((180, 180), np.uint8))
        for raw, clipped in (([155.57, 48, 203.95, 80], [156, 48, 180, 80]),
                             ([48, 155.57, 80, 203.95], [48, 156, 80, 180]),
                             ([-26, 48, 24.1, 80], [0, 48, 24, 80])):
            text = np.zeros((180, 180), bool)
            x0, y0, x1, y1 = clipped
            text[y0 + 3:y1 - 3, x0 + 6:x0 + 10] = True
            page = np.full((180, 180, 3), 255, np.uint8)
            page[text] = 0
            Image.fromarray(page).save(erase.PAGES / "p.png")
            Image.fromarray(text.astype(np.uint8) * 255).save(erase.DET / "p.glyphs.png")
            det = {"page": "p.png", "ogkalu": [],
                   "koharu": [{"cls": "text", "box": raw}, {"cls": "text", "box": [190, 0, 220, 20]},
                              {"cls": "bubble", "box": [0, 0, 180, 180], "mask_id": "bubble"}]}
            (erase.DET / "p.json").write_text(json.dumps(det))
            (crops / "boxes.json").write_text(json.dumps([{"file": "a", "box": clipped}]))
            erase.erase_page("p", None, "lama", None, None, None)
            log = json.loads((erase.OUT / "p.regions.json").read_text())
            assert [r["box"] for r in log] == [clipped] and log[0]["in_bubble"]
            assert (np.asarray(Image.open(erase.OUT / "p.ours.png")) == 255).all()
    print("  ok   clip the visible part of a word before balloon lookup, ignore boxes wholly off-page")


if __name__ == "__main__":
    neighbours()
    skipped()
    punctuation()
    distinct_readings()
    close_readings()
    no_ink()
    gradient_sound()
    clipped_edges()
    print("all passed")
