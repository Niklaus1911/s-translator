"""Names printed on a small card: the frame, clip and folded corner must survive lettering. The glyph mask
mistakes the bright frame for part of the name; it must not lend the new text its colour. Synthetic pages,
no GPU or models. Run from app/:
  .venv/bin/python -I tests/card_lettering_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import letter  # noqa: E402

W, H = 400, 540
BOX = [145, 148, 255, 192]
INK, FRAME, PAPER = (42, 75, 186), (28, 186, 212), (255, 253, 246)


def page(tmp, kind="card", ink=INK):
    p = Image.new("RGB", (W, H), (217, 240, 223))
    d = ImageDraw.Draw(p)
    if kind == "open":
        d.rectangle((0, 0, W, H), PAPER)
    elif kind == "oval":
        d.ellipse((145, 150, 254, 189), FRAME)
        d.ellipse((150, 155, 249, 184), PAPER)
    elif kind == "thin":
        d.rectangle((145, 150, 254, 189), FRAME)
        d.rectangle((150, 158, 249, 179), PAPER)
    else:
        d.rectangle((145, 150, 254, 189), FRAME)
        d.rectangle((150, 155, 249, 184), PAPER)
        d.polygon([(240, 184), (249, 175), (249, 184)], FRAME)
        d.arc((155, 147, 162, 162), 0, 330, (74, 81, 102), 2)
    erased = np.asarray(p)
    face = (erased == PAPER).all(2)
    d.line([(184, 164), (184, 177), (202, 177), (202, 164)], ink, 2)  # 山口
    d.line([(193, 161), (193, 177)], ink, 2)
    d.rectangle((209, 163, 224, 177), outline=ink, width=2)
    orig = np.asarray(p)
    glyph = (erased == FRAME).all(2) | (orig != erased).any(2)
    p.save(tmp / "pages/p.png")
    Image.fromarray(erased).save(tmp / "erase/p.ours.png")
    Image.fromarray(glyph).save(tmp / "detect/p.glyphs.png")
    np.savez(tmp / "detect/p.masks.npz", bubble=face)
    box = [145, 169, 255, 179] if kind == "thin" else BOX
    det = [{"cls": "text", "box": box, "score": 0.9}]
    if kind == "bubble":
        det.append({"cls": "bubble", "box": BOX, "score": 0.9, "mask_id": "bubble"})
    (tmp / "detect/p.json").write_text(json.dumps({"page": "p.png", "size": [W, H], "koharu": det, "ogkalu": []}))
    (tmp / "crops/p/boxes.json").write_text(json.dumps([{"file": "00.png", "box": box}]))
    (tmp / "crops/p/ocr_routed.json").write_text(json.dumps({"00.png": {"lang": "ja", "text": "山口"}}))
    return orig, erased, face


def render(text="Yamaguchi"):
    script = {"lang": "en", "blocks": [{"files": ["00.png"], "text": text}]}
    measured = {}
    letter.letter_page("p", script, measure_only=True, measured=measured)
    out, layout = letter.letter_page("p", script, page_size_override=30, measured=measured)
    return np.asarray(out), layout[0]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("detect", "erase", "crops/p", "pages"):
            (tmp / d).mkdir(parents=True)
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES = tmp / "erase", tmp / "pages"
        reg = tmp / "erase/p.regions.json"
        card = [{"box": BOX, "method": "card", "in_bubble": False}]
        orig, erased, face = page(tmp)
        before, old = render()  # a standalone job without the eraser's log
        for other in ({"in_bubble": True}, {"box": [30, 60, 120, 90]}, {"method": "flat"}):
            reg.write_text(json.dumps([{**card[0], **other}]))
            out, e = render()
            assert e == old and np.array_equal(before, out), other
        reg.write_text(json.dumps(card))
        for name in ("Yamaguchi", "*Léon*", "Iván", "Meg!!"):
            out, e = render(name)
            changed = (out != erased).any(2)
            print(f"  {name}: {e['kind']} at {e['size']} px; {int(changed[~face].sum())} pixels outside")
            assert e["kind"] == "card" and e["lines"] == [name.strip("*").upper()] and e["size"] >= 12
            assert e["color"] == list(INK) and e["outline"] is None
            assert changed.any() and not changed[~face].any()
            x0, y0, x1, y1 = e["text_box"]
            assert abs((x0 + x1) / 2 - 200) <= 6 and abs((y0 + y1) / 2 - 170) <= 5
        print(f"  without the log: {int((before != erased).any(2)[~face].sum())} pixels outside")
        out, e = render("WWWW " * 24)
        assert e["kind"] == "source-kept" and e["why"] == "no fit" and np.array_equal(out, orig)
        _, erased, face = page(tmp, ink=(247, 185, 157))
        out, e = render("*Léon*")  # the accent fits, but at the first fitting size its outline crosses the frame
        assert e["kind"] == "card" and e["outline"] and np.array_equal(out[~face], erased[~face])
        # A detached accent can clear the cropped test window entirely. Keep the whole name,
        # but don't reduce the size of an unaccented name that fits at the original size.
        _, erased, face = page(tmp, "thin")
        for name in ("Tuấn", "Loan"):
            out, e = render(name)
            spill = int((out != erased).any(2)[~face].sum())
            print(f"  {name}: {e['size']} px; {spill} pixels outside")
            assert e["kind"] == "card" and "".join(e["lines"]) == name.upper()
            assert not spill and (e["size"] >= 12 if name == "Tuấn" else e["size"] == 18)
        for kind in ("open", "oval", "bubble"):
            page(tmp, kind)
            reg.unlink()
            before, old = render()
            reg.write_text(json.dumps(card))
            after, new = render()
            assert new["kind"] != "card" and new == old and np.array_equal(before, after), kind
    print("card lettering test: all passed")


if __name__ == "__main__":
    main()
