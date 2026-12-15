"""An explicitly skipped crop survives overlapping erasure, lettering and edited PNG delivery."""
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import erase
import group
import letter
import make_crops

LINE = [28, 49, 146, 78]
LOGO = [130, 49, 150, 78]
WINDOW = np.s_[49:78, 130:150]


def fixture(job, bubble):
    for name in ("detect", "crops/p", "erase", "pages", "letter"):
        (job / name).mkdir(parents=True)
    glyph = np.zeros((160, 310), bool)
    glyph[52:75, 35:118:10] = True
    glyph[52:75, 132:137] = glyph[52:75, 144:149] = True
    original = np.where(glyph[:, :, None], 10, 255).astype(np.uint8).repeat(3, 2)
    Image.fromarray(original).save(job / "pages/p.png")
    Image.fromarray(glyph.astype(np.uint8) * 255).save(job / "detect/p.glyphs.png")
    det = {"page": "p.png", "size": [310, 160], "ogkalu": [],
           "koharu": [{"cls": "text", "box": b, "score": 0.9} for b in (LINE, LOGO)]}
    masks = {}
    if bubble:
        masks["b"] = np.pad(np.ones((74, 144), bool), ((30, 56), (15, 151))).astype(np.uint8)
        det["koharu"].append({"cls": "bubble", "box": [15, 30, 159, 104], "mask_id": "b"})
    np.savez(job / "detect/p.masks.npz", **masks)
    (job / "detect/p.json").write_text(json.dumps(det))
    return original


def check(job, mode):
    orig = fixture(job, bubble=mode == "bubble")
    paths = {"CROPS": job / "crops", "PAGES": job / "pages", "DET": job / "detect", "ERASE": job / "erase"}
    with patch.multiple(make_crops, PAGES=paths["PAGES"], DET=paths["DET"], OUT=paths["CROPS"]), \
            patch.multiple(erase, OUT_ROOT=job, PAGES=paths["PAGES"], DET=paths["DET"], OUT=paths["ERASE"]), \
            patch.multiple(group, DET=paths["DET"], CROPS=paths["CROPS"]), patch.multiple(letter, **paths):
        boxes = make_crops.crop_page("p", sheet=False)
        line = next(b["file"] for b in boxes if b["box"] == LINE)
        logo = next(b["file"] for b in boxes if b["box"] == LOGO)
        skip = job / "crops/p/skip.json"
        skip.write_text(json.dumps([logo, "missing.png"]))
        source = "你好世界"
        (job / "crops/p/ocr_routed.json").write_text(json.dumps({
            line: {"lang": "zh", "text": source}, logo: {"lang": "en", "text": "OFF"}}))
        erase.erase_page("p", None, "lama", None, None, None)
        im = np.asarray(Image.open(job / "erase/p.ours.png"))
        mask = np.asarray(Image.open(job / "erase/p.ours_mask.png")) > 0
        assert np.array_equal(im[WINDOW], orig[WINDOW]) and not mask[WINDOW].any()
        assert (im[52:75, 35] == 255).all(), "adjacent dialogue still erases"

        script = {"lang": "en", "blocks": [{"files": [line], "src": source, "text": "Please turn the other way now."}]}
        trace = {}
        # Force a known angle only to exercise layout rasterisation; all rendering and geometry are native.
        with patch.object(letter, "text_tilt", wraps=letter.text_tilt) as tilt:
            if mode == "rotated":
                tilt.return_value = -12
            blank, size = letter.letter_page("p", script, measure_only=True, measured=trace)
            assert blank is None and size is not None
            canvas, entries = letter.letter_page("p", script, page_size_override=19, measured=trace)
        out = np.asarray(canvas)
        assert np.array_equal(out[WINDOW], orig[WINDOW]), (mode, entries)
        assert len(entries) == 1 and entries[0]["text_box"] and (out[:, :130] != im[:, :130]).any()
        assert entries[0]["kind"] == ("bubble" if mode == "bubble" else "free"), entries
        if mode == "rotated":
            assert entries[0]["tilt"] == -12

    if mode == "free":
        archive = job / "chapter.en.cbz"
        (job / "job.json").write_text(json.dumps({"pages": [{"stem": "p", "name": "p.png", "ext": ".png"}],
                                                 "options": {"format": "png"}}))
        (job / "translation.json").write_text(json.dumps({"p": script}))
        with zipfile.ZipFile(archive, "w") as z:
            z.write(job / "pages/p.png", "p.png")
        result = subprocess.run([sys.executable, "-I", str(ROOT / "reletter.py"), "page", str(job), "p",
                                 str(archive)], input=json.dumps({"set": {line: {"src": source, "text": "Off strip"}}}),
                                text=True, capture_output=True, check=True, timeout=30)
        assert json.loads(result.stdout)["fixes"] == 1
        with zipfile.ZipFile(archive) as z:
            edit = np.asarray(Image.open(io.BytesIO(z.read("p.png"))))
        assert np.array_equal(edit[WINDOW], orig[WINDOW]) and (edit[:, :130] != im[:, :130]).any()
        assert np.array_equal(np.asarray(Image.open(job / "final/p.png")), edit)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as parent:
        for kind in ("free", "bubble", "rotated"):
            check(Path(parent) / kind, kind)
    print("ok manual skips: flat and rotated lettering, balloon fitting, edited lossless CBZ")
