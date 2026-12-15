"""Small Windows text-path smoke: real crop, group, font and layout; OCR and script fixtures.
No model download. Run from app with Python 3.12: python -I -X utf8=0 tests/text_portability_test.py
"""
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import letter  # noqa: E402
import group  # noqa: E402
import make_crops  # noqa: E402
import ocr_route  # noqa: E402
from PIL import Image, ImageFont  # noqa: E402


class TextPortability(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "第 1 章 (β) & 봄"
        self.folder.mkdir()

    def test_round_trip(self):
        page = "장면 一.png"
        stem = "p0"
        for mod in (letter, group, make_crops, ocr_route):
            for attr in ("PAGES", "DET", "ERASE", "CROPS"):
                if hasattr(mod, attr):
                    self.enterContext(patch.object(mod, attr, self.folder))
        self.enterContext(patch.object(make_crops, "OUT", self.folder))
        img = np.full((300, 480), 255, np.uint8)
        Image.fromarray(img).convert("RGB").save(self.folder / "p0.ours.png")
        for x in range(110, 375, 28):
            img[130:172, x:x + 22] = 0
        Image.fromarray(img).save(self.folder / page)
        Image.fromarray(img == 0).save(self.folder / "p0.glyphs.png")
        np.savez(self.folder / "p0.masks.npz")
        det = dict(page=page, koharu=[dict(cls="text", box=[90, 100, 400, 200], score=0.9)], ogkalu=[])
        (self.folder / "p0.json").write_text(json.dumps(det, ensure_ascii=False), encoding="utf-8")
        # Simulate a legacy system code page even on a UTF-8 developer machine.
        read, write = Path.read_text, Path.write_text
        with patch.object(Path, "read_text", lambda p, encoding=None: read(p, encoding=encoding or "cp1252")), \
                patch.object(Path, "write_text", lambda p, data, encoding=None: write(p, data, encoding=encoding or "cp1252")):
            boxes = make_crops.crop_page(stem, sheet=False)
            self.assertEqual(len(boxes), 1)
            text = "こんにちは世界！"
            cache = ocr_route.reader(lambda _: lambda image: text)
            with redirect_stdout(io.StringIO()):
                ocr_route.route_page(stem, cache)
            for filename in ("ocr_route_cache.json", "ocr_routed.json"):
                self.assertIn(text, (self.folder / stem / filename).read_bytes().decode("utf-8"))
            groups = group.group_blocks(stem)
            self.assertEqual([g["files"] for g in groups], [["00.png"]])
            script = dict(blocks=[dict(files=["00.png"], src=text, text="HELLO!")])
            canvas, layout = letter.letter_page(stem, script)
            self.assertEqual(len(layout), 1)
            self.assertNotEqual(layout[0]["kind"], "source-kept")
            self.assertLess(np.asarray(canvas).min(), 128)

    def test_windows_edited_skip(self):
        (self.folder / "skip.json").write_text('["00.png"]', encoding="utf-8-sig")
        self.assertEqual(ocr_route.not_text_crops(self.folder), {"00.png"})

    def test_font_lifetime(self):
        source = ROOT / "fonts" / "ShantellSans-Variable.ttf"
        path = self.folder / source.name
        shutil.copyfile(source, path)
        lang = letter.languages.lang("fr")
        with patch.object(letter, "_WINDOWS", True), patch.object(letter, "_FONTS", {}), \
                patch.object(letter, "LANG", lang), patch.object(lang, "font", str(path)):
            for size in range(12, 38):
                face = letter.lang_font(size)
                self.assertGreater(face.getlength("Été"), 0)
            self.assertLessEqual(len(letter._FONTS), 6)
            self.assertIn(ord("É"), letter.font_chars(str(path)))
            # The loaded face must remain usable without holding the file open.
            path.unlink()
            self.assertGreater(face.getlength("Été"), 0)
            ref = ImageFont.truetype(str(source), 20)
            self.assertEqual(letter._truetype(str(source), 20).getbbox("Été"), ref.getbbox("Été"))


if __name__ == "__main__":
    unittest.main()
