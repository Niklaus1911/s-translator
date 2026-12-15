"""Reading order and routing, CPU only: hand-marked lines, synthetic masks and stand-in OCR.
Run from app/: .venv/bin/python -I tests/reading_quality_test.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group
import make_crops
import ocr_route
import translate


# Every multiline dialogue balloon on these two Pepper&Carrot pages (David Revoy, CC BY 4.0,
# see samples/{zh,color}/LICENSE.txt). Each tuple marks one line, in reading order.
BALLOONS = {
    "zh/pages/pc_e06p02.jpg": [
        [(860, 1815, 1050, 1871), (719, 1876, 1209, 1927), (719, 1935, 1191, 1989)],
        [(1808, 2721, 2242, 2773), (1810, 2780, 2244, 2836), (1898, 2840, 2152, 2891)],
        [(1890, 3096, 2237, 3152), (1890, 3159, 2237, 3210)],
    ],
    "color/pages/pc_e37p03.jpg": [
        [(204, 166, 371, 225), (207, 230, 363, 279), (197, 283, 373, 344)],
        [(260, 820, 343, 866), (178, 871, 419, 924)],
        [(1272, 159, 1573, 212), (1318, 214, 1532, 270), (1226, 271, 1620, 326)],
        [(1410, 355, 1663, 410), (1394, 416, 1678, 474), (1449, 478, 1620, 533)],
        [(966, 3150, 1074, 3195), (871, 3203, 1172, 3259), (957, 3260, 1086, 3317)],
    ],
}


class ReadingQuality(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.crops = self.tmp / "page"
        self.crops.mkdir()
        for module in (ocr_route, group, translate):
            self.enterContext(patch.object(module, "CROPS", self.tmp))
        self.enterContext(patch.object(group, "DET", self.tmp))
        self.enterContext(patch.object(translate, "ERASE", self.tmp))

    def groups(self, mask, boxes, lobes=()):
        det = {"koharu": [{"cls": "bubble", "mask_id": "balloon"}],
               "ogkalu": [{"cls": "bubble", "box": b} for b in lobes]}
        (self.tmp / "page.json").write_text(json.dumps(det))
        np.savez(self.tmp / "page.masks.npz", balloon=np.ones_like(mask))
        Image.fromarray(mask).save(self.tmp / "page.glyphs.png")
        # Detection order is deliberately the opposite of reading order.
        rows = [{"file": str(i), "box": box} for i, box in enumerate(boxes)]
        (self.crops / "boxes.json").write_text(json.dumps(rows[::-1]))
        return [(g["files"], g["vertical"]) for g in group.group_blocks("page")]

    def test_horizontal_dialogue(self):
        # Proxy glyph masks, not a detector run: dark pixels on white inside the marked rectangles.
        for name, balloons in BALLOONS.items():
            with Image.open(ROOT.parent / "samples" / name) as f:
                page = np.asarray(f.convert("L"))
            for i, lines in enumerate(balloons):
                left, top = min(b[0] for b in lines), lines[0][1]
                boxes = [(x - left, y - top, r - left, b - top) for x, y, r, b in lines]
                for threshold in (64, 128, 192):
                    with self.subTest(page=name, balloon=i, threshold=threshold):
                        mask = np.zeros((boxes[-1][3], max(b[2] for b in boxes)), bool)
                        for x, y, r, b in boxes:
                            line = page[top + y:top + b, left + x:left + r] < threshold
                            self.assertFalse(group.orientation(line))
                            mask[y:b, x:r] = line
                        self.assertEqual(self.groups(mask, boxes), [([str(j) for j in range(len(lines))], False)])

    def test_vertical_columns_and_lobes(self):
        mask = np.zeros((120, 70), bool)
        boxes = [(36, 10, 58, 110), (10, 10, 32, 110)]
        for x, y, r, b in boxes:
            for row in range(y, b, 20):
                mask[row:row + 17, x + 2:r - 2] = True
        self.assertEqual(self.groups(mask, boxes), [(["0", "1"], True)])
        # Same geometry in two lobes: the two speakers must not become one utterance.
        self.assertEqual(self.groups(mask, boxes, lobes=boxes), [(["0"], True), (["1"], True)])

    def test_partial_line_splits(self):
        # Three rows, but the detector gave only two boxes. Square letters can be spaced
        # equally in both axes; narrower ones need distinct gaps between the lines.
        for width, gap in ((18, 2), (10, 7)):
            pitch = 18 + gap
            mask = np.zeros((2 * pitch + 18, 6 * (width + 2) - 2), bool)
            for y in range(0, len(mask), pitch):
                for x in range(0, mask.shape[1], width + 2):
                    mask[y:y + 18, x:x + width] = True
            for cut in (pitch, 2 * pitch):
                boxes = [(0, 0, mask.shape[1], cut - gap), (0, cut, mask.shape[1], len(mask))]
                self.assertEqual(self.groups(mask, boxes), [(["0", "1"], False)])
                columns = [(y, x, b, r) for x, y, r, b in boxes[::-1]]
                self.assertEqual(self.groups(mask.T, columns), [(["0", "1"], True)])
                self.assertEqual(self.groups(mask, boxes, lobes=boxes), [(["0"], False), (["1"], False)])

    def test_tall_stack_of_short_rows(self):
        # A narrow horizontal utterance, like five two-syllable Korean lines. The detector
        # put the last three rows in a tall box; their vertical gaps are not character gaps.
        mask = np.zeros((137, 44), bool)
        for y in (0, 25, 53, 85, 117):
            mask[y:y + 20, :20] = mask[y:y + 20, 24:] = True
        mask[34:38] = False  # with a broken glyph in the first crop; no axis-count tie
        boxes = [(0, 0, 44, 45), (0, 53, 44, 137)]
        self.assertEqual(self.groups(mask, boxes), [(["0", "1"], False)])
        rotated = [(y, x, b, r) for x, y, r, b in boxes[::-1]]
        self.assertEqual(self.groups(mask.T, rotated), [(["0", "1"], True)])

    def test_stacked_lobes_share_one_balloon(self):
        # The lower utterance extends farther right. Moving the balloon over a page-row
        # boundary must not swap the speakers, even for a stack of three lobes.
        mask = np.ones((200, 120), bool)
        for top in (5, 50, 90):
            boxes = [(20, top, 57, top + 15), (10, top + 22, 75, top + 37), (25, top + 44, 87, top + 59)]
            self.assertEqual(self.groups(mask, boxes, lobes=boxes), [([k], False) for k in ("0", "1", "2")])
        # Side-by-side lobes still read right to left, even if staggered.
        boxes = [(8, 4, 50, 20), (40, 32, 82, 48)]
        self.assertEqual(self.groups(mask, boxes, lobes=boxes), [(["1"], False), (["0"], False)])

    def test_long_narrow_runs_are_not_letters(self):
        # The block is wide, but each of its runs is a whole column. Also check the reverse.
        mask = np.zeros((42, 155), bool)
        for x in range(5, 150, 21):
            mask[2:40, x:x + 15] = True
        self.assertTrue(group.orientation(mask))
        self.assertFalse(group.orientation(mask.T))

    def test_dense_lines_straddling_page_edge(self):
        # The detector's centre is just inside the page, but rounded endpoints put it at
        # width (or height). Subpixel shifts must not lose the entire page or reorder the lines.
        mask = np.zeros((140, 180), bool)
        for y in range(10, 130, 20):
            mask[y:y + 15, 156:] = True
        order = [str(i) for i in range(6)]
        for shift in (-0.2, 0.0, 0.1):
            boxes = [(155.57 + shift, y, 203.95 + shift, y + 15) for y in range(10, 130, 20)]
            self.assertEqual(self.groups(mask, boxes), [(order, False)])
            columns = [(y, x, b, r) for x, y, r, b in boxes[::-1]]
            self.assertEqual(self.groups(mask.T, columns), [(order, True)])
        self.assertEqual(self.groups(mask, [(180, 0, 185, 10), (0, 140, 10, 145)]), [])

    def test_middle_line_cannot_bridge_two_speakers(self):
        boxes = [(10, y, 140, y + 20) for y in (10, 36, 62)]
        mask = np.zeros((100, 160), bool)
        for x, y, r, b in boxes:
            mask[y:b, x:r] = True
        # Koharu found one connected balloon. The middle line is in neither ogkalu lobe.
        self.assertEqual(self.groups(mask, boxes), [(["0", "1", "2"], False)])
        groups = self.groups(mask, boxes, lobes=[boxes[0], boxes[2]])
        self.assertEqual(len(groups), 2)
        self.assertFalse(any("0" in files and "2" in files for files, _ in groups))

    def test_kept_sound_at_page_corner(self):
        # The clipped fraction of the raw box is less than half: checking overlap against
        # the raw box would send this already-kept sound to the translator a second time.
        boxes = [[154, 20, 164, 60], [115.57, 55.57, 163.95, 103.95], [-32, -20, -8, 24]]
        det = {"page": "page.png", "koharu": [{"cls": "text", "box": b} for b in boxes], "ogkalu": []}
        (self.tmp / "page.json").write_text(json.dumps(det))
        Image.new("RGB", (140, 80)).save(self.tmp / "page.png")
        Image.new("1", (140, 80)).save(self.tmp / "page.glyphs.png")
        np.savez(self.tmp / "page.masks.npz")
        with patch.multiple(make_crops, DET=self.tmp, PAGES=self.tmp, OUT=self.tmp):
            saved = make_crops.crop_page("page", sheet=False)
        self.assertEqual([(b["file"], b["box"]) for b in saved], [("01.png", [115.57, 55.57, 140, 80])])
        ocr_route.route_page("page", ocr_route.reader(lambda name: lambda im: "ドドドド"))
        (self.tmp / "page.regions.json").write_text(json.dumps([{"box": [116, 56, 140, 80], "method": "keep-sfx"}]))
        with patch.dict(translate.BACKEND, name="hymt"), patch.object(translate, "hy_translate") as fake:
            page = translate.translate_page("page", {}, "", [])
        fake.assert_not_called()
        self.assertEqual([b["files"] for b in page["skipped"]], [["01.png"]])

    def route(self, hayai, cpt=None, paddle=None):
        readings = {"hayai": hayai, "cpt-flex": cpt, "paddle-vl-1.6": paddle}
        boxes = [{"file": f, "box": [0, i * 30, 100, i * 30 + 20]} for i, f in enumerate(hayai)]
        (self.crops / "boxes.json").write_text(json.dumps(boxes))

        def cached(stem, name, files, boxes):
            self.assertIsNotNone(readings[name], f"unnecessary {name} call")
            return {f: readings[name][f] for f in files}

        ocr_route.route_page("page", cached)
        return json.loads((self.crops / "ocr_routed.json").read_text())

    def test_latin_majority_is_not_english_only(self):
        hay = {"jp": "STARTです", "ko": "BOSS님", "cn": "Loading完成", "en": "OK!", "wide": "ＨＥＬＬＯ・Ａ"}
        routed = self.route(hay)
        self.assertEqual([routed[f]["lang"] for f in hay], ["ja", "ko", "zh", "en", "en"])
        self.assertEqual([routed[f]["text"] for f in hay], list(hay.values()))
        self.assertTrue(all(r["engine"] == "hayai" for r in routed.values()))

    def test_mixed_kanji_follow_page_vote(self):
        routed = self.route({"jp": "できた", "start": "GAME開始"}, {"jp": "できた"})
        self.assertEqual(routed["start"]["lang"], "ja")
        # A weak katakana reading of 儿 mustn't steal a Chinese page from Paddle.
        routed = self.route({"cn": "你好", "child": "ノレ"}, paddle={"cn": "你好", "child": "儿"})
        self.assertEqual((routed["child"]["lang"], routed["child"]["text"]), ("zh", "儿"))

    def test_width_variants_and_jamo(self):
        self.assertEqual(ocr_route.script_lang("ﾎﾞｸﾊ"), "ja")
        self.assertEqual(ocr_route.script_lang("ᄏᄏᄏ"), "ko")
        self.assertEqual(ocr_route.script_lang("ﾡﾡﾡ"), "ko")
        self.assertIsNone(ocr_route.script_lang("・ー･ｰ！"))
        self.assertFalse(ocr_route.hard_fail("안녕", "ko"))
        self.assertFalse(ocr_route.hard_fail("㐀﨑", "zh"))

    def test_empty_primary_reaches_translator(self):
        hay = {"a": "まって", "b": "いこう", "c": "ロロロ"}
        routed = self.route(hay, {"a": "", "b": "行こう", "c": "…"})
        self.assertEqual([routed[f]["text"] for f in hay], ["まって", "行こう", "…"])
        self.assertEqual(routed["a"]["alt"], "")
        self.assertEqual(routed["b"]["alt"], "いこう")
        with patch.object(group, "group_blocks", return_value=[{"files": ["a"]}]), \
                patch.dict(translate.BACKEND, name="hymt"), \
                patch.object(translate, "hy_translate", return_value=({"1": "Wait!"}, "stub")) as fake:
            page = translate.translate_page("page", {}, "", [])
        fake.assert_called_once()
        self.assertEqual(page["blocks"][0]["src"], "まって")
        self.assertEqual(page["blocks"][0]["text"], "Wait!")


if __name__ == "__main__":
    unittest.main()
