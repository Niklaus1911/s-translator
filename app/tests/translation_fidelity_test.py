"""Overlapping OCR, incomplete offline replies and shortening. No GPU or network.
Run from app/: .venv/bin/python -I tests/translation_fidelity_test.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import translate as tr  # noqa: E402


class TranslationFidelity(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tr, "CROPS", tmp))
        self.enterContext(patch.object(tr, "ERASE", tmp))
        self.enterContext(patch.dict(tr.IN_USE, model="deepseek-flash"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        (tmp / "p").mkdir()
        self.box = [0, 0, 100, 40]
        self.layout = [{"box": self.box, "tight": True, "size": 12, "page_size": 24}]
        (tmp / "p/boxes.json").write_text(json.dumps([{"file": "a", "box": self.box}]))

    def test_overlap_needs_matching_words(self):
        # A piece in a whole subtitle (84% inside), even if the group reads the piece first.
        boxes = {"a": [0, 0, 1000, 40], "b": [580, 0, 1080, 40]}
        a = {"lang": "ko", "text": "우리 같이 돌아가자!"}
        b = {"lang": "ko", "text": "같이 돌아가자!"}
        for order in (["a", "b"], ["b", "a"]):
            self.assertEqual(tr.block_text(order, boxes, {"a": a, "b": b}), (a["text"], "ko", ["a"]))
        for other in (dict(b, text="같이 돌아가자! 내일!"), dict(b, alt="같이 돌아가자! 내일!"),
                      dict(b, text="가자!"), dict(b, lang="ja")):
            with self.subTest(other=other):
                self.assertEqual(tr.block_text(["a", "b"], boxes, {"a": a, "b": other})[2], ["a", "b"])
        boxes["b"] = [1010, 0, 1510, 40]  # repeated speech, not a duplicate crop
        self.assertEqual(tr.block_text(["a", "b"], boxes, {"a": a, "b": a})[2], ["a", "b"])

    def test_alternate_keeps_the_rest_of_the_balloon(self):
        (tr.CROPS / "p/boxes.json").write_text(json.dumps([{"file": "a", "box": self.box},
                                                          {"file": "b", "box": [100, 0, 180, 40]}]))
        routed = {"a": {"lang": "ja", "text": "型番は", "alt": "型番が"},
                  "b": {"lang": "en", "text": "X100", "alt": " "}}
        (tr.CROPS / "p/ocr_routed.json").write_text(json.dumps(routed))
        with patch("group.group_blocks", return_value=[{"files": ["a", "b"]}]), \
                patch.dict(tr.BACKEND, name="deepseek"), patch.object(tr, "ds_chat", return_value={"1": "X100"}) as ds:
            tr.translate_page("p", {}, "", [])
        self.assertEqual(ds.call_count, 1)
        self.assertEqual(json.loads(ds.call_args.args[0][1]["content"])["balloons"]["1"],
                         {"text": "型番はX100", "alt": "型番がX100"})

    def test_no_ink_does_not_get_overprinted(self):
        boxes = {f: [i * 100, 0, (i + 1) * 100, 40] for i, f in enumerate("abcd")}
        (tr.CROPS / "p/boxes.json").write_text(json.dumps([{"file": f, "box": box} for f, box in boxes.items()]))
        routed = {"a": {"lang": "ja", "text": "空白"}, "b": {"lang": "ja", "text": "待て"},
                  "c": {"lang": "en", "text": "Logo"}, "d": {"lang": "en", "text": "Sign"}}
        (tr.CROPS / "p/ocr_routed.json").write_text(json.dumps(routed))
        regs = [{"box": boxes[f], "method": "keep-no-ink"} for f in "acd"]
        regs.extend({"box": boxes[f], "method": "flat"} for f in "bd")
        (tr.ERASE / "p.regions.json").write_text(json.dumps(regs))
        groups = [{"files": ["a", "b"]}, {"files": ["c"]}, {"files": ["d"]}]
        with patch("group.group_blocks", return_value=groups), patch.dict(tr.BACKEND, name="hymt"), \
                patch.object(tr, "chat", return_value='{"1":"Wait!"}') as chat:
            page = tr.translate_page("p", {}, "", [])
        self.assertEqual(chat.call_count, 1)
        self.assertNotIn("空白", chat.call_args.args[0])
        self.assertEqual([(b["files"], b["text"]) for b in page["blocks"]], [(["b"], "Wait!"), (["d"], "Sign")])

    def test_partial_offline_reply(self):
        blocks = [{"src": s} for s in ("一", "二", "三")]
        todo = {"1": 0, "2": 1, "3": 2}
        for missing in ("  ", None, 2):
            with self.subTest(missing=missing):
                replies = [json.dumps({"3": "Three.", "1": "One.", "2": missing}), "Two.", "X", "Y"]
                with patch.object(tr, "chat", side_effect=replies) as chat:
                    out, _ = tr.hy_translate("p", blocks, todo, {}, "", [])
                self.assertEqual(chat.call_count, 2)
                self.assertEqual(out, {"1": "One.", "2": "Two.", "3": "Three."})
                repair = chat.call_args.args[0]
                self.assertTrue(repair.endswith("二") and "One." in repair and "Three." not in repair)
        with patch.object(tr, "chat", side_effect=['{"0":"Wrong","1":"keys"}', "A", "B", "C"]) as chat:
            out, _ = tr.hy_translate("p", blocks, todo, {}, "", [])
        self.assertEqual(chat.call_count, 4)
        self.assertEqual(out, {"1": "A", "2": "B", "3": "C"})

        # A retained answer containing source characters shouldn't get passed on as English.
        with patch.object(tr, "chat", side_effect=['{"1":"一","2":null,"3":"C"}', "A", "B", "C"]) as chat:
            out, _ = tr.hy_translate("p", blocks, todo, {}, "", [])
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(out, {"1": "A", "2": "B", "3": "C"})
        self.assertNotIn("一", chat.call_args.args[0])

    def test_partial_offline_reply_contains_a_lone_surrogate(self):
        # An escaped pair is an ordinary supplementary character. A lone surrogate is
        # not, even though json.loads accepts it: persisting the entry would then crash.
        def raw(text):
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())
        page = r'{"1":"Go \ud83d","2":null,"3":"Cheers \ud83d\ude00!"}'
        blocks, todo = [{"src": s} for s in ("一", "二", "三")], {"1": 0, "2": 1, "3": 2}
        with patch.object(tr.urllib.request, "urlopen", side_effect=[raw(page), raw("Go!"),
                          raw("Wait \udc00!"), raw("Wait!")]) as request, patch.object(tr.time, "sleep"):
            out, mode = tr.hy_translate("p", blocks, todo, {}, "", [])
        self.assertEqual(out, {"1": "Go!", "2": "Wait!", "3": "Cheers 😀!"})
        self.assertEqual(mode, "per block")
        self.assertEqual(request.call_count, 4)
        later = json.loads(request.call_args.args[0].data)["messages"][0]["content"]
        self.assertIn("Go!", later)
        self.assertNotIn("Cheers", later)
        data = json.dumps(out, ensure_ascii=False).encode()
        self.assertEqual(json.loads(data), out)

    def test_duplicate_keys_cannot_silently_replace_a_balloon(self):
        reply = '{"1":"One.", "2":null, "1":"Wrong."}'
        self.assertIsNone(tr.parse_json_reply(reply, ["1", "2"]))
        self.assertIsNone(tr.reply_object(reply))
        blocks = [{"src": "一"}, {"src": "二"}]
        with patch.object(tr, "chat", side_effect=[reply, "One.", "Two."]) as chat:
            out, _ = tr.hy_translate("p", blocks, {"1": 0, "2": 1}, {}, "", [])
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(out, {"1": "One.", "2": "Two."})
        # A bad name list needn't lose a usable answer or introduce an arbitrary spelling.
        obj = tr.reply_object('{"1":"Hi.", "names":{"星":"Star", "星":"Hoshi"}}')
        self.assertEqual(obj, {"1": "Hi.", "names": None})

    def test_bad_offline_envelope_cannot_abort_shortening(self):
        broken = json.dumps({"choices": [{"message": {"content": None}}]}).encode()
        entry = {"blocks": [{"files": ["a"], "src": "x", "text": "Wait here for me!"}]}
        with patch.object(tr.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(broken)), \
                patch.object(tr.time, "sleep"):
            self.assertEqual(tr.shorten_page("p", entry, self.layout), 0)
        self.assertEqual(entry["blocks"][0]["text"], "Wait here for me!")

    def test_nothing_to_rephrase(self):
        for extra, keep in (({"text": "01 / 02 / 2026"}, ()), ({"passthrough": True}, ()), ({}, ("a",))):
            entry = {"blocks": [{"files": ["a"], "src": "x", "text": "Wait here for me!", **extra}]}
            with patch.object(tr, "chat", return_value="") as chat:
                self.assertEqual(tr.shorten_page("p", entry, self.layout, keep), 0)
                chat.assert_not_called()

    def shorter(self, entry, reply, accept):
        old = entry["blocks"][0]["text"]
        with patch.object(tr, "chat", return_value=reply) as hy, \
                patch.object(tr, "ds_chat", return_value={"text": reply}) as ds:
            count = tr.shorten_page("p", entry, self.layout)
        self.assertEqual(hy.call_count + ds.call_count, 1)
        self.assertEqual(count, int(accept))
        self.assertEqual(entry["blocks"][0]["text"], reply if accept else old)
        self.assertEqual(entry["blocks"][0].get("longer"), old if accept else None)

    def test_tight_line_fidelity(self):
        for model in ("Hy-MT2-7B", "deepseek-flash"):
            for lang, old, reply, accept in (
                    ("en", "You promised me.", "...", False),
                    ("en", "Please pay me $25 by tomorrow.", "Pay me €25!", False),
                    ("en", "Please keep it at −12 degrees.", "Keep at 12!", False),
                    ("en", "Please keep it at −12 degrees.", "Keep at -12!", True),
                    ("en", "It was only .5 liters.", "Just 5 liters.", False),
                    ("en", "It was at −.5 volts.", "At .5 volts.", False),
                    ("en", "It was at −.5 volts.", "At -.5 volts.", True),
                    ("en", "Your new balance is −€25.", "Balance: €25!", False),
                    ("en", "Your new balance is − €25.", "Balance: -€25!", True),
                    ("it", "Lo sconto è del ,5%.", "Sconto: 5%.", False),
                    ("ar", "خصم اليوم هو ٫٥٪", "خصم ٥٪", False),
                    ("en", "You can take ⅓ of it.", "Take it.", False),
                    ("en", "You can take ⅓ of it.", "Take ⅓.", True),
                    ("en", "The answer is 2².", "Answer: 22.", False),
                    ("en", "You get 1½ hours.", "Get 11⁄2 hours.", False),
                    ("en", "Read chapter Ⅳ.", "Chapter Ⅴ.", False),
                    ("en", "Set it to −½.", "Set to ½.", False),
                    ("en", "Set it to −½.", "Set to -½.", True),
                    ("en", "I want three.", "I want 3.", True),
                    ("it", "Lo sconto è del 12,5%.", "Sconto: 125%.", False),
                    ("it", "Lo sconto è del 12,5%.", "Sconto: 12,5.", False),
                    ("it", "Lo sconto è del 12,5%.", "Sconto: 12,5%!", True),
                    ("fr", "Tu sais que 2≠3.", "Mais 2=3.", False),
                    ("ar", "بقي لدينا ٣ دقائق فقط", "بقيت ٤ دقائق", False),
                    ("ar", "خصم اليوم هو ١٢٫٥٪", "خصم ١٢٫٥٪", True),
                    ("ar", "خصم اليوم هو ١٢٫٥٪", "خصم ١٢٥٪", False),
                    ("ja", "到着は１２時３０分です", "12時30分着", True),
                    ("ja", "到着は１２時３０分です", "12時着", False),
                    ("ja", "預金は１００万円です。", "100円です。", False),
                    ("ja", "預金は１００万円です。", "100万円。", True),
                    ("ja", "代金は3千円になります。", "代金は3円。", False),
                    ("ja", "代金は３千円になります。", "3千円。", True),
                    ("zh", "他总共欠我3百元。", "欠3元。", False),
                    ("zh-Hant", "他總共欠我3十萬元。", "欠3萬元。", False),
                    ("yue", "佢一共欠我3千蚊。", "欠3百蚊。", False),
                    ("zh", "他总共欠我3 亿元。", "他欠3元。", False),
                    ("zh", "他总共欠我3 亿元。", "他欠3亿元。", True),
                    ("zh-Hant", "他總共欠我3億元。", "欠3萬元。", False),
                    ("ko", "그때 100만원을 정말 냈어.", "100원 냈어.", False),
                    ("ko", "그때 100만원을 정말 냈어.", "100만 원 냈어.", True),
                    ("ko", "그때 3천 원을 정말 냈어.", "3원 냈어.", False),
                    ("ko", "그때 3백원을 정말 냈어.", "3십원 냈어.", False),
                    ("ko", "그때 3십만원을 정말 냈어.", "3십만 원 냈어.", True),
                    ("ko", "남은 것 중에 5만 가져가.", "5 가져가.", True),
                    ("en", "You can just wait here.", "Wait \ud83d!", False)):
                with self.subTest(model=model, lang=lang, reply=reply):
                    self.shorter({"lang": lang, "translator": model,
                                  "blocks": [{"files": ["a"], "src": "x", "text": old}]}, reply, accept)

    def test_omitted_names_survive_shortening_not_learned(self):
        (tr.CROPS / "p/ocr_routed.json").write_text(json.dumps({"a": {"lang": "ja", "text": "ペッパーが来たぞ"}}))
        known = {"ペッパー": "Pepper", "キャロット": "Carrot"}
        page = {"1": "Pepper is already here!"}  # no names reported
        for backend, glossary, earlier in (("hymt", known, {}), ("deepseek", {}, known), ("deepseek", known, {})):
            with self.subTest(backend=backend, glossary=glossary), patch.dict(tr.BACKEND, name=backend), \
                    patch("group.group_blocks", return_value=[{"files": ["a"]}]), \
                    patch.object(tr, "chat", return_value=json.dumps(page)), \
                    patch.object(tr, "ds_chat", return_value=page):
                entry = tr.translate_page("p", glossary, "", [], earlier)
                self.assertNotIn("names", entry)
                self.assertNotIn("Carrot", json.dumps(entry))
                entry = json.loads(json.dumps(entry))  # shortening may run after a resume
                self.shorter(entry, "Already here!", False)
                self.shorter(entry, "Pepper's here!", True)
                self.assertEqual(tr.earlier([entry])[0][0]["en"], page["1"])


if __name__ == "__main__":
    unittest.main()
