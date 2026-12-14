"""Guards at the end of translate_page (translate.py). English that came out with no word in it (fix_cjk stripped
a line that kept only source characters, or Hy-MT2 answered a balloon with nothing) is not lettered as a blank over
erased text: the balloon stays in the script with no English ("no_english"), letter.py puts its original text back
and letters the rest of the page, and Edit text can still give it English. And
a name whose English is no longer on the page after fix_cjk rewrote its line is not kept (it would be learned into
the series' glossary); the line asked again gets the page's own spellings, and the names it lists are kept.
Jamo, CJK punctuation and half-width kana count as source characters. No GPU, no network: DeepSeek, Hy-MT2 and
the grouping are stand-ins. Run from app/:
  .venv/bin/python -I tests/translate_guards_test.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import translate  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pages = {"p1": [("カイエンの魔法", "ja"), ("いいわ", "ja")],
                 "p2": [("カイエンの魔法", "ja"), ("いいわ", "ja"), ("KAIEN'S SHOP", "en")]}  # (p2: English put back)
        for stem, lines in pages.items():
            d = tmp / "crops" / stem
            d.mkdir(parents=True)
            boxes = [[10, 100 * i, 200, 100 * i + 60] for i in range(len(lines))]
            (d / "boxes.json").write_text(json.dumps([{"file": f"{i}.png", "box": b} for i, b in enumerate(boxes)]))
            (d / "ocr_routed.json").write_text(json.dumps({f"{i}.png": {"lang": lang, "text": t}
                                                           for i, (t, lang) in enumerate(lines)}, ensure_ascii=False))
        (tmp / "erase").mkdir()
        (tmp / "erase" / "p2.regions.json").write_text(json.dumps([{"box": [10, 200, 200, 260], "method": "flat"}]))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        translate.BACKEND["name"] = "deepseek"
        group.group_blocks = lambda stem: [{"files": [f"{i}.png"]} for i in range(len(pages[stem]))]
        asked = []

        def page(replies, stem="p1"):
            """translate_page with DeepSeek answering the page, then each single balloon asked again, in turn (a
            stand-in that runs out answers {}: the balloon is then asked again, and in the end left out)."""
            it = iter(replies)

            def chat(messages, *a, **k):
                asked.append(json.loads(messages[1]["content"]))
                return next(it, {})
            translate.ds_chat = chat
            asked.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                return translate.translate_page(stem, {}, "", [], {})

        def no_english(e):
            return [(b["text"], bool(b.get("no_english"))) for b in e["blocks"]] == [("", True), ("Fine.", False)]

        # DeepSeek keeps source characters, twice: fix_cjk strips them all, nothing is left
        e = page([{"1": "魔法", "2": "Fine.", "names": {}}, {"1": "魔法"}])
        expect("a line left with no English stays in the script with no English, marked (its original text is kept)",
               no_english(e) and not e["skipped"])
        expect("...and the page isn't failed: the rest of it is lettered", not translate.failed(e))
        e = page([{"1": "魔法！", "2": "Fine.", "names": {}}, {"1": "「魔法」！"}])
        expect("...also when only a mark is left (\"魔法！\" to \"！\"): no word, no English", no_english(e))
        e = page([{"1": "魔法", "2": "Fine.", "names": {}}])  # asked again: the stand-in has no answer left ({})
        expect("asked again and no answer came (the balloon left out): a failed balloon, so resume asks again",
               [b["text"] for b in e["blocks"]] == ["Fine."] and translate.failed(e))
        it = iter([{"1": "魔法", "2": "Fine.", "names": {}}])

        def failing(messages, *a, **k):
            try:
                return next(it)
            except StopIteration:
                raise RuntimeError("DeepSeek request failed 4 times: test") from None
        translate.ds_chat = failing
        with contextlib.redirect_stdout(io.StringIO()):
            e = translate.translate_page("p1", {}, "", [], {})
        expect("...the same when the request asking again failed (no credit, no network)", translate.failed(e)
               and not any(b.get("no_english") for b in e["blocks"]))
        e = page([{"1": "Haha ㅋㅋㅋ", "2": "Fine.", "names": {}}, {"1": "Haha ㅋㅋㅋ"}])
        expect("Hangul jamo (ㅋㅋㅋ) count as source characters: asked again, then stripped",
               [b["text"] for b in e["blocks"]] == ["Haha", "Fine."] and len(asked) == 2)

        # the first reply names Kaien in a line that keeps a source character; asked again, the line says Cayenne
        e = page([{"1": "Kaien 魔法", "2": "Fine.", "names": {"カイエン": "Kaien"}}, {"1": "Cayenne's magic"}])
        expect("a name whose English the rewritten line lost is not kept (nor learned)",
               e["blocks"][0]["text"] == "Cayenne's magic" and "names" not in e)
        e = page([{"1": "Kaien's 魔法", "2": "Fine.", "names": {"カイエン": "Kaien"}}, {"1": "Kaien's magic"}])
        expect("...one still on the page is kept", e.get("names") == {"カイエン": "Kaien"})
        expect("...and the line asked again is given the page's own spelling of it",
               asked[-1]["name_list"].get("カイエン") == "Kaien")
        e = page([{"1": "Kaien's magic", "2": "Fine.", "names": {"カイエン": "Kaien"}}])
        expect("a page fix_cjk didn't touch keeps its names as before",
               e.get("names") == {"カイエン": "Kaien"} and not translate.failed(e))
        e = page([{"1": "The 魔法 of Cayenne", "2": "Fine.", "names": {}},
                  {"1": "Cayenne's magic", "names": {"カイエン": "Cayenne"}}])
        expect("the names the line asked again lists are kept (not thrown away)", e.get("names") == {"カイエン": "Cayenne"})
        e = page([{"1": "Kaien 魔法", "2": "Fine.", "names": {"カイエン": "Kaien"}}, {"1": "Cayenne's magic"}], "p2")
        expect("English put back as it was (\"KAIEN'S SHOP\") doesn't keep a lost name alive",
               "names" not in e and any(b.get("passthrough") for b in e["blocks"]))

        # Hy-MT2 (offline): the page's JSON doesn't parse, block by block one answer is blank
        translate.BACKEND["name"] = "hymt"
        answers = iter(["not json", "", "Fine."])
        translate.chat = lambda prompt, *a, **k: next(answers, "")
        with contextlib.redirect_stdout(io.StringIO()):
            e = translate.translate_page("p1", {}, "", [], {})
        translate.BACKEND["name"] = "deepseek"
        expect("Hy-MT2 answering a balloon with nothing: the same, its original text kept, the page lettered",
               no_english(e) and not translate.failed(e))
    print("translate guards test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
