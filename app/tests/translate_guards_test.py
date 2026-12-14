"""Guards at the end of translate_page (translate.py). English that came out empty (fix_cjk stripped every
character of a line that kept only source characters, or Hy-MT2 answered a balloon with nothing) is a failed
balloon, not a blank one lettered over erased text: the page then fails as a whole, as for a balloon left out. And
a name whose English is no longer on the page after fix_cjk rewrote its line is not kept (it would be learned into
the series' glossary). No GPU, no network: DeepSeek, Hy-MT2 and the grouping are stand-ins. Run from app/:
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
        lines = ["カイエンの魔法", "いいわ"]
        d = tmp / "crops" / "p1"
        d.mkdir(parents=True)
        (d / "boxes.json").write_text(json.dumps([{"file": f"{i}.png", "box": [10, 100 * i, 200, 100 * i + 60]}
                                                  for i in range(2)]))
        (d / "ocr_routed.json").write_text(json.dumps({f"{i}.png": {"lang": "ja", "text": t}
                                                       for i, t in enumerate(lines)}, ensure_ascii=False))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        translate.BACKEND["name"] = "deepseek"
        group.group_blocks = lambda stem: [{"files": [f"{i}.png"]} for i in range(2)]

        def page(replies):
            """translate_page with DeepSeek answering the page, then each single balloon asked again, in turn."""
            it = iter(replies)
            translate.ds_chat = lambda messages, *a, **k: next(it)
            with contextlib.redirect_stdout(io.StringIO()):
                return translate.translate_page("p1", {}, "", [], {})

        # DeepSeek keeps source characters, twice: fix_cjk strips them all, nothing is left
        e = page([{"1": "魔法", "2": "Fine.", "names": {}}, {"1": "魔法"}])
        expect("a line left with no English is a failed balloon, not a blank one",
               [b["text"] for b in e["blocks"]] == ["Fine."]
               and any(b["skip"].startswith("translation failed") for b in e["skipped"]))
        expect("...so the page counts as failed (the pipeline keeps it untranslated)", translate.failed(e))

        # the first reply names Kaien in a line that keeps a source character; asked again, the line says Cayenne
        e = page([{"1": "Kaien 魔法", "2": "Fine.", "names": {"カイエン": "Kaien"}}, {"1": "Cayenne's magic"}])
        expect("a name whose English the rewritten line lost is not kept (nor learned)",
               e["blocks"][0]["text"] == "Cayenne's magic" and "names" not in e)
        e = page([{"1": "Kaien's 魔法", "2": "Fine.", "names": {"カイエン": "Kaien"}}, {"1": "Kaien's magic"}])
        expect("...one still on the page is kept", e.get("names") == {"カイエン": "Kaien"})
        e = page([{"1": "Kaien's magic", "2": "Fine.", "names": {"カイエン": "Kaien"}}])
        expect("a page fix_cjk didn't touch keeps its names as before",
               e.get("names") == {"カイエン": "Kaien"} and not translate.failed(e))

        # Hy-MT2 (offline): the page's JSON doesn't parse, block by block one answer is blank
        translate.BACKEND["name"] = "hymt"
        answers = iter(["not json", "", "Fine."])
        translate.chat = lambda prompt, *a, **k: next(answers)
        with contextlib.redirect_stdout(io.StringIO()):
            e = translate.translate_page("p1", {}, "", [], {})
        translate.BACKEND["name"] = "deepseek"
        expect("Hy-MT2 answering a balloon with nothing: a failed balloon, and a failed page",
               [b["text"] for b in e["blocks"]] == ["Fine."] and translate.failed(e))
    print("translate guards test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
