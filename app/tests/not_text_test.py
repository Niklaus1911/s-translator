"""Two decisions about what is text. (1) A crop the OCR finds nothing in is not text (ocr_route: Hayai reads nothing
and the page's engine one character at most; a drawn mouth was read as ロ, erased and lettered "ROB"): it is left
out of the grouping and of the erasing. (2) A block the grouping makes of text the eraser kept and text it erased
(a name tag beside a sound effect) still gets English for the erased part (translate.py; the tag used to stay
empty). No GPU, no network: the engines, the grouping and the translator are stand-ins. Run from app/:
  .venv/bin/python -I tests/not_text_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import ocr_route  # noqa: E402
import translate  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # (1) the routing: what each engine "reads" in six crops of a Japanese page
        hay = {"name.png": "アヤネ", "mouth.png": "", "dots.png": "...", "wa.png": "7", "long.png": "",
               "bang.png": "!!!"}
        cpt = {"name.png": "アヤネ", "mouth.png": "ロ", "dots.png": "…", "wa.png": "ワ", "long.png": "ロロロ",
               "bang.png": "!!"}
        d = tmp / "crops" / "page"
        d.mkdir(parents=True)
        boxes = [{"file": f, "box": [10, 40 * i, 60, 40 * i + 30]} for i, f in enumerate(hay)]
        (d / "boxes.json").write_text(json.dumps(boxes))
        ocr_route.CROPS = tmp / "crops"
        ocr_route.route_page("page", lambda stem, name, files, bx: {f: (hay if name == "hayai" else cpt)[f]
                                                                    for f in files})
        routed = json.loads((d / "ocr_routed.json").read_text())
        expect("nothing from Hayai and one character from the other engine: not text",
               [f for f, r in routed.items() if r.get("not_text")] == ["mouth.png"])
        expect("dots, a character Hayai misreads, and several characters stay text",
               all(routed[f]["text"] for f in ("dots.png", "wa.png", "long.png", "name.png")))
        (d / "skip.json").write_text(json.dumps(["bang.png"]))
        expect("not_text_crops: marked by hand or found empty",
               ocr_route.not_text_crops(d) == {"mouth.png", "bang.png"})
        expect("...and nothing when a page has neither file", ocr_route.not_text_crops(tmp / "nowhere") == set())
        # a Korean page: PaddleOCR-VL hard-fails on a crop (Latin letters for hangul) and Hayai read nothing there
        dk = tmp / "crops" / "ko"
        dk.mkdir()
        (dk / "boxes.json").write_text(json.dumps([{"file": f, "box": [0, 40 * i, 50, 40 * i + 30]}
                                                   for i, f in enumerate(("a.png", "b.png"))]))
        hk, pk = {"a.png": "안녕하세요", "b.png": ""}, {"a.png": "안녕하세요", "b.png": "ABCDEF"}
        ocr_route.route_page("ko", lambda stem, name, files, bx: {f: (hk if name == "hayai" else pk)[f]
                                                                  for f in files})
        rk = json.loads((dk / "ocr_routed.json").read_text())
        expect("a hard-failed reading over nothing from Hayai: nothing to translate, so not text",
               rk["b.png"].get("not_text") is True and not rk["a.png"].get("not_text"))

        # (2) the translator: a name tag (erased) grouped with a sound effect (kept), and an ordinary balloon
        d2 = tmp / "crops" / "p2"
        d2.mkdir()
        b2 = {"tag.png": [340, 710, 401, 736], "sfx.png": [266, 705, 338, 734], "talk.png": [100, 100, 160, 300],
              "boom.png": [500, 500, 560, 560]}
        (d2 / "boxes.json").write_text(json.dumps([{"file": f, "box": b} for f, b in b2.items()]))
        (d2 / "ocr_routed.json").write_text(json.dumps({
            "tag.png": {"lang": "ja", "text": "ホシノ", "alt": "ホシノ"}, "sfx.png": {"lang": "ja", "text": "スヤァ…"},
            "talk.png": {"lang": "ja", "text": "こんにちは"}, "boom.png": {"lang": "ja", "text": "ドン"}},
            ensure_ascii=False))
        (tmp / "erase").mkdir()
        (tmp / "erase" / "p2.regions.json").write_text(json.dumps([
            {"box": b2["tag.png"], "method": "card"}, {"box": b2["sfx.png"], "method": "keep-sfx"},
            {"box": b2["talk.png"], "method": "flat"}, {"box": b2["boom.png"], "method": "keep-sfx"}]))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        translate.BACKEND["name"] = "deepseek"
        group.group_blocks = lambda stem: [{"files": ["tag.png", "sfx.png"]}, {"files": ["talk.png"]},
                                           {"files": ["boom.png"]}]
        asked, english = {}, {"ホシノ": "Hoshino", "こんにちは": "Hello"}

        def fake(stem, blocks, todo, glossary, about, previous, names=None):
            asked.update({k: blocks[i]["src"] for k, i in todo.items()})
            return {k: english[blocks[i]["src"]] for k, i in todo.items()}, {}
        translate.ds_translate = fake
        page = translate.translate_page("p2", {}, "", [])
        got = {tuple(b["files"]): b["text"] for b in page["blocks"]}
        skipped = {tuple(b["files"]): b["skip"] for b in page["skipped"]}
        expect("the erased tag gets its English, lettered on the tag alone",
               got.get(("tag.png",)) == "Hoshino" and ("tag.png", "sfx.png") not in got)
        expect("the sound effect beside it is kept, in a block of its own",
               "kept by the eraser" in skipped.get(("sfx.png",), ""))
        expect("the translator is asked for the tag and the balloon only", sorted(asked.values()) == ["こんにちは", "ホシノ"])
        expect("an ordinary balloon and a block wholly kept are as before",
               got.get(("talk.png",)) == "Hello" and "kept by the eraser" in skipped.get(("boom.png",), ""))
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
