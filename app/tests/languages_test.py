"""Other languages than English (languages.py): every language offered is lettered on a synthetic page in its own
font, direction and line breaking, with no character left out and nothing put back as the source; English is
lettered as before. Also: what the translators are asked, file names and job folders per language. No GPU, no
network (DeepSeek and Hy-MT2 are stand-ins). Needs the fonts (./setup.sh --models=fonts). Run from app/:
  .venv/bin/python -I tests/languages_test.py [SHEET.png]   (with SHEET.png: every language's balloon, to look at)
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cli  # noqa: E402
import group  # noqa: E402
import languages  # noqa: E402
import letter  # noqa: E402
import translate  # noqa: E402

fails = []
W, H = 640, 360
BOX = [150, 90, 490, 270]  # one block of source text on a flat white page


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def page(tmp, stem):
    img = np.full((H, W, 3), 255, np.uint8)
    glyph = np.zeros((H, W), bool)
    x0, y0, x1, y1 = BOX
    for r in range(4):
        for k in range((x1 - x0) // 30):
            glyph[y0 + 10 + 42 * r:y0 + 40 + 42 * r, x0 + 4 + 30 * k:x0 + 28 + 30 * k] = True
    orig = img.copy()
    orig[glyph] = 0
    for d in ("detect", "erase", f"crops/{stem}", "pages", "letter"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    Image.fromarray(orig).save(tmp / f"pages/{stem}.png")
    Image.fromarray(img).save(tmp / f"erase/{stem}.ours.png")
    Image.fromarray((glyph * 255).astype(np.uint8)).save(tmp / f"detect/{stem}.glyphs.png")
    np.savez(tmp / f"detect/{stem}.masks.npz")
    (tmp / f"detect/{stem}.json").write_text(json.dumps({"page": f"{stem}.png", "size": [W, H], "koharu": [
        {"cls": "text", "box": BOX, "score": 0.9}], "ogkalu": []}))
    (tmp / f"crops/{stem}/boxes.json").write_text(json.dumps([{"file": "00.png", "box": BOX}]))
    (tmp / f"crops/{stem}/ocr_routed.json").write_text(json.dumps({"00.png": {"lang": "ja", "text": "字" * 12}}))
    return img


def lettering(tmp):
    for m in (letter, group):
        m.DET, m.CROPS = tmp / "detect", tmp / "crops"
    letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
    erased = page(tmp, "p1")
    tiles = []
    for code, lg in languages.LANGS.items():
        if not lg.fonts_present():
            expect(f"{code}: its font is installed (./setup.sh --models=fonts)", False)
            continue
        script = {"lang": code, "skipped": [], "blocks": [{"files": ["00.png"], "src": "字" * 12, "text": lg.sample}]}
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            canvas, layout = letter.letter_page("p1", script)
        out = np.asarray(canvas.convert("RGB"))
        drawn = [e for e in layout if e["kind"] != "source-kept"]
        ok = (len(drawn) == 1 and "left out" not in said.getvalue()
              and not np.array_equal(out, erased) and drawn[0].get("text_box"))
        expect(f"{code} ({lg.name}): lettered in its font, nothing left out, not put back as the source", ok)
        if not ok:
            print("     ", said.getvalue().strip()[-300:], [e["kind"] for e in layout])
        tiles.append((code, out[BOX[1] - 30:BOX[3] + 30, BOX[0] - 30:BOX[2] + 30]))
    lg = languages.lang("ja")
    letter.set_lang("ja")
    u = letter.units("「待って」と言った。OK、行こう！")
    expect("Japanese breaks between characters; closing marks and small kana stay with the one before, opening marks "
           "with the one after, a Latin word whole",
           [x[0] for x in u][:3] == ["「待っ", "て」", "と"] and ("OK、", "n", "c") in u
           and u[-1][0] == "う！" and lg.spaced is False)
    letter.set_lang("bo")
    expect("Tibetan breaks between syllables", [x[0] for x in letter.units("བོད་ཡིག་ ཡིན།")] == ["བོད་", "ཡིག་", "ཡིན།"])
    letter.set_lang("tr")
    expect("Turkish capitals keep the dotted İ", letter.parse_words("istanbul ılık")[0][0] == "İSTANBUL"
           and letter.parse_words("istanbul ılık")[1][0] == "ILIK")
    letter.set_lang("ar")
    expect("right to left: no emphasis style (one run per line)",
           all(s == "n" for _, s in letter.parse_words("*مرحبا* يا")))
    letter.set_lang("en")
    return tiles


def asking():
    """What each translator is asked for a language."""
    msgs = []
    translate.ds_chat = lambda m, *a, **k: msgs.append(m) or {"1": "Bonjour.", "names": {}}
    sent = []
    translate.chat = lambda prompt, *a, **k: sent.append(prompt) or json.dumps({"1": "Bonjour."})
    blocks = [{"src": "こんにちは", "files": ["0.png"]}]
    en_system = translate.DS_SYSTEM
    for code in ("en", "fr", "ja"):
        translate.TARGET["code"] = code
        msgs.clear()
        translate.ds_translate("p", [dict(b) for b in blocks], {"1": 0}, {}, "", [], {})
        sent.clear()
        translate.hy_translate("p", [dict(b) for b in blocks], {"1": 0}, {}, "", [])
        name = languages.lang(code).name
        if code == "en":
            expect("English: DeepSeek's brief is as it was, word for word", msgs[0][0]["content"] == en_system)
            expect("English: Hy-MT2 is asked for English, as it was", "into English" in sent[0])
        else:
            expect(f"{name}: DeepSeek is asked for {name}, not English",
                   f"into {name}" in msgs[0][0]["content"] and "into English" not in msgs[0][0]["content"])
            expect(f"{name}: Hy-MT2 is asked for {name}", f"into {name}" in sent[0] and "English" not in sent[0])
    translate.TARGET["code"] = "en"


def leaks():
    """Source characters left in a translation: what counts depends on the language asked for."""
    cases = [("en", "Hello 你好", True), ("fr", "Salut こんにちは", True), ("ja", "こんにちは、世界", False),
             ("ja", "안녕 world", True), ("zh", "你好，世界", False), ("zh", "こんにちは", True),
             ("ko", "안녕하세요", False), ("ko", "こんにちは", True), ("ar", "مرحبا 你好", True)]
    for code, text, leak in cases:
        expect(f"{code}: {text!r} {'holds' if leak else 'holds no'} source characters",
               bool(translate.leak_re(code).search(text)) == leak)
    expect("a name in an unspaced language is found inside a word; elsewhere as a word of its own",
           translate.says("ペッパーは魔女です", "ペッパー", "ja") and translate.says("Hello Pepper!", "Pepper", "en")
           and not translate.says("During", "Rin", "en"))
    expect("an inflected name is found by its stem (Russian: Перцу for Перец)",
           translate.says("Отдай это Перцу!", "Перец", "ru"))


def naming():
    p = cli.output_path("ch1", Path("/x"), target="fr")
    expect("the translation is NAME.CODE.cbz; English stays NAME.en.cbz",
           p.name == "ch1.fr.cbz" and cli.output_path("ch1", Path("/x"), None).name == "ch1.en.cbz")
    expect("each language has a job of its own; English's keeps its name",
           cli.job_mode("fast", None, "fr") == "fast-fr" and cli.job_mode("fast", None) == "fast"
           and cli.job_mode("quality", 3, "zh-Hant") == "quality3-zh-Hant")
    expect("NAME.CODE.cbz looks like one of our translations, but not in a language the app reads (a raw ch.ko.cbz)",
           languages.output_code("A.EN.cbz") == "en" and languages.output_code("a.fr.cbz") == "fr"
           and not any(map(languages.is_output, ("chapter.cbz", "ch.ja.cbz", "ch.ko.cbz", "ch.zh.cbz", "ch.zh-hant.cbz"))))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tiles = lettering(Path(tmp))
    asking()
    leaks()
    naming()
    if len(sys.argv) > 1 and tiles:
        w, h = tiles[0][1].shape[1], tiles[0][1].shape[0]
        cols = 5
        sheet = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h), "white")
        for i, (_, t) in enumerate(tiles):
            sheet.paste(Image.fromarray(t), ((i % cols) * w, (i // cols) * h))
        sheet.save(sys.argv[1])
        print("sheet:", sys.argv[1], [c for c, _ in tiles])
    print("languages test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
