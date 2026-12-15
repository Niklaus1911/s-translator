"""Other languages than English (languages.py): every language offered is lettered on a synthetic page in its own
font, direction and line breaking, with no character left out and nothing put back as the source; English is
lettered as before. Also: what the translators are asked, file names and job folders per language. No GPU, no
network (DeepSeek and Hy-MT2 are stand-ins). A language whose font isn't installed (./setup.sh --models=fonts), or
that needs FriBiDi on a system without it, is skipped from the lettering, and the test says so. Run from app/:
  .venv/bin/python -I tests/languages_test.py [SHEET.png]   (with SHEET.png: every language's balloon, to look at)
  .venv\\Scripts\\python.exe -I -X utf8 tests\\languages_test.py --check-lettering  (font checks only; no skips)
"""
import contextlib
import io
import os
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cli  # noqa: E402
import group  # noqa: E402
import pipeline  # noqa: E402
import languages  # noqa: E402
import runtime_os  # noqa: E402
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


def rtl_symbols(tmp, code, text):
    """A missing operator can't turn 2≠3 into 23, even between two ordinary words."""
    script = {"lang": code, "blocks": [{"files": ["00.png"], "text": text}]}
    measured = {}
    _, ps = letter.letter_page("p1", script, measured=measured, measure_only=True)
    canvas, layout = letter.letter_page("p1", script, measured=measured)
    with Image.open(tmp / "pages/p1.png") as original:
        expect(f"{code}: the whole original balloon stays when RTL lettering would lose a symbol",
               ps is None and len(layout) == 1 and layout[0]["kind"] == "source-kept"
               and layout[0].get("why") == "unsupported RTL glyph" and not layout[0]["lines"]
               and not layout[0]["tight"] and np.array_equal(np.asarray(canvas), np.asarray(original)))


def lettering(tmp):
    for m in (letter, group):
        m.DET, m.CROPS = tmp / "detect", tmp / "crops"
    letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
    erased = page(tmp, "p1")
    tiles = []
    for code, lg in languages.LANGS.items():
        if (why := lg.problem()):
            print(f"  skip {code}: {why}")
            skipped.append(code)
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
        if lg.rtl:
            rtl_symbols(tmp, code, lg.sample + " 2≠3")
    # Exercise the guard even on systems without Noto or FriBiDi. No fitting should be attempted.
    with patch.object(languages.Lang, "problem", return_value=None), \
            patch.object(letter, "font_chars", return_value={ord("2"), ord("3")}), \
            patch.object(letter, "fit", side_effect=AssertionError("partial RTL balloon reached fitting")):
        rtl_symbols(tmp, "ar", "2≠3")
    # (the rules alone, not the fonts: set without set_lang, which would refuse a language this system can't letter)
    lg = letter.LANG = languages.lang("ja")
    u = letter.units("「待って」と言った。OK、行こう！")
    expect("Japanese breaks between characters; closing marks and small kana stay with the one before, opening marks "
           "with the one after, a Latin word whole",
           [x[0] for x in u][:3] == ["「待っ", "て」", "と"] and ("OK、", "n", "c") in u
           and u[-1][0] == "う！" and lg.spaced is False)
    letter.LANG = languages.lang("bo")
    expect("Tibetan breaks between syllables, the last one without its mark too",
           [x[0] for x in letter.units("བོད་ཡིག་ ཡིན།")] == ["བོད་", "ཡིག་", "ཡིན།"]
           and [x[0] for x in letter.units("བོད་ཡིག")] == ["བོད་", "ཡིག"])
    letter.LANG = languages.lang("fa")
    expect("Persian and Hindi keep their zero-width joiners (they shape the word); English drops them as before",
           "\u200c" in "".join(t for t, _ in letter.drawable_runs("می\u200cروی", languages.NOTO / "NotoSansArabic.ttf"))
           and (setattr(letter, "LANG", languages.lang("en")) or
                "\u200c" not in "".join(t for t, _ in letter.drawable_runs("a\u200cb", letter.FONT))))
    letter.LANG = languages.lang("tr")
    expect("Turkish capitals keep the dotted İ", letter.parse_words("istanbul ılık")[0][0] == "İSTANBUL"
           and letter.parse_words("istanbul ılık")[1][0] == "ILIK")
    letter.LANG = languages.lang("ar")
    expect("right to left: no emphasis style (one run per line)",
           all(s == "n" for _, s in letter.parse_words("*مرحبا* يا")))
    letter.set_lang("en")
    return tiles


skipped = []


def without_raqm():
    """A system without FriBiDi (Pillow then has no raqm): the scripts that need shaping are refused, with why;
    the others are lettered without raqm's options."""
    keep = dict(languages._RAQM)
    languages._RAQM["ok"] = False
    shaped = [c for c in ("ar", "he", "hi", "bo") if languages.lang(c).fonts_present()]  # (a font missing: that
    plain = [c for c in ("fr", "ru", "ja") if languages.lang(c).fonts_present()]       # reason comes first)
    try:
        expect("without FriBiDi: Arabic, Hebrew, Hindi and Tibetan can't be lettered, and the reason says FriBiDi",
               all("FriBiDi" in (languages.lang(c).problem() or "") for c in shaped))
        letter.set_lang("fr")
        expect("...French, Russian and Japanese can, without raqm's options",
               all(languages.lang(c).problem() is None for c in plain) and letter.kw() == {})
        try:
            letter.set_lang("ar")
            refused = False
        except ValueError:
            refused = True
        expect("...and the letterer refuses Arabic rather than set it unshaped", refused)
    finally:
        languages._RAQM.clear()
        languages._RAQM.update(keep)
        letter.set_lang("en")


def shortening(tmp):
    """The shortening step never takes a shorter line that copied in source characters the longer one hadn't (the
    font can't draw them: they would be dropped from the balloon)."""
    translate.CROPS = tmp / "crops"
    d = tmp / "crops" / "s"
    d.mkdir(parents=True, exist_ok=True)
    (d / "boxes.json").write_text(json.dumps([{"file": "0.png", "box": [0, 0, 100, 50]}]))
    lay = [{"box": [0, 0, 100, 50], "tight": True, "size": 20, "page_size": 40}]
    answers = []
    translate.ds_chat = lambda *a, **k: {"text": answers.pop(0)}
    for code, longer, bad, good in (("pl", "Naprawdę tu przyszli i wywiesili listy gończe.",
                                     "Listy gończe z 이삼삼고곡!", "Wywiesili listy gończe."),
                                    ("en", "They really put up wanted posters all the way out here.",
                                     "Wanted posters of 이삼!", "Wanted posters, even here.")):
        translate.TARGET["code"] = code
        entry = {"translator": "deepseek-flash", "blocks": [{"files": ["0.png"], "src": "이걸 진짜 이삼삼고곡 붙여왔구나.",
                                                             "text": longer}]}
        answers[:] = [bad]
        with contextlib.redirect_stdout(io.StringIO()):
            n_bad = translate.shorten_page("s", entry, lay)
        kept = entry["blocks"][0]["text"] == longer
        answers[:] = [good]
        with contextlib.redirect_stdout(io.StringIO()):
            n_good = translate.shorten_page("s", entry, lay)
        expect(f"{code}: a shorter line with source characters is not taken; one without is",
               n_bad == 0 and kept and n_good == 1 and entry["blocks"][0]["text"] == good)
    translate.TARGET["code"] = "en"
    asked = []
    translate.ds_chat = lambda m, *a, **k: asked.append(m) or {"text": "Court."}
    entry = {"lang": "fr", "translator": "deepseek-flash", "blocks": [{"files": ["0.png"], "src": "x",
                                                                       "text": "Une phrase bien trop longue ici."}]}
    with contextlib.redirect_stdout(io.StringIO()):
        translate.shorten_page("s", entry, lay)
    expect("a French page is shortened in French even in a process asked for English (translate.py --shorten)",
           "French" in asked[0][0]["content"] and "current_text" in asked[0][1]["content"]
           and entry["blocks"][0]["text"] == "Court.")
    old = "おはようございます"
    block = {"files": ["0.png"], "src": "좋은 아침입니다", "text": old}
    with patch.object(translate, "chat", return_value=" \n ") as reply:
        n = translate.shorten_page("s", {"lang": "ja", "blocks": [block]}, lay)
    expect("Hy-MT2: a blank shorter reply keeps the original translation",
           reply.call_count == 1 and not n and block["text"] == old and "longer" not in block)


def mixed_balloons(tmp):
    d = tmp / "crops" / "mixed"
    d.mkdir(parents=True)
    (d / "boxes.json").write_text(json.dumps([{"file": f, "box": [0, i * 30, 100, i * 30 + 20]}
                                              for i, f in enumerate("abc")]))
    groups = [{"files": ["a", "b"]}, {"files": ["c"]}]
    for code, other, first, second, result in (("ko", "ja", "안녕", "ありがとう", "안녕 고마워"),
                                               ("ja", "ko", "こんにちは", "고마워", "こんにちは、ありがとう")):
        routed = {"a": {"lang": code, "text": first}, "b": {"lang": other, "text": second},
                  "c": {"lang": code, "text": first}}
        (d / "ocr_routed.json").write_text(json.dumps(routed))
        with patch.object(translate, "CROPS", tmp / "crops"), patch.object(translate, "ERASE", tmp / "erase"), \
                patch.dict(translate.TARGET, code=code), patch.dict(translate.BACKEND, name="hymt"), \
                patch.object(group, "group_blocks", return_value=groups), \
                patch.object(translate, "chat", return_value=json.dumps({"1": result})) as reply:
            a, b = translate.translate_page("mixed", {}, "", [])["blocks"]
        expect(f"{code}: only the mixed balloon goes to the translator, not the one already in the target",
               reply.call_count == 1 and second in reply.call_args.args[0] and a["text"] == result
               and not a.get("passthrough") and b["passthrough"] and b["text"] == first)


def exit_of(fn, *args):
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            fn(*args)
    except SystemExit as e:
        return e.code
    return None


class Reached(Exception):
    """The pipeline got past the options check (it would now load the models)."""


def resuming(tmp):
    """A job holds one language: resumed only into the language it was made for (else exit 3, as for the eraser);
    a job from before --to is English. A language that can't be lettered here stops the pipeline before any GPU
    work (exit 2)."""
    from PIL import Image
    clock = pipeline.Clock

    def stop():
        raise Reached
    pipeline.Clock = stop
    pages = tmp / "ch"
    pages.mkdir()
    Image.new("RGB", (64, 64), "white").save(pages / "001.png")
    sha = pipeline.sha256_of([str(pages)])

    def job(name, options):
        j = tmp / name
        (j / "progress").mkdir(parents=True)
        (j / ".pipeline-job").touch()
        base = {"art": "lama", "flux_steps": None, "translator": "deepseek", "think": False, "about": "",
                "format": "same", "private": False, "names": None, "script": None}
        page = {"stem": "001", "name": "001.png", "ext": ".png", "file": "001.png"}
        (j / "job.json").write_text(json.dumps({"sha256": sha, "options": base | options, "revs": pipeline.STEP_REVS,
                                                "pages": [page]}))
        return ["--job", str(j), "--resume", str(pages)]

    def run(*a):
        try:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                pipeline.main(list(a))
        except SystemExit as e:
            return e.code
        except Reached:
            return "reached"
        finally:
            translate.TARGET["code"] = "en"
    try:
        old = job("old", {})
        expect("a job from before --to resumes as English", run(*old) == "reached")
        expect("...and isn't resumed into French (exit 3)", run(*old, "--to", "fr") == 3)
        fr = job("fr", {"target": "fr"})
        expect("a French job resumes into French", run(*fr, "--to", "fr") == "reached")
        expect("...and isn't resumed into English (exit 3)", run(*fr) == 3)
        expect("Kazakh and Mongolian are DeepSeek's only: Hy-MT2 is refused by the pipeline (exit 2) and the command",
               run(str(pages), "--job", str(tmp / "kk"), "--to", "kk", "--translator", "hymt") == 2
               and run(str(pages), "--job", str(tmp / "mn"), "--to", "mn", "--translator", "hymt") == 2
               and "DeepSeek" in languages.lang("kk").problem(offline=True) and languages.lang("kk").problem() is None
               and exit_of(cli.parse, ["--offline", "--to", "kk", "ch.cbz"]) == 2
               and cli.parse(["--to", "kk", "ch.cbz"]).to == "kk")
        keep = dict(languages._RAQM)
        languages._RAQM["ok"] = False
        try:
            expect("a language that can't be lettered here stops the pipeline before any GPU work (exit 2)",
                   run(str(pages), "--job", str(tmp / "ar"), "--to", "ar") == 2)
        finally:
            languages._RAQM.clear()
            languages._RAQM.update(keep)
    finally:
        pipeline.Clock = clock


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
    expect("an inflected name is found by its stem (Russian: Перцу for Перец), but not in another word (первый)",
           translate.says("Отдай это Перцу!", "Перец", "ru") and not translate.says("Очень первый", "Перец", "ru"))
    expect("a name isn't found in a word it only starts like (French: Marie, marier); German's genitive s is fine",
           not translate.says("Je marche vite.", "Marie", "fr") and not translate.says("Elle va se marier !", "Marie", "fr")
           and translate.says("Peppers Hut", "Pepper", "de") and not translate.says("Pepperoni", "Pepper", "de")
           and translate.says("وبيبر هنا", "بيبر", "ar") and translate.says("Пепперге бер", "Пеппер", "kk"))
    expect("Slavic endings: Марию for Мария, Анне for Анна, Яне for Яна, Kokosową for Kokosowa; not Аннушка, "
           "nor верно for Вера",
           translate.says("Отдай Марию!", "Мария", "ru") and translate.says("Скажи Анне.", "Анна", "ru")
           and translate.says("Позвони Яне!", "Яна", "ru") and translate.says("Wybierz Kokosową", "Kokosowa", "pl")
           and not translate.says("Аннушка", "Анна", "ru") and not translate.says("Это верно!", "Вера", "ru")
           and translate.says("Да, Вера, это совершенно верно!", "Вера", "ru"))
    expect("Korean: a name with whatever joins it (페퍼는, 페퍼예요, 페퍼하고, 페퍼한테서) is found; not where it isn't",
           all(translate.says(x, "페퍼", "ko") for x in ("페퍼는 지금 어디에 있어?", "저는 페퍼예요.", "페퍼하고 같이 갈래?",
                                                       "페퍼한테서 온 편지야."))
           and not translate.says("어디 있어?", "페퍼", "ko"))
    expect("a Slavic name of two words, the last in a case (Гарри Поттера); Czech Marií; not Ян for Яна",
           translate.says("Где найти Гарри Поттера?", "Гарри Поттер", "ru") and not translate.says("Где Гарри?", "Гарри Поттер", "ru")
           and translate.says("Půjdu s Marií.", "Marie", "cs") and not translate.says("Ян пришёл", "Яна", "ru"))
    translate.TARGET["code"] = "fr"
    head = translate.hy_background("", [[{"text": "こんにちは", "en": "Bonjour"}]])
    translate.TARGET["code"] = "en"
    expect("Hy-MT2's earlier pages are labelled with the language asked for (French), English's as before",
           "(original → French)" in head[0] and "(original → English)" in translate.hy_background(
               "", [[{"text": "こんにちは", "en": "Hello"}]])[0])


def strangers(tmp):
    """A raw named like a translation into a language the app reads (ch.ja.cbz beside ch.cbz) is never written over:
    our translations carry a mark; the pipeline refuses before any GPU work; the apps' chapters say why."""
    import zipfile
    import chapters
    raw, mine = tmp / "ch.ja.cbz", tmp / "mine.ja.cbz"
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("1.png", b"x")
    with zipfile.ZipFile(mine, "w") as z:
        z.writestr("1.png", b"x")
        z.comment = languages.MARK + b" ja"
    expect("a raw named like a Japanese translation is a stranger; one of ours, or a French name, is not",
           languages.stranger(raw, "ja") and not languages.stranger(mine, "ja") and not languages.stranger(raw, "fr")
           and not languages.stranger(tmp / "none.ja.cbz", "ja"))
    opts = {**chapters.DEFAULT_OPTS, "target": "ja", "out_dir": ""}
    a = chapters.Chapter("ch.cbz", [str(tmp / "ch.cbz")], "ch", tmp, opts)
    b = chapters.Chapter("ch.ja.cbz", [str(raw)], "ch.ja", tmp, opts)
    c = chapters.Chapter("x.cbz", [str(tmp / "x.cbz")], "x", tmp, opts)
    longer = chapters.Chapter("x", [str(tmp / ("m" * 244 + ".cbz"))], "m" * 244, tmp, {**opts, "target": "zh-Hant"})
    expect("the apps: a translation whose file name would be too long is refused, not an error",
           "too long" in (chapters.out_problem(longer, [longer]) or ""))
    expect("the apps: ch.cbz into Japanese clashes with the chapter ch.ja.cbz, and alone with the raw itself",
           "ch.ja.cbz" in (chapters.out_problem(a, [a, b]) or "") and "ch.cbz" in (chapters.out_problem(b, [a, b]) or "")
           and "isn't one of our translations" in (chapters.out_problem(a, [a]) or "")
           and chapters.out_problem(c, [a, c]) is None)
    pages = tmp / "pg"
    pages.mkdir()
    from PIL import Image
    Image.new("RGB", (64, 64), "white").save(pages / "001.png")
    expect("the pipeline refuses to write over it (exit 2, before any GPU work)",
           exit_of(pipeline.main, [str(pages), "--job", str(tmp / "j"), "--to", "ja", "-o", str(raw)]) == 2)
    script = tmp / "fr.json"
    script.write_text(json.dumps({"001": {"lang": "fr", "blocks": [], "skipped": []}}))
    expect("the pipeline refuses a --script in another language than --to (before touching any job)",
           exit_of(pipeline.main, [str(pages), "--job", str(tmp / "js"), "--to", "ja", "--script", str(script)]) == 2
           and not (tmp / "js").exists())
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            translate.main(["--to", "fr", "--glossary", str(tmp / "missing.json"), "--out", str(tmp / "t.json")])
        opened = False
    except OSError:
        opened = True
    translate.TARGET["code"] = "en"
    expect("translate.py into French doesn't open the (English) glossary at all, and says so",
           not opened and "not used for French" in said.getvalue())
    def ours_zip(path, what):  # (a translation of ours: marked)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("1.png", what)
            z.comment = languages.MARK + b" ja"

    def what(path):
        return zipfile.ZipFile(path).read("1.png")
    tmp_cbz, new = tmp / "a.part", tmp / "new.ja.cbz"
    ours_zip(tmp_cbz, b"ours")
    languages.publish(tmp_cbz, new, "ja")
    ours_zip(tmp_cbz, b"ours again")
    try:
        languages.publish(tmp_cbz, raw, "ja")
        refused = False
    except FileExistsError:
        refused = True
    kept_aside = tmp_cbz.exists() and what(tmp_cbz) == b"ours again"
    languages.publish(tmp_cbz, mine, "ja")
    expect("a finished translation is put in place where none is, and over one of ours; never over a raw that "
           "turned up meanwhile (left as it was, the translation kept aside); no second name left on it",
           what(new) == b"ours" and refused and kept_aside and not tmp_cbz.exists() and what(mine) == b"ours again"
           and zipfile.ZipFile(raw).namelist() == ["1.png"] and new.stat().st_nlink == 1 and mine.stat().st_nlink == 1
           and not [f for f in tmp.iterdir() if f.name.endswith(".incoming")])
    import errno
    if runtime_os.WINDOWS:  # (no RENAME_EXCHANGE: publish moves the file there aside, review_regression_test)
        print("  skip swapping a raw back and a file turning up between the swaps: Linux's renameat2 only")
    else:
        real, calls = languages._renameat2, []

        def back_fails(x, y, flag):
            calls.append(flag)
            if flag == 2 and calls.count(2) == 2:
                raise OSError(errno.EIO, "I/O error")
            return real(x, y, flag)
        raw2 = tmp / "r2.ja.cbz"
        with zipfile.ZipFile(raw2, "w") as z:
            z.writestr("1.png", b"theirs")
        ours_zip(tmp_cbz, b"ours")
        languages._renameat2 = back_fails
        try:
            languages.publish(tmp_cbz, raw2, "ja", "the output file")
            said = ""
        except FileExistsError as e:
            said = str(e)
        finally:
            languages._renameat2 = real
        staged = [f for f in tmp.iterdir() if f.name.endswith(".incoming")]
        expect("...if swapping a raw back fails, it is kept under its staging name (the error says it), never deleted",
               "rename it back" in said and "r2" not in said and len(staged) == 1 and what(staged[0]) == b"theirs")
        staged[0].unlink()

        def another_turns_up(x, y, flag):  # (between the two swaps, yet another file replaces ours at the output)
            if flag == 2 and not calls2:
                calls2.append(1)
                real(x, y, flag)
                with zipfile.ZipFile(tmp / "late.zip", "w") as z:
                    z.writestr("1.png", b"late")
                os.replace(tmp / "late.zip", y)
                return
            return real(x, y, flag)
        calls2 = []
        raw3 = tmp / "r3.ja.cbz"
        with zipfile.ZipFile(raw3, "w") as z:
            z.writestr("1.png", b"theirs")
        ours_zip(tmp_cbz, b"ours")
        languages._renameat2 = another_turns_up
        try:
            languages.publish(tmp_cbz, raw3, "ja")
        except FileExistsError:
            pass
        finally:
            languages._renameat2 = real
        staged = [f for f in tmp.iterdir() if f.name.endswith(".incoming")]
        expect("...and a file that turned up between the swaps is kept under the staging name too, not deleted",
               what(raw3) == b"theirs" and len(staged) == 1 and what(staged[0]) == b"late")

    def unsupported(x, y, flag):
        raise OSError(errno.EINVAL, "Invalid argument")
    from unittest.mock import patch
    ours_zip(tmp_cbz, b"ours")
    fresh = tmp / "fresh.ja.cbz"
    with patch.object(languages, "_renameat2", unsupported):
        languages.publish(tmp_cbz, fresh, "ja")
    expect("a hard link can publish when rename flags are unavailable",
           what(fresh) == b"ours" and not tmp_cbz.exists())
    ours_zip(tmp_cbz, b"ours")
    blocked = tmp / "blocked.ja.cbz"
    with patch.object(languages, "_renameat2", unsupported), \
         patch.object(os, "link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")):
        try:
            languages.publish(tmp_cbz, blocked, "ja")
            refused = False
        except FileExistsError:
            refused = True
    expect("without rename flags or hard links, publishing keeps the temp archive",
           refused and what(tmp_cbz) == b"ours" and not blocked.exists())
    long_out = tmp / ("x" * 240 + ".ja.cbz")
    try:
        languages.publish(tmp_cbz, long_out, "ja")
    except FileNotFoundError:  # Windows without long paths: the folder and the name pass 260 characters together
        if not runtime_os.WINDOWS or len(str(long_out)) < 260:
            raise
        print("  skip a name near the file system's limit: the path passes Windows' 260 characters "
              "(LongPathsEnabled is off)")
    else:
        expect("...a name near the file system's limit is published too (the staging name is short)",
               what(long_out) == b"ours")


def runner_jobs(tmp):
    """The runner: each language a job of its own (attempts, output, report), English's named as before."""
    import runner
    f = tmp / "ch.cbz"
    f.write_bytes(b"x")
    expect("the runner's job for French is apart from English's, which keeps its name",
           runner.job_id(f, True, "fr") == runner.job_id(f, True) + "-fr" and runner.job_id(f, True).count("-") == 1)
    bad = []
    for text in ("null", "[]", '{"to": []}', '{"mode": null}', '{"vram": "big"}', '{"to": "xx"}', "{",
                 '{"mode": "quality", "flux_steps": 3.0}', '{"workers": 2.0}',
                 '{"translator": "hymt", "to": "mn"}'):
        (tmp / "runner.json").write_text(text)
        try:
            runner.settings(tmp)
            bad.append(text)
        except ValueError:
            pass
    (tmp / "runner.json").write_text('{"mode": "quality", "to": "en", "private": true, "workers": 4}')
    expect("the runner refuses settings it can't use, of any type, with a ValueError; good ones pass",
           not bad and runner.settings(tmp)["to"] == "en")
    # a job from before reports were taken at once resumes after another file's job took its report's name: it is
    # named anew, and the other report stays; a refused job (exit 5) gets its report
    import subprocess as sp

    class Done:
        def __init__(self, cmd, *a, **k):
            self.cmd = cmd

        def wait(self, *a):
            return 0 if self.cmd[0] == "bash" else 5

        def kill(self):
            pass
    root = tmp / "root"
    for d in ("inbox", "outbox", "work"):
        (root / d).mkdir(parents=True)
    cbz = root / "inbox" / "ch.cbz"
    cbz.write_bytes(b"pk")
    (root / "inbox" / "ch.json").write_text('{"to": "ja"}')
    work = root / "work" / runner.job_id(cbz, True, "ja")
    work.mkdir()
    (work / "output_name").write_text("ch.ja.cbz")
    other = root / "outbox" / "ch.ja.report.txt"
    other.write_text("ch.ja.cbz\noutput: ch.ja.en.cbz\n")
    popen = sp.Popen
    sp.Popen = Done
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_job(root, cbz)
    finally:
        sp.Popen = popen
    mine = root / "outbox" / "ch (2).ja.report.txt"
    expect("the runner: a resumed job never takes another file's report; a refused one gets its own",
           other.read_text().startswith("ch.ja.cbz\noutput") and mine.exists() and "refused" in mine.read_text()
           and (root / "failed" / "ch.cbz").exists())
    # a file of the same name but other content finished first under the name an older job had chosen: the older
    # job, resumed, takes new names; and a refused job's report never calls a file in the way its output
    cbz.write_bytes(b"pk, other pages")
    (root / "inbox" / "ch.json").write_text('{"to": "ja"}')
    work = root / "work" / runner.job_id(cbz, True, "ja")
    work.mkdir()
    (work / "output_name").write_text("x.ja.cbz")
    (root / "outbox" / "x.ja.cbz").write_bytes(b"another job's translation")
    (root / "outbox" / "x.ja.report.txt").write_text("ch.cbz\noutput: x.ja.cbz\n")

    class InTheWay(Done):
        def wait(self, *a):
            if self.cmd[0] != "bash":
                Path(self.cmd[self.cmd.index("-o") + 1]).write_bytes(b"a raw put there meanwhile")
                return 2
            return 0
    sp.Popen = InTheWay
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_job(root, cbz)
    finally:
        sp.Popen = popen
    new = root / "outbox" / "ch (3).ja.report.txt"  # (ch.ja and ch (2).ja are the first case's)
    expect("...an older job of a file of the same name takes new names; a refused job's report says so, even with a "
           "file where its output would be",
           (root / "outbox" / "x.ja.cbz").read_bytes() == b"another job's translation"
           and (root / "outbox" / "x.ja.report.txt").read_text().startswith("ch.cbz\noutput: x.ja.cbz")
           and new.exists() and "no output (refused" in new.read_text())
    # a name too long for its translation's (and its report's temp file) gets a short numbered one, never a stall
    long_cbz = root / "inbox" / ("n" * 244 + ".cbz")
    try:
        long_cbz.write_bytes(b"pk, long")
    except FileNotFoundError:  # Windows without long paths: no such file can be in the inbox at all
        if not runtime_os.WINDOWS or len(str(long_cbz)) < 260:
            raise
        print("  skip a name too long for its translation's: the path passes Windows' 260 characters "
              "(LongPathsEnabled is off)")
    else:
        (root / "inbox" / ("n" * 244 + ".json")).write_text('{"to": "zh-Hant"}')
        sp.Popen = Done
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run_job(root, long_cbz)
        finally:
            sp.Popen = popen
        expect("the runner: a name too long for its translation's gets a short one (no stall)",
               (root / "outbox" / "inbox file (1).zh-Hant.report.txt").exists())
    # settings beside an archive that can't be read or moved stay where they are: the archive still goes on
    a_cbz, a_json = root / "inbox" / "one.cbz", root / "inbox" / "one.json"
    a_cbz.write_bytes(b"pk")
    a_json.write_text("{}")
    (root / "inbox" / "one.zip").write_bytes(b"pk")
    a_json.chmod(0)
    try:
        runner.move_aside(a_cbz, root / "failed")
        moved = not a_cbz.exists()
    except OSError:
        moved = False
    finally:
        a_json.chmod(0o600)
    expect("the runner: an archive goes on even when its settings file can't be read", moved)
    expect("the runner's reports: English's as before, another language's with its code",
           runner.report_of(tmp / "ch.en.cbz", "en").name == "ch.report.txt"
           and runner.report_of(tmp / "ch.ja.cbz", "ja").name == "ch.ja.report.txt")


def naming():
    p = cli.output_path("ch1", Path("/x"), target="fr")
    expect("the translation is NAME.CODE.cbz; English stays NAME.en.cbz",
           p.name == "ch1.fr.cbz" and cli.output_path("ch1", Path("/x"), None).name == "ch1.en.cbz")
    expect("each language has a job of its own; English's keeps its name",
           cli.job_mode("fast", None, "fr") == "fast-fr" and cli.job_mode("fast", None) == "fast"
           and cli.job_mode("quality", 3, "zh-Hant") == "quality3-zh-Hant")
    expect("NAME.CODE.cbz looks like one of our translations, but not in a language the app reads (a raw ch.ko.cbz)",
           languages.output_code("A.EN.cbz") == "en" and languages.output_code("a.fr.cbz") == "fr"
           and not any(map(languages.is_output,
                           ("chapter.cbz", "ch.ja.cbz", "ch.ko.cbz", "ch.zh.cbz", "ch.zh-hant.cbz"))))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tiles = lettering(Path(tmp))
    without_raqm()
    if sys.argv[1:] == ["--check-lettering"]:
        # A partial font installation must not produce a passing Windows setup check.
        print(f"Lettering: {len(tiles)}/{len(languages.LANGS)} targets, skipped {skipped}, failed {fails}")
        return int(bool(fails or skipped) or len(tiles) != len(languages.LANGS))
    asking()
    leaks()
    naming()
    with tempfile.TemporaryDirectory() as tmp:
        shortening(Path(tmp))
        mixed_balloons(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        resuming(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp, patch.object(languages.Lang, "fonts_present", return_value=True):
        # The runner fixture mocks the pipeline and requires no font files.
        runner_jobs(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        strangers(Path(tmp))
    if len(sys.argv) > 1 and tiles:
        w, h = tiles[0][1].shape[1], tiles[0][1].shape[0]
        cols = 5
        sheet = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h), "white")
        for i, (_, t) in enumerate(tiles):
            sheet.paste(Image.fromarray(t), ((i % cols) * w, (i // cols) * h))
        sheet.save(sys.argv[1])
        print("sheet:", sys.argv[1], [c for c, _ in tiles])
    if skipped:
        print(f"lettering skipped for {len(skipped)} languages that can't be lettered on this system: {skipped}")
    print("languages test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
