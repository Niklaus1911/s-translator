"""OCR with automatic language routing: every crop is read once by Hayai (reads JA/KO/ZH/EN), the script of that
reading decides the language, and the crop is then read by the best engine for that language:
  ja -> CPT-flex unless empty;  ko / zh -> PaddleOCR-VL 1.6 (llama-server on :8081), Hayai on hard failure;
  mostly Latin -> keep Hayai's reading; only skip translation if it has no source-script letters.
The page language is the majority vote; a crop is routed on its own only when its script clearly says so
(a Japanese sound effect on a Korean page), because Hayai sometimes reads stylized hangul as kana.
Writes out/crops/<stem>/ocr_routed.json: {file: {"lang", "text", "alt", "engine"}}. Readings are cached per
engine in out/crops/<stem>/ocr_route_cache.json, keyed by the crop's box (crop file names are renumbered
whenever detection is re-run, so a name alone would hand one balloon another balloon's text).

Usage: .venv/bin/python -I ocr_route.py <stem> [<stem> ...]
"""
import json
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
sys.path.insert(0, str(ROOT))
CROPS = OUT_ROOT / "crops"


def script_counts(t):
    # Count the letters even in the width variants comics use. Compose jamo for the vote only:
    # the reading itself, including its spelling and typography, still goes to the translator.
    t = unicodedata.normalize("NFC", t)
    kana = sum((0x3040 <= ord(c) <= 0x30FF or 0xFF66 <= ord(c) <= 0xFF9D)
               and c.isalpha() and c not in "ーｰ" for c in t)
    hangul = sum(0xAC00 <= ord(c) <= 0xD7A3 or 0x3130 <= ord(c) <= 0x318F or
                 0x1100 <= ord(c) <= 0x11FF or 0xFFA0 <= ord(c) <= 0xFFDC for c in t)
    han = sum(0x3400 <= ord(c) <= 0x4DBF or 0x4E00 <= ord(c) <= 0x9FFF or 0xF900 <= ord(c) <= 0xFAFF for c in t)
    latin = sum((c.isascii() or 0xFF21 <= ord(c) <= 0xFF5A) and c.isalpha() for c in t)
    return {"ja": kana, "ko": hangul, "han": han, "en": latin}


def script_lang(t):
    """Dominant script of one reading (en means mostly Latin), or None without a clear reading."""
    c = script_counts(t)
    total = sum(c.values())
    if total == 0:
        return None
    if c["ko"] >= 0.3 * total:
        return "ko"
    if c["ja"] >= 1 and c["ja"] + c["han"] >= 0.5 * total:
        return "ja"  # any kana with Han -> Japanese (Chinese never uses kana)
    if c["han"] >= 0.5 * total:
        return "zh"
    if c["en"] >= 0.6 * total:
        return "en"
    return None


def hard_fail(t, lang):
    """A Paddle reading that is LaTeX or in the wrong script (measured on Korean: 5 of 18 small or stylized
    balloons came back as \\frac{..} or kana)."""
    if "\\(" in t or "\\frac" in t or "\\pi" in t:
        return True
    c = script_counts(t)
    letters = sum(c.values())
    if letters == 0:
        return True
    if lang == "ko":
        return c["ko"] < 0.6 * letters
    if lang == "zh":
        return c["han"] < 0.6 * letters or c["ja"] > 0
    return False


def load_json(f, default=None):
    """A JSON file, or default ({}) when it is missing or unreadable (a cache cut short by a crash or a hang)."""
    try:
        # Windows PowerShell may add a UTF-8 BOM to hand-edited skip.json.
        return json.loads(Path(f).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(f, obj):
    """Replace a JSON file whole (a temporary file, then a rename): a crash leaves the old version or the new."""
    tmp = Path(f).with_name(Path(f).name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, f)


BATCH = 32  # crops per call of an engine that reads several at once (Hayai: as fast as a whole page per call)


def not_text_crops(crops_dir):
    """The crops of one page that hold no text: those marked by hand in skip.json (art, signs, sound effects) and
    those the OCR found nothing in (ocr_routed.json, "not_text"). They are not grouped, translated or erased."""
    out = set(load_json(Path(crops_dir) / "skip.json", default=[]))
    return out | {f for f, r in load_json(Path(crops_dir) / "ocr_routed.json").items() if r.get("not_text")}


def reader(get):
    """cached(stem, engine, files, boxes) for route_page: readings of one engine for the given crops, from the
    box-keyed cache where possible; get(name) returns the engine (a callable on a PIL image; with .batch, on a
    list of them: the crops not read yet then go BATCH per call)."""
    def cached(stem, name, files, boxes):
        f = CROPS / stem / "ocr_route_cache.json"
        cache = load_json(f)
        eng_c = cache.setdefault(name, {})
        key = {x: ",".join(str(int(round(v))) for v in boxes[x]) for x in files}
        todo = {}  # box -> its first crop, for the boxes not read yet
        for x in files:
            if key[x] not in eng_c:
                todo.setdefault(key[x], x)
        todo = list(todo.values())
        if todo:
            eng = get(name)  # (a cache hit never asks for the engine)
            many = getattr(eng, "batch", None)
            step = BATCH if many else 1
            for i in range(0, len(todo), step):
                part = todo[i:i + step]
                ims = [Image.open(CROPS / stem / x).convert("RGB") for x in part]
                readings = many(ims) if many else [eng(ims[0])]
                if len(readings) != len(part):
                    raise ValueError(f"OCR engine {name!r} returned {len(readings)} readings for {len(part)} crops")
                for x, text in zip(part, readings):
                    eng_c[key[x]] = text.strip()
                write_json(f, cache)  # the readings kept as they arrive
        return {x: eng_c[key[x]] for x in files}
    return cached


def route(stems):
    from ocr_engines import ENGINES
    eng = {}

    def get(name):
        if name not in eng:
            eng[name] = ENGINES[name]()
        return eng[name]

    cached = reader(get)
    for stem in stems:
        try:
            route_page(stem, cached)
        except Exception as e:  # one page lost, not the run; what it already read stays in the cache
            print(f"{stem:<22} OCR routing FAILED ({type(e).__name__}: {e})", flush=True)


def route_page(stem, cached):
    """Route and read every crop of one page; writes out/crops/<stem>/ocr_routed.json."""
    bl = json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8"))
    files, boxes = [b["file"] for b in bl], {b["file"]: b["box"] for b in bl}
    hay = cached(stem, "hayai", files, boxes)
    langs = {x: script_lang(hay[x]) for x in files}
    votes = [langs[x] for x in files if langs[x] in ("ja", "ko", "zh")]
    # majority vote; a tie goes to the language met first in reading order (deterministic: a set's order
    # depends on per-process string hashing)
    page = Counter(votes).most_common(1)[0][0] if votes else "ja"
    out = {}
    need = {"ja": [], "ko": [], "zh": []}
    for x in files:
        c = script_counts(hay[x])
        own = langs[x]
        if own == "en":
            # A Latin majority ("STARTです", "BOSS님") isn't necessarily all English. Keep the
            # multilingual engine's reading as before, but don't leave the whole line untranslated.
            if c["ko"] or c["ja"]:
                own = "ko" if c["ko"] else "ja"
            elif c["han"]:
                own = page if votes else "zh"  # Han alone could also be kanji on a Japanese page
            out[x] = {"lang": own, "text": hay[x], "alt": "", "engine": "hayai"}
            continue
        strong = own is not None and own != page and sum(c.values()) >= 3 and (
            c["ko"] >= 0.8 * sum(c.values()) if own == "ko" else
            # kana must dominate: Hayai reads 儿 as ノレ on Chinese pages; real Japanese SFX are mostly kana
            c["ja"] >= max(2, 0.5 * (c["ja"] + c["han"] + c["ko"])) if own == "ja" else False)
        lang = own if strong else page
        out[x] = {"lang": lang}
        need[lang].append(x)
    r_ja = cached(stem, "cpt-flex", need["ja"], boxes) if need["ja"] else {}
    r_cjk = cached(stem, "paddle-vl-1.6", need["ko"] + need["zh"], boxes) if need["ko"] or need["zh"] else {}
    for x in files:
        lang = out[x]["lang"]
        if langs[x] == "en":
            continue  # already read by Hayai, including the mixed lines
        if lang == "ja" and not r_ja[x].strip() and hay[x]:
            # An empty primary reading is skipped even if the alternate had the whole utterance.
            out[x].update(text=hay[x], alt="", engine="hayai (cpt-flex empty)")
        elif lang == "ja":
            out[x].update(text=r_ja[x], alt=hay[x], engine="cpt-flex")
        else:
            p = r_cjk[x].replace("\n", " " if lang == "ko" else "")
            if hard_fail(p, lang):
                out[x].update(text=hay[x], alt=p, engine="hayai (paddle hard-failed)")
            else:
                out[x].update(text=p, alt=hay[x], engine="paddle-vl-1.6")
        # nothing to read: Hayai read nothing at all, and the text for the translator is one character at most
        # (CPT-flex can still answer: it made ロ of a drawn mouth, which was then erased and lettered "ROB" on the
        # face; or PaddleOCR-VL hard-failed and Hayai's empty reading stands in). Such a crop is not text: it stays
        # as drawn and out of the translation (not_text_crops, for group.py and erase.py)
        if not hay[x].strip() and sum(c.isalnum() for c in out[x]["text"]) <= 1:
            out[x]["not_text"] = True
    (CROPS / stem / "ocr_routed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n = {}
    for v in out.values():
        n[v["engine"]] = n.get(v["engine"], 0) + 1
    print(f"{stem:<22} page language {page}  {n}", flush=True)


if __name__ == "__main__":
    route(sys.argv[1:])
