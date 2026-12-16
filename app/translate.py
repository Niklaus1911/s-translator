"""Translate pages into English, or with --to CODE another language (languages.LANGS). Two backends (--backend,
default hymt):
  hymt      Hy-MT2-7B (Tencent, translation-only, local) on llama-server (http://127.0.0.1:8083, env MT_URL)
  deepseek  DeepSeek API (model from MODEL, key from DEEPSEEK_API_KEY, the API's address from DEEPSEEK_URL, default
            https://api.deepseek.com, or another provider's OpenAI-style base such as https://host/v1; all read from
            the repo's .env, real environment variables win). An LLM, so it gets a translator brief, both OCR
            readings of a balloon (to repair OCR errors) and the context as JSON. DS_THINK=1 turns on thinking mode
            (slower).

One request per page: the page's text blocks (automatic grouping, routed OCR) go in as a JSON object
{"1": ..., "2": ...} in reading order, with background information and an optional name list (Hy-MT2's
terminology mode). The background: an optional line about the series and, for DeepSeek, the chapter's earlier
pages (the last 8, at most 120 balloons: each balloon's source and the English it got, earlier()), so it can tell
who speaks to whom and who "she" is, and keep a voice or a term as earlier pages had it; Hy-MT2 gets the last 3 of
those pages (at most 40 balloons) and answers greedily (HY). Hy-MT2 retries bad values separately; if the JSON or
keys are wrong it retries every block. Sound effects and text already in English that the eraser kept are not translated.

Names within a chapter (DeepSeek): a page's reply also lists the names it used, {source name: English}; they go
into the page's entry ("names"), and a later page whose text holds one of them gets it with the name list, so a
name keeps the English it got first (a city was "Kemo" on page 1 and "Kokomona" from page 3, with a page between
that doesn't mention it).

Usage:
  translate.py --out out/translate/<run>.json [--backend hymt|deepseek] [--glossary names.json] [--about "..."] stem ...
  translate.py --shorten out/translate/<run>.json <letter output dir>
      re-translates the blocks the letterer flagged "tight" with a character budget (shorter wording)
"""
import contextlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
sys.path.insert(0, str(ROOT))
import runtime_os  # noqa: E402
from model_runtime import open_model_url  # noqa: E402
CROPS = OUT_ROOT / "crops"
ERASE = OUT_ROOT / "erase"
URL = os.environ.get("MT_URL", "http://127.0.0.1:8083")
PARAMS = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05, "seed": 0}  # model card values
# Hy-MT2's settings (the benches take HY='{...}'). greedy: always the likeliest token, not the model card's sampling;
# earlier: the last N pages' source and English as background (at most `lines` balloons), 0 for the previous page's
# English only. Measured on eval_bench.py's harder sets: 5% fewer errors on held-out chapters, 22% on the dev ones
# (FINDINGS, "Offline: greedy, and the earlier pages")
HY = {"greedy": True, "earlier": 3, "lines": 40, "chars": 3000}  # chars: the earlier lines' length, at most
BACKEND = {"name": "hymt"}
TARGET = {"code": "en"}  # the language translated into (languages.LANGS; --to, pipeline.py's --to)
# the source scripts, which the comic fonts have no glyphs for: kana, CJK ideographs, Hangul syllables, and also Hangul
# jamo (ㅋㅋㅋ), CJK punctuation (「」。〜), half-width kana and Hangul
CJK = re.compile(r"[\u1100-\u11ff\u3000-\u303f\u3040-\u30ff\u3130-\u318f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
                 r"\uf900-\ufaff\uff65-\uffdc]")


def target():
    import languages
    return languages.lang(TARGET["code"])


# the source scripts by kind, for what a translation may not keep: Japanese kana, Hangul, Han characters, and the
# punctuation and half-width forms only these three use
KANA, HANGUL, HAN = r"\u3040-\u30ff\uff65-\uff9f", r"\u1100-\u11ff\u3130-\u318f\uac00-\ud7af\uffa0-\uffdc", \
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
KANA_ONLY = r"\u3040-\u30fa\u30fd-\u30ff\uff66-\uff9f"  # (kana without ・ and ー, which Chinese and Korean use too)
_LEAKS = {}


def missing_han(code):
    """The Han characters the language's lettering font has no glyph for, as a regex class body ("" when the font
    can't be read): one kept in a form the font lacks (陈 into Japanese) would be dropped by the letterer."""
    import languages
    try:
        from fontTools.ttLib import TTFont
        with TTFont(languages.lang(code).font, fontNumber=0, lazy=True) as font:
            have = font.getBestCmap()
    except Exception:
        return ""
    out, start = [], None
    for lo, hi in ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)):
        for c in range(lo, hi + 2):
            if c <= hi and c not in have:
                start = c if start is None else start
            elif start is not None:
                out.append(f"\\u{start:04x}-\\u{c - 1:04x}" if c - 1 > start else f"\\u{start:04x}")
                start = None
    return "".join(out)


def leak_re(code=None):
    """The source characters a translation into this language may not keep: for English and every language not
    written in them, all of CJK (translate.CJK); for Japanese, Hangul (kanji and kana are its own); for Chinese,
    kana and Hangul; for Korean, kana (Hanja are Korean too); and for these, the Han characters their font lacks."""
    code = code or TARGET["code"]
    if code not in _LEAKS:
        _LEAKS[code] = (re.compile(f"[{HANGUL}{missing_han(code)}]") if code == "ja" else
                        re.compile(f"[{KANA_ONLY}{HANGUL}{missing_han(code)}]") if code in ("zh", "zh-Hant", "yue") else
                        re.compile(f"[{KANA_ONLY}{missing_han(code)}]") if code == "ko" else CJK)
    return _LEAKS[code]


def fix_cjk(stem, blocks, glossary, about, previous, names=None):
    """A translation that still holds Chinese, Japanese or Korean characters (Hy-MT2 once wrote "born with this体质")
    would be lettered as missing-glyph boxes: the block is translated again on its own, and if characters remain
    they are removed and the block is flagged. -> the names the blocks asked again listed (DeepSeek)."""
    found = {}
    for i, b in enumerate(blocks):
        t = b.get("text")
        if not t or b.get("passthrough") or not leak_re().search(t):
            continue
        answered = False
        try:
            if BACKEND["name"] == "deepseek":
                out, more = ds_translate(stem, blocks, {"1": i}, glossary, about, previous, names)
                new, answered = out.get("1", t), "1" in out
                for k, v in more.items():
                    found.setdefault(k, v)
            else:
                new = chat(terminology(glossary, b["src"]) + f"Translate the following text into {target().name}. Note "
                           "that you should only output the translated result without any additional explanation:\n\n"
                           + b["src"])
                answered = True
        except RuntimeError:
            new = t
        if leak_re().search(new):
            new = re.sub(r"\s{2,}", " ", leak_re().sub("", new)).strip()
            b["cjk_removed"] = True
            if not answered and not re.search(r"\w", new):
                # asked again, no answer came (the request failed, or the balloon was left out): a failed balloon,
                # which resume asks again, not "no English" kept for good
                print(f"{stem}: asked again for {b['files']}, no answer", flush=True)
                del b["text"]
                b["skip"] = "translation failed: asked again for English, no answer"
                continue
        print(f"{stem}: CJK characters in the English of {b['files']}: {t!r} -> {new!r}", flush=True)
        b["text"] = new
    return found
USAGE = {"requests": 0, "prompt": 0, "cache_hit": 0, "completion": 0, "seconds": 0.0}


PROVIDER = ("DEEPSEEK_URL", "DEEPSEEK_API_KEY", "MODEL")  # the .env lines that say where translations go
DEFAULT_URL, DEFAULT_MODEL = "https://api.deepseek.com", "deepseek-flash"


def env_path():
    return ROOT.parent / ".env"


def env_lines(strict=False):
    """The repo's .env as lines ([] when there is none). strict: a file that can't be read, or isn't UTF-8 text,
    raises (OSError, UnicodeDecodeError) instead of counting as none (before it is written again)."""
    try:
        return env_path().read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError):
        if strict:
            raise
        return []


def env_name(line):
    """The variable a .env line sets ("" for a comment, a blank line or no assignment)."""
    k, eq, _ = line.strip().partition("=")
    return "" if not eq or line.strip().startswith("#") else k.strip().removeprefix("export ").strip()


def env_values(lines=None):
    """{name: value} of .env: for each name its first assignment that has a value (an empty one sets nothing)."""
    out = {}
    for line in env_lines() if lines is None else lines:
        k, v = env_name(line), line.partition("=")[2].strip().strip("'\"").strip()
        if k and v and k not in out:
            out[k] = v
    return out


def load_env():
    """The repo's .env into the environment (never printed). A variable the environment already gives a value wins;
    an empty one doesn't (as provider_settings reads them)."""
    for k, v in env_values().items():
        if not os.environ.get(k, "").strip():
            os.environ[k] = v


def check_url(url):
    """An API address that can be given the key: one line, https, a host, no user, query or fragment.
    -> the address without a trailing slash; ValueError otherwise."""
    url = url.strip()
    if not url or any(c.isspace() or not c.isprintable() for c in url):
        raise ValueError("the address is one line without spaces")
    try:
        u = urllib.parse.urlsplit(url)
        host, _ = u.hostname, u.port
    except ValueError:
        raise ValueError("the address isn't a valid URL") from None
    if u.scheme != "https" or not host:
        raise ValueError("the address must start with https:// and name a host (the key is sent to it)")
    if u.username or u.password or u.query or u.fragment:
        raise ValueError("the address takes no user name, ? or #")
    return url.rstrip("/")


def provider_settings():
    """The DeepSeek-compatible API as a process here reads it: each setting from the environment where it has a
    value, else .env's first value, else the default. {"url", "key", "model", "from_env": the names the environment
    sets, "file": .env's values}. Holds the key: never show it (chapters.provider gives the apps a yes or no)."""
    have = env_values()
    pick = lambda k, default="": os.environ.get(k, "").strip() or have.get(k, "") or default  # noqa: E731
    return {"url": pick("DEEPSEEK_URL", DEFAULT_URL), "key": pick("DEEPSEEK_API_KEY"),
            "model": pick("MODEL", DEFAULT_MODEL), "from_env": [k for k in PROVIDER if os.environ.get(k, "").strip()],
            "file": {k: v for k, v in have.items() if k in PROVIDER}}


IN_USE = {}  # the provider this process sends its requests to, once resolved (ds_provider)


def ds_provider():
    """The endpoint, key and model this process's requests go with: resolved at its first request and kept, so a
    provider changed while a chapter runs is used from the next chapter on, never in part (a new address with the
    old key). RuntimeError without a key, or with an address that can't be given it."""
    if not IN_USE:
        load_env()  # (the other variables .env may hold, DS_THINK and the like)
        s = provider_settings()
        if not s["key"]:
            raise RuntimeError("DeepSeek has no key: DEEPSEEK_API_KEY in the repo's .env")
        IN_USE.update(endpoint=ds_endpoint(s["url"]), key=s["key"], model=s["model"])
    return IN_USE


DS_SYSTEM = """You translate manga, manhwa and manhua into English at the quality of a professional release.
You get one page as JSON: the text of each speech balloon or caption in reading order (read by OCR), sometimes
a second OCR reading, plus context: the chapter's earlier pages with the English they were given. Answer with
JSON only: {"1": "English", "2": "English", ..., "names": {...}} with exactly the same keys as "balloons", and
"names".

How to translate:
- Natural, idiomatic spoken English, the way a good published comic translation reads. Match each speaker's
  tone (casual, polite, rough, childish) and keep jokes and wordplay working in English.
- Balloons have a fixed size: prefer concise wording to literal, wordy renderings. Never merge or split
  balloons; every key gets its own line, never an empty one: text that needs no translation (a file name, a
  number, a sound already in English) is given as it is, with any words in it translated.
- The source comes from OCR and can contain misread or doubled characters and missing spaces. "alt", when
  given, is a second engine's reading of the same balloon: use both readings and the context to work out what
  was really written. Fix obvious OCR errors silently; never translate an OCR error literally.
- Context: "earlier_pages" holds the pages before this one, oldest first: each balloon's source "text" and the
  "en" it was given. This page goes on from them. Use them to work out who is speaking, to whom, and who a
  "he", "she", "they" or a left-out subject is, and to keep each character's voice. Use the English that earlier
  pages gave a name, term or recurring phrase. Translate only "balloons"; earlier pages are never answered again.
- Names: use "name_list" exactly when given: it holds the reader's own names and the ones used earlier in this
  chapter. Otherwise romanize consistently (Hepburn for Japanese, Revised Romanization for Korean, pinyin for
  Chinese), given name first, and keep the same English for a name or term as earlier pages. Drop
  honorifics unless they carry meaning.
- "names": the proper names in this page's balloons (people, places, groups, named techniques and things), as
  {"the name as the source writes it, without honorific": "the English you used for it"}; {} when there is none.
- Short sounds and interjections in balloons become natural English ones (e.g. Ah, Huh?, Eek!, Phew...).
- Mark a stressed word with *asterisks* only when the source clearly stresses it.
- Keep "..." for trailing or hesitant speech and "!?" where the source has it. No quotation marks around a
  whole balloon. No notes or explanations."""


DS_OTHER = """You translate manga, manhwa and manhua into {L} at the quality of a professional release.
You get one page as JSON: the text of each speech balloon or caption in reading order (read by OCR), sometimes
a second OCR reading, plus context: the chapter's earlier pages with the {L} they were given. Answer with
JSON only: {{"1": "{L}", "2": "{L}", ..., "names": {{...}}}} with exactly the same keys as "balloons", and
"names".

How to translate:
- Natural, idiomatic spoken {L}, the way a good published comic translation into {L} reads. Match each
  speaker's tone (casual, polite, rough, childish) and keep jokes and wordplay working in {L}.
- Balloons have a fixed size: prefer concise wording to literal, wordy renderings. Never merge or split
  balloons; every key gets its own line, never an empty one: text that needs no translation (a file name, a
  number, a sound already in {L}) is given as it is, with any words in it translated.
- The source comes from OCR and can contain misread or doubled characters and missing spaces. "alt", when
  given, is a second engine's reading of the same balloon: use both readings and the context to work out what
  was really written. Fix obvious OCR errors silently; never translate an OCR error literally.
- Context: "earlier_pages" holds the pages before this one, oldest first: each balloon's source "text" and the
  {L} it was given (under "en"). This page goes on from them. Use them to work out who is speaking, to whom, and
  who a "he", "she", "they" or a left-out subject is, and to keep each character's voice. Use the {L} that
  earlier pages gave a name, term or recurring phrase. Translate only "balloons"; earlier pages are never
  answered again.
- Names: use "name_list" exactly when given: it holds the names used earlier in this chapter. Otherwise write
  each name as an official {L} edition would, in {L}'s own script, and keep the same {L} for a name or term as
  earlier pages. Drop honorifics unless they carry meaning.
- "names": the proper names in this page's balloons (people, places, groups, named techniques and things), as
  {{"the name as the source writes it, without honorific": "the {L} you used for it"}}; {{}} when there is none.
- Short sounds and interjections in balloons become natural {L} ones.
- Mark a stressed word with *asterisks* only when the source clearly stresses it.
- Use {L}'s own punctuation. Keep "..." for trailing or hesitant speech. No quotation marks around a whole
  balloon. No notes or explanations."""


def ds_system():
    """DeepSeek's brief for the language asked for: English's is DS_SYSTEM, word for word."""
    return DS_SYSTEM if TARGET["code"] == "en" else DS_OTHER.format(L=target().name)


CLOSED_EARLY = re.compile(r'"\s*\]\s*(,\s*"?names"?\s*:)')
NAMES_AFTER = re.compile(r'\s*,?\s*(?:\{\s*)?"?names"?\s*:\s*')


def unambiguous(pairs):
    """Model JSON with the same key twice has no safe answer (json.loads would silently keep the last).
    A bad nested names object is ignored without losing the balloons."""
    obj = dict(pairs)
    return obj if len(obj) == len(pairs) else None


_SURROGATE = re.compile(r"[\ud800-\udfff]")


def model_text(value):
    """JSON parsers accept escaped lone surrogates, but saved translations must be valid UTF-8."""
    return value.strip() if isinstance(value, str) and not _SURROGATE.search(value) else ""


def reply_object(content):
    """A reply's JSON. JSON mode still sends some that don't parse, nearly always one slip: the balloons' object
    closed before "names" ('"12": "Splash"}, "names": {...}}', with "]" for "}", or "names" unquoted or in a
    second object). Only that is read: the object, then whole names and nothing after them but the closing "}"; a
    balloon it lacks is asked again by ds_translate. Anything else raises json.JSONDecodeError (retried by
    ds_chat)."""
    try:
        return json.loads(content, object_pairs_hook=unambiguous)
    except json.JSONDecodeError:
        dec = json.JSONDecoder(object_pairs_hook=unambiguous)
        fixed = CLOSED_EARLY.sub(r'"}\1', content, count=1)
        obj, end = dec.raw_decode(fixed)
        m = NAMES_AFTER.match(fixed, end)
        if not isinstance(obj, dict) or "names" in obj or not m:
            raise
        names, end = dec.raw_decode(fixed, m.end())
        if not isinstance(names, dict) or fixed[end:].strip() not in ("", "}"):
            raise
        return {**obj, "names": names}


def ds_endpoint(url=None):
    """The chat completions URL: the address (default provider_settings') + /chat/completions, unless it ends so.
    RuntimeError for an address check_url refuses: the key goes in every request."""
    try:
        url = check_url(provider_settings()["url"] if url is None else url)
    except ValueError as e:
        raise RuntimeError(f"DEEPSEEK_URL: {e}") from None
    return url if urllib.parse.urlsplit(url).path.endswith("/chat/completions") else url + "/chat/completions"


# The pipeline can lose the device while translating a page. Keep it local to that
# lane and its nested requests (including a second ask for missing balloons or residual CJK).
_request_stop = ContextVar("request_stop", default=None)


class RequestsStopped(Exception):
    """Not a provider error: leave the page unmarked for resume."""


@contextlib.contextmanager
def stop_requests_on(event):
    token = _request_stop.set(event)
    try:
        yield
    finally:
        _request_stop.reset(token)


def ds_chat(messages, max_tokens=8192, tries=4):
    """One DeepSeek completion in JSON mode -> parsed object (reply_object). Connection errors, timeouts, 429/5xx,
    blank replies (JSON mode returns blanks when its output was not valid JSON) and replies that don't parse are
    retried; other 4xx fail at once."""
    use = ds_provider()
    body = {"model": use["model"], "messages": messages, "max_tokens": max_tokens,
            "stream": False, "response_format": {"type": "json_object"},
            "thinking": {"type": "enabled" if os.environ.get("DS_THINK") else "disabled"}}
    if os.environ.get("DS_THINK"):
        body["reasoning_effort"] = os.environ.get("DS_EFFORT", "high")
    url, last = use["endpoint"], None
    stop = _request_stop.get()
    for k in range(tries):
        t = time.time()
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": "s-translator",
                                                  "Authorization": "Bearer " + use["key"]})
            if stop is not None and stop.is_set():
                raise RequestsStopped
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.load(r)
            u = j.get("usage", {})
            USAGE["requests"] += 1
            USAGE["prompt"] += u.get("prompt_tokens", 0)
            USAGE["cache_hit"] += u.get("prompt_cache_hit_tokens", 0)
            USAGE["completion"] += u.get("completion_tokens", 0)
            USAGE["seconds"] += time.time() - t
            content = (j["choices"][0]["message"].get("content") or "").strip()
            if content:
                reply = reply_object(content)
                if isinstance(reply, dict):
                    return reply
                last = "reply is not a JSON object"
            else:
                last = "blank reply"
        except urllib.error.HTTPError as e:
            if e.code != 429 and 400 <= e.code < 500:
                raise RuntimeError(f"DeepSeek rejected the request (HTTP {e.code}): "
                                   f"{e.read().decode(errors='replace')[:200]}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, UnicodeError,
                KeyError, IndexError, TypeError, AttributeError) as e:
            last = e
        if k < tries - 1:
            delay = 2 * (k + 1)
            if stop is None:
                time.sleep(delay)
            elif stop.wait(delay):
                raise RequestsStopped
    raise RuntimeError(f"DeepSeek request failed {tries} times: {last}")


def name_list(names, glossary, text):
    """What a page gets as "name_list": the owner's list whole and, of the names earlier pages used, only the ones
    in this page's text; the owner's English wins. (Sent whole, the earlier names coloured the rest: after
    Japanese pages, a Chinese page's 天羽山 came out as "Tenba Mountain" in 5 runs of 5.)"""
    return {**{k: v for k, v in (names or {}).items() if k in text}, **glossary}


INFLECTED = ("ru", "uk", "pl", "cs")  # Slavic: a name changes its ending (Перец, Перцу; Мария, Марию)
SUFFIXED = ("ko", "kk", "mn", "mr", "bn", "gu", "te", "ta")  # an ending joins the name (페퍼는, Пепперге, पेपरला)
VOWELS = set("аеёиоуыэюяіїєaeiouyąęóáéíúůýě")
ENDINGS = {*"аеиоуыюяьіїєaeiouyąęýíěé", "ой", "ою", "ей", "ею", "ом", "ем", "ём", "ам", "ям", "ами", "ями", "ах",
           "ях", "ов", "ев", "ого", "ему", "ому", "ові", "еві", "ie", "em", "om", "owi", "ego", "emu", "ou", "ovi",
           "iem", "ów", "ach", "ami", "ům", "ech", "ách", "ích", "ám", "ím", "ým", "єю"}
SOFT = {"t": "c", "d": "dz", "r": "rz", "ł": "l", "k": "c", "g": "dz"}  # (Polish: Agata, Agacie; Pepper, Pepperze)
MARKS = re.compile(r"[\u0591-\u05c7\u064b-\u065f\u0670]")  # (Hebrew points, Arabic harakat: written or not)
VIRAMA = "\u094d\u09cd\u0acd\u0bcd\u0c4d"  # (a name ending in one takes its ending in the vowel: பெப்பர், பெப்பருக்கு)

def _slavic_word(word, name, caps):
    """A word of a line is this (one-word) name in a Slavic case: the name itself, or with a case ending; or its stem
    with one (the last vowel off, Мари-ю, Ян-е; a vowel dropped before the last letter, Перц-у). A name is
    capitalized ("верно" is no Вера) unless the whole line is in capitals."""
    if not (word[:1].isupper() or caps):
        return False
    w, n = word.lower(), name.lower()
    if w == n or (w.startswith(n) and w[len(n):] in ENDINGS) or (n.endswith("ia") and w == n[:-1]):
        return True
    stems = ([n[:-1]] if (n[-1:] in VOWELS or n[-1:] in "йь") and len(n) >= 3 else []) \
        + ([n[:-2] + n[-1]] if len(n) >= 5 else []) \
        + ([n[:-2] + SOFT[n[-2]]] if n[-1:] in VOWELS and n[-2:-1] in SOFT and len(n) >= 4 else []) \
        + ([n[:-1] + SOFT[n[-1]]] if n[-1:] in SOFT and len(n) >= 3 else [])
    return any(w.startswith(st) and w[len(st):] in ENDINGS for st in stems)


def says(line, name, code=None):
    """Whether a translated line holds a name: in English, and most languages, as a word of its own ("Rin", not the
    middle of "During"; "Marie", not "marier"); in a language written without spaces, or right to left (Arabic and
    Hebrew join a word like "and" to it), anywhere; in German also with a genitive s (Peppers); in a language that
    joins its endings to a name (SUFFIXED: Korean's particles and copula, 페퍼는, 페퍼예요) at a word's start, any
    ending (페퍼로니 counts too: a name found where it isn't keeps a line long, one missed could be lost); in a
    Slavic one word by word, each in a case (_slavic_word: Гарри Поттера, Марию, Marií, Перцу; not "верно" for
    Вера, nor Ян for Яна)."""
    code = code or TARGET["code"]
    if code != "en":
        import languages
        lg = languages.LANGS.get(code)
        if lg is not None and (not lg.spaced or lg.rtl):
            if lg.rtl:
                line, name = MARKS.sub("", line), MARKS.sub("", name)
            return name.lower() in line.lower()
        end = {"de": "s?", "nl": "s?", "id": "(?:lah|nya|kah|pun)?", "ms": "(?:lah|nya|kah|pun)?"}.get(code, "")
        if re.search(rf"(?<!\w){re.escape(name)}{end}(?!\w)", line, re.I):
            return True
        if code in SUFFIXED:
            return re.search(rf"(?<!\w){re.escape(name.rstrip(VIRAMA) or name)}", line, re.I) is not None
        if code in INFLECTED:
            words, parts, caps = re.findall(r"\w+", line), re.findall(r"\w+", name), line.isupper()
            return bool(parts) and any(all(_slavic_word(words[i + k], parts[k], caps) for k in range(len(parts)))
                                       for i in range(len(words) - len(parts) + 1))
        return False
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line, re.I) is not None


def used_names(found, text, english):
    """The names a reply lists, {source name: English}, kept only where both are on the page: the name in the text
    that was sent and its English in a balloon. Whatever else comes back (a guess, a name the English left out,
    a whole sentence, no list at all) is dropped: later pages get the list as the spelling to use."""
    if not isinstance(found, dict):
        return {}
    said = " ".join(english.values())
    out = {}
    for k, v in found.items():
        k, v = model_text(k), model_text(v)
        if k and v and len(k) <= 24 and len(v) <= 48 and CJK.search(k) and k in text and says(said, v):
            out[k] = v
    return out


def failed(entry):
    """Whether a page's translation failed, whole (an "error") or in part (a balloon left untranslated): the pipeline
    fails such a page, and it is neither context nor a source of names for the chapter."""
    return "error" in entry or any(str(b.get("skip", "")).startswith("translation failed")
                                   for b in entry.get("skipped", []))


def remember(names, entry):
    """Adds a translated page's names to the chapter's list (in place): a name keeps the English it got first."""
    for k, v in (entry.get("names") or {}).items():
        names.setdefault(k, v)


HONORIFICS = ("様", "さま", "さん", "ちゃん", "くん", "先生", "先輩", "님", "씨")  # (not 君, 殿, 氏: they end names too)


def learn(path, names):
    """A series' memory: the names a chapter used that its names glossary doesn't hold yet are added to it, so the
    next chapter with that glossary spells them the same (the owner's choice, 2026-12-14; FINDINGS, "Names from
    chapter to chapter"). What the glossary holds is never changed: a spelling is fixed in the file. A name with an
    honorific ("ワサビ様": "Lord Wasabi") is not learned: its English carries a guess (Lord or Lady) the whole series
    would keep (ワサビ様 was "Wasabi", "Wasabi-sama", "Master Wasabi" or "Lord Wasabi" from run to run). The
    glossaries that ship with the app (app/glossaries) are left alone, and so is a file that isn't a glossary (a
    JSON object of strings).
    -> the names added {source: English}; OSError if the file can't be written (it is then as it was)"""
    p = Path(path).expanduser().resolve()
    if p.parent == (ROOT / "glossaries").resolve():  # (never locked either: on Windows the lock is a file there)
        return {}
    with glossary_lock(p):
        have = learnable(p)  # read again: it may have been edited while the chapter ran
        new = {k: v for k, v in names.items() if have is not None and k not in have and not k.endswith(HONORIFICS)}
        if new:
            write_glossary(p, {**have, **new})
    return new


def would_learn(path, names):
    """What learn would add to this glossary now (read without its lock: pipeline.py records them first)."""
    have = learnable(Path(path).expanduser().resolve())
    return {} if have is None else {k: v for k, v in names.items() if k not in have and not k.endswith(HONORIFICS)}


def learnable(p):
    """A glossary learn may add to, as it is now, or None: one that ships with the app, isn't there, or isn't a
    glossary (a JSON object of strings: some other JSON file chosen by mistake is only read, never written)."""
    if p.parent == (ROOT / "glossaries").resolve():
        return None
    try:
        have = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return have if isinstance(have, dict) and all(isinstance(v, str) for v in have.values()) else None


@contextlib.contextmanager
def glossary_lock(path):
    """Held while a names glossary is read and written again (learn; the apps' saves, chapters.fix_names and the
    web app's editor), so a chapter that learns names and a save made meanwhile don't undo each other. The lock is
    on the file's folder: the file itself is replaced whole. OSError if the folder can't be opened."""
    with runtime_os.folder_lock(Path(path).parent):
        yield


def write_glossary(p, names):
    """A names glossary written whole or not at all, keeping the file's permissions. The temporary file is one this
    call made (a new name, created exclusively): only that one is ever removed, never a file someone else left."""
    import tempfile
    fd, name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=p.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(names, ensure_ascii=False, indent=1))
        os.chmod(tmp, p.stat().st_mode & 0o777)
        runtime_os.replace(tmp, p)
    finally:
        if tmp.exists():
            if runtime_os.WINDOWS:  # (a read-only glossary's copy: Windows won't delete it as it is)
                os.chmod(tmp, 0o600)
            tmp.unlink()


EARLIER_PAGES, EARLIER_LINES = 8, 120  # a page's context: at most this many earlier pages, and balloons in them


def earlier(entries):
    """A page's context from the chapter's script entries before it (in order; not a page whose translation
    failed): the last EARLIER_PAGES pages, and at most EARLIER_LINES balloons of them, oldest first, each page a
    list of {"text": source, "en": English} (empty for a page without text). The English is what the page got
    first: a line the shortening step made shorter (on a resume after it) gives its "longer" one."""
    out, room = [], EARLIER_LINES
    for e in reversed(entries[-EARLIER_PAGES:]):
        if room <= 0:
            break
        lines = [{"text": b["src"], "en": b.get("longer") or b["text"]} for b in e.get("blocks", [])
                 if b.get("src") and b.get("text")]
        out.insert(0, lines[-room:] if lines else [])
        room -= len(lines)
    return out


def hy_background(about, previous):
    """Hy-MT2's [Background Information], as lines: the series line, and the last HY["earlier"] pages' source and
    English (at most HY["lines"] balloons), or with HY["earlier"] 0 the previous page's English (as before
    2026-12-14)."""
    out = [about] if about else []
    if HY["earlier"]:
        lines = [f"{x['text']} → {x['en']}" for page in previous[-HY["earlier"]:] for x in page][-HY["lines"]:]
        while lines and sum(len(x) + 1 for x in lines) > HY["chars"]:  # (dense pages: the request must fit the
            lines.pop(0)  # server's context, -c 8192; a CJK character is about a token, so the newest lines stay)
        if lines:
            out.append(f"Earlier in this chapter (original → {target().name}):\n" + "\n".join(lines))
    elif last_english(previous):
        out.append("Previous page:\n" + "\n".join(last_english(previous)))
    return out


def last_english(previous):
    """Hy-MT2's background, as before earlier(): the previous page's English (the last page in the context), at
    most 12 lines; none after a page without text."""
    return [line["en"] for line in previous[-1]][-12:] if previous else []


def ds_translate(stem, blocks, todo, glossary, about, previous, names=None):
    """The whole page in one request; the reply must have exactly the page's keys, else it is asked again once.
    -> the English by key, and the page's names (used_names). names: the chapter's names so far."""
    page = {}
    for k, i in todo.items():
        b = blocks[i]
        page[k] = {"text": b["src"]}
        if b.get("alt") and b["alt"] != b["src"]:
            page[k]["alt"] = b["alt"]
    text = " ".join(v for p in page.values() for v in p.values())
    user = {"series": about or None, "earlier_pages": previous or [],
            "name_list": name_list(names, glossary or {}, text), "balloons": page}
    msgs = [{"role": "system", "content": ds_system()},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
    for _ in range(2):
        d = ds_chat(msgs)
        out = {k: line for k in todo if (line := model_text(d.get(k)))}
        if len(out) == len(todo):
            break
    else:
        print(f"{stem}: DeepSeek left out balloons {[k for k in todo if k not in out]}", flush=True)
    return out, used_names(d.get("names"), text, out)


def chat(prompt, max_tokens=2048, tries=3):
    """One completion. A dropped connection, a timeout, a server error (5xx) or a malformed reply is retried (the
    server may be restarting); a rejected request (4xx, e.g. too long for the context) fails at once, since
    sending it again cannot help."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **PARAMS,
            **({"temperature": 0.0, "top_k": 1} if HY["greedy"] else {})}
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with open_model_url(req, timeout=300) as r:
                content = json.load(r)["choices"][0]["message"]["content"]
                if isinstance(content, str) and _SURROGATE.search(content):
                    raise UnicodeError("completion contains a lone surrogate")
                return content.strip()
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise RuntimeError(f"translation request rejected (HTTP {e.code}): "
                                   f"{e.read().decode(errors='replace')[:200]}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, UnicodeError,
                KeyError, IndexError, TypeError, AttributeError) as e:
            last = e
        if k < tries - 1:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"translation request failed {tries} times: {last}")


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def repeated_piece(piece, whole):
    """A crop just short of being inside another: require the actual words, punctuation included, in both
    readings. A short shout or a stutter isn't enough evidence to drop a line."""
    if piece["lang"] != whole["lang"]:
        return False
    part = " ".join(piece["text"].split())
    letters = [c for c in part if c.isalpha()]
    if len(letters) < 4 or len(set(letters)) < 3 or part not in " ".join(whole["text"].split()):
        return False
    alt = " ".join((piece.get("alt") or piece["text"]).split())
    return bool(alt) and alt in " ".join((whole.get("alt") or whole["text"]).split())


def block_text(files, boxes, routed):
    """Text of one block. The detector often returns a box and a near-copy of it, or a box spanning several
    smaller ones: a member that lies inside a bigger member is dropped (its text is already in the bigger
    box's reading). The rest is joined in reading order."""
    if len(files) == 1:  # no overlap or language vote for the common case
        one = routed[files[0]]
        return one["text"] or "", one["lang"], [files[0]]
    keep = []
    for f in sorted(files, key=lambda f: -area(boxes[f])):
        size = area(boxes[f])
        for k in keep:
            overlap = inter(boxes[f], boxes[k])
            if overlap >= 0.85 * size or (overlap >= 0.8 * size and repeated_piece(routed[f], routed[k])):
                break
        else:
            keep.append(f)
    keep = [f for f in files if f in keep]
    # the block's language is the majority of its members that are not English: a Latin "OK!" or a stray
    # reading in one member must not make a Japanese balloon count as English (ties: first in reading order)
    langs = [routed[f]["lang"] for f in keep if routed[f]["lang"] != "en"]
    lang = Counter(langs).most_common(1)[0][0] if langs else "en"
    sep = "" if lang in ("ja", "zh") else " "
    return sep.join(routed[f]["text"] for f in keep if routed[f]["text"]), lang, keep


def terminology(glossary, text):
    pairs = [(k, v) for k, v in glossary.items() if k in text]
    if not pairs:
        return ""
    return "Reference the following translations:\n" + "\n".join(f"{k} translates to {v}" for k, v in pairs) + "\n\n"


def parse_json_reply(reply, keys):
    """Hy-MT2's page answer. Wrong keys: don't risk moving a line to another balloon. Right keys:
    preserve the usable values so only the empty or mistyped ones need to be asked again."""
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0), object_pairs_hook=unambiguous)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or set(d) != set(keys):
        return None
    return {k: text for k in keys if (text := model_text(d[k]))}


def hy_translate(stem, blocks, todo, glossary, about, previous):
    """Hy-MT2: the whole page in one request (its blocks as a JSON object, the glossary's names in its text in the
    terminology mode, the series line and the earlier pages as background, hy_background); a reply that breaks the JSON,
    or a request the server refuses (a page too long for its context), is asked again one block at a time, with the
    page's blocks done so far. -> the English by key, and how it was asked ("page" or "per block"). A block that
    fails on its own is marked in blocks."""
    src_json = json.dumps({k: blocks[i]["src"] for k, i in todo.items()}, ensure_ascii=False, indent=1)
    all_src = " ".join(blocks[i]["src"] for i in todo.values())
    background = hy_background(about, previous)
    bg = "\n".join(background)
    prompt = terminology(glossary, all_src)
    if bg.strip():
        prompt += f"[Background Information]\n{bg.strip()}\n\n"
    prompt += (f"Please translate the following text into {target().name}" +
               (", taking the provided background information into consideration" if bg.strip() else "") +
               ". Keep the JSON structure and keys exactly as they are; translate only the values.\n\n"
               f"[Source Text]\n{src_json}")
    try:
        out = parse_json_reply(chat(prompt), list(todo))
    except RuntimeError as e:  # e.g. a dense page too long for the context: each block alone is short
        print(f"{stem}: page request failed ({e}); translating one block at a time", flush=True)
        out = None
        background = hy_background(about, [])  # (refused, it may have been too long: the blocks go without history)
    mode = "page"
    if out is None or len(out) != len(todo):  # one block at a time, with the background (no history if refused)
        mode = "per block"
        partial, out, done = out or {}, {}, []
        for k, i in todo.items():
            if k in partial and not leak_re().search(partial[k]):
                out[k] = partial[k]
                done.append(out[k])  # only earlier balloons, never a later answer that happened to be good
                continue
            s = blocks[i]["src"]
            ctx = list(background)
            if done:  # this page's earlier blocks keep names and terms consistent within the page
                ctx.append("Earlier on this page:\n" + "\n".join(done[-6:]))
            q = terminology(glossary, s)
            if ctx:
                q += ("[Background Information]\n" + "\n".join(ctx) + "\n\nPlease translate the following text "
                      f"into {target().name}, taking the provided background information into consideration. Note that you "
                      "should only output the translated result without any additional explanation.\n\n"
                      "[Source Text]\n" + s)
            else:
                q += (f"Translate the following text into {target().name}. Note that you should only output the translated "
                      "result without any additional explanation:\n\n" + s)
            try:
                out[k] = chat(q)
                done.append(out[k])
            except RuntimeError as e:  # one block lost, not the page
                blocks[i]["skip"] = f"translation failed: {e}"
                print(f"{stem}: block {blocks[i].get('files', k)} failed ({e})", flush=True)
    return out, mode


def translate_page(stem, glossary, about, previous, names=None):
    """One page's entry for the script. names: the chapter's names so far (remember()); the names this page used
    come back in the entry's "names" (DeepSeek only)."""
    from group import group_blocks
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8-sig"))}
    routed = json.loads((CROPS / stem / "ocr_routed.json").read_text(encoding="utf-8-sig"))
    # the eraser decides what disappears from the page; whatever it erased must get text back. Text it kept
    # (sound effects over art, English, or a box with no ink to remove) is not translated;
    # English it erased is lettered again as it is.
    regf = ERASE / f"{stem}.regions.json"
    regs = json.loads(regf.read_text(encoding="utf-8-sig")) if regf.exists() else []
    kept = [r["box"] for r in regs if r["method"] in ("keep-sfx", "skip-english")]
    empty = [r["box"] for r in regs if r["method"] == "keep-no-ink"]
    erased = [r["box"] for r in regs if r["method"] not in ("keep-sfx", "skip-english", "keep-no-ink")]
    blocks, todo, found = [], {}, {}

    def covered(f, regions):
        return any(inter(boxes[f], k) > 0.5 * area(boxes[f]) for k in regions)

    def is_kept(f):
        # A crop with no ink must not be overprinted, unless another region actually erased it.
        return covered(f, kept) or (covered(f, empty) and not covered(f, erased))

    for g in group_blocks(stem):
        src, lang, used = block_text(g["files"], boxes, routed)
        stay = [f for f in used if is_kept(f)]
        if stay and len(stay) < len(used):
            # the grouping joined text the eraser kept with text it erased (a name tag beside a sound effect):
            # the kept part stays as drawn, in a block of its own; the erased part still gets its English
            # (the whole block used to be skipped, and the tag stayed empty)
            s_src, s_lang, _ = block_text([f for f in g["files"] if is_kept(f)], boxes, routed)
            blocks.append({"files": [f for f in g["files"] if is_kept(f)], "src": s_src, "lang": s_lang,
                           "skip": "kept by the eraser"})
            g = {**g, "files": [f for f in g["files"] if not is_kept(f)]}
            src, lang, used = block_text(g["files"], boxes, routed)
        b = {"files": g["files"], "src": src, "lang": lang}
        alt = [routed[f].get("alt") or "" for f in used]
        if any(t.strip() for t in alt):
            # The second reading is of the same balloon. Keep a crop read only once (e.g. a model number
            # in Latin script) in both versions, instead of giving DeepSeek a version missing that crop.
            readings = (t if t.strip() else routed[f]["text"] for f, t in zip(used, alt))
            b["alt"] = ("" if lang in ("ja", "zh") else " ").join(t for t in readings if t)
        if any(is_kept(f) for f in used):
            b["skip"] = "kept by the eraser"
        elif not src.strip():
            b["skip"] = "no text"
        elif lang == "en":
            if any(covered(f, erased) for f in used):
                b["text"], b["passthrough"] = src, True  # erased English: put it back unchanged
            else:
                b["skip"] = "already English"
        # The block language is a vote: another crop may still need translation. Chinese OCR also
        # reports Traditional as zh, so Chinese always goes through the translator.
        elif lang == TARGET["code"] and lang in ("ja", "ko") and not leak_re(lang).search(src):
            b["text"], b["passthrough"] = src, True  # already in the language asked for: lettered as it reads
        else:
            todo[str(len(todo) + 1)] = len(blocks)
        blocks.append(b)
    if todo and BACKEND["name"] == "deepseek":
        t = time.time()
        try:
            out, found = ds_translate(stem, blocks, todo, glossary, about, previous, names)
        except RuntimeError as e:
            print(f"{stem}: DeepSeek failed ({e})", flush=True)
            out = {}
        for k, i in todo.items():
            if k in out:
                blocks[i]["text"] = out[k]
            else:
                blocks[i]["skip"] = "translation failed"
        print(f"{stem:<20} {len(todo):>2} blocks translated (deepseek) in {time.time() - t:.1f}s", flush=True)
    elif todo:
        t = time.time()
        out, mode = hy_translate(stem, blocks, todo, glossary, about, previous)
        for k, i in todo.items():
            if k in out:
                blocks[i]["text"] = out[k]
        print(f"{stem:<20} {len(todo):>2} blocks translated ({mode}) in {time.time() - t:.1f}s", flush=True)
    # a block asked again gets this page's names too, so it spells them as the page does
    for k, v in fix_cjk(stem, blocks, glossary, about, previous, {**(names or {}), **found}).items():
        found.setdefault(k, v)
    for b in blocks:  # English with no word left (source characters stripped by fix_cjk, "魔法！" to "！", or a blank
        t = b.get("text")  # Hy-MT2 reply): the balloon keeps its original text (letter.py) and the rest of the page is
        if t is not None and (not t.strip() or (b.get("cjk_removed") and not re.search(r"\w", t))):  # lettered;
            b["text"], b["no_english"] = "", True  # Edit text can still give it English (it stays in the script)
            print(f"{stem}: no English left for {b['files']}; its original text is kept", flush=True)
    said = " ".join(b["text"] for b in blocks if "text" in b and not b.get("passthrough"))  # (as used_names)
    found = {k: v for k, v in found.items() if says(said, v)}  # (a line fix_cjk rewrote may have lost its name)
    name = ((IN_USE.get("model") or provider_settings()["model"]) + (" thinking" if os.environ.get("DS_THINK") else "")
            if BACKEND["name"] == "deepseek" else "Hy-MT2-7B")
    entry = {"lang": TARGET["code"], "source": f"machine translation ({name}) of {stem}", "translator": name,
             "blocks": [b for b in blocks if "text" in b], "skipped": [b for b in blocks if "skip" in b]}
    if found:
        entry["names"] = found
    # A reply need not list a name it used (Hy-MT2 never does). Protect the spellings actually present in
    # this balloon from shortening, also after a resume. These aren't new names to learn or pass on.
    if glossary or names:
        known = {**(names or {}), **(glossary or {})}
        for b in entry["blocks"]:
            if b.get("passthrough") or not b["text"]:
                continue
            alt = b.get("alt", "") if BACKEND["name"] == "deepseek" else ""
            protected = [v for k, v in known.items() if k and (k in b["src"] or k in alt) and isinstance(v, str)
                         and v and v not in found.values() and says(b["text"], v)]
            if protected:
                b["keep_names"] = protected
    return entry


def shorten(script_path, layout_dir):
    """The letterer flags a block "tight" when its balloon is too small for the wording (set below 0.75x the page
    size). Such a block is translated again in Hy-MT2's style mode with a character budget: the length that
    would fit at about the page size (area scales with the square of the size)."""
    script = json.loads(Path(script_path).read_text(encoding="utf-8-sig"))
    n = 0
    for stem, entry in script.items():
        lf = Path(layout_dir) / f"{stem}.layout.json"
        if lf.exists():
            n += shorten_page(stem, entry, json.loads(lf.read_text(encoding="utf-8-sig")))
    Path(script_path).write_text(json.dumps(script, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{n} blocks shortened")
    if USAGE["requests"]:
        print(f"DeepSeek: {USAGE['requests']} requests, {USAGE['prompt']} prompt tokens, {USAGE['completion']} completion tokens")


def figures(line, code=None):
    """Digits, separators, signs and certain numeric scale suffixes to keep when rewording a line.
    Match full-width forms and a typographical minus too, without changing the text we actually letter."""
    # Normalize width only. Whole-line NFKC turns 2² into 22, and 1½ into 11⁄2.
    line = re.sub(r"[\uff01-\uffef]+", lambda m: unicodedata.normalize("NFKC", m[0]), line).replace("−", "-")

    def starts_number(tail):
        # A minus can precede a currency symbol or a fraction without its leading zero: −€25, −.5.
        tail = tail.lstrip()
        if tail and unicodedata.category(tail[0]) == "Sc":
            tail = tail[1:].lstrip()
        return tail[:1].isnumeric() or (tail.startswith((".", ",", "٫")) and tail[1:2].isdecimal())

    # Also keep literal numerals (Ⅳ, ½, ²), currency and maths symbols in any script.
    # In Japanese and Chinese, 100万円 is not 100円. In Korean, only protect these
    # suffixes before 원 (currency), since standalone 만 also means "only".
    scale = (r"(?<=\d)[^\S\r\n]*[十百千万萬亿億兆]+|" if code in ("ja", "zh", "zh-Hant", "yue") else
             r"(?<=\d)[^\S\r\n]*[십백천만억조]+(?=[^\S\r\n]*원)|" if code == "ko" else "")
    parts = re.finditer(r"\d+|[.,٫](?=\d)|(?<=\d)[:/٬⁄](?=\d)|[%‰٪]|" + scale + r"(\S)", line)
    return [m[0].strip().replace("萬", "万").replace("億", "亿") for m in parts
            if not m[1] or unicodedata.category(m[1]) in ("Nl", "No", "Sc", "Sm")
            or (m[1] in "-–" and starts_number(line[m.end():]))]


def shorten_page(stem, entry, layout, keep=()):
    """shorten() for one page: changes entry's blocks in place, returns how many got shorter. keep: the keys
    (edits.key) of blocks the owner fixed by hand, left as they are. The page's names (entry["names"]) stay: a
    shorter line that lost one is not taken (a spell's name once became "Gravitatio... something!")."""
    from edits import key as edit_key
    import languages
    lg = languages.lang(entry.get("lang") or TARGET["code"])  # (the page's own language: translate.py --shorten too)
    n = 0
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8-sig"))}
    for lay in layout:
        if not lay.get("tight"):
            continue
        for b in entry["blocks"]:
            bb = [boxes[f] for f in b["files"]]
            ub = [int(min(x[0] for x in bb)), int(min(x[1] for x in bb)), int(max(x[2] for x in bb) + 0.999),
                  int(max(x[3] for x in bb) + 0.999)]
            if all(abs(u - v) <= 1 for u, v in zip(ub, lay["box"])):
                break
        else:
            continue
        old = b["text"]
        if keep and edit_key(b) in keep:
            continue  # the owner's own words (edits.py)
        if b.get("passthrough") or (len(old.split()) <= 2 if lg.spaced else len(old) <= 6):
            continue  # a word or two ("...Huh?", "Domo...") cannot get shorter, only worse
        if not any(c.isalpha() for c in old):
            continue  # just numbers or punctuation: nothing to rephrase
        cap = max(8, int(len(old) * (lay["size"] / (0.85 * lay["page_size"])) ** 2))
        spellings = [*(entry.get("names") or {}).values(), *b.get("keep_names", [])]
        named = [v for v in dict.fromkeys(spellings) if says(old, v, lg.code)]
        rest = old
        for v in named:
            rest = re.sub(re.escape(v), " ", rest, flags=re.I)
        if named and not re.search(r"\w", rest):
            continue  # nothing but the name ("Gravitatio Onus Scutum!"): there is nothing to take away
        try:
            if entry.get("translator", "Hy-MT2-7B") == "Hy-MT2-7B":
                lname = lg.name
                new = chat(f"Please translate the following text into {lname}. Note that the translation style "
                           f"must strictly conform to [short, natural spoken {lname} for a comic speech balloon, "
                           f"at most {cap} characters]:\n\n{b['src']}")
            else:  # an LLM can rephrase its own English directly
                ask = {"source": b["src"], "current_english" if lg.code == "en" else "current_text": old,
                       "max_characters": cap}
                if named:
                    ask["names"] = named
                new = ds_chat([{"role": "system", "content": f"You shorten {lg.name} text for a comic speech balloon "
                                "that is too small for it. Keep the meaning, the speaker's tone and any *emphasis*. "
                                "Keep every name in \"names\" whole, spelled as it is. "
                                "Answer with JSON only: {\"text\": \"...\"}."},
                               {"role": "user", "content": json.dumps(ask, ensure_ascii=False)}]
                              ).get("text", old)
        except RuntimeError as e:  # keep the longer line rather than lose the run
            print(f"{stem}: shortening failed ({e})")
            continue
        new = model_text(new)
        if not any(c.isalpha() for c in new):
            continue  # neither a blank nor a model's "..." in place of speech
        if not all(says(new, v, lg.code) for v in named):
            print(f"{stem}: the shorter line lost a name: {old!r} stays, not {new!r}")
            continue
        numbers = figures(old, lg.code)
        if any(part.isnumeric() for part in numbers) and numbers != figures(new, lg.code):
            print(f"{stem}: the shorter line changed a number: {old!r} stays, not {new!r}")
            continue
        if leak_re(lg.code).search(new) and not leak_re(lg.code).search(old):  # (a source word copied in: the font
            # can't draw it)
            print(f"{stem}: the shorter line has source characters: {old!r} stays, not {new!r}")
            continue
        if len(new) < len(old):
            b.setdefault("longer", old)
            b["text"] = new
            n += 1
        print(f"{stem}: tight at {lay['size']} px (page {lay['page_size']}), budget {cap}: {old!r} -> {new!r}")
    return n


def main(argv):
    if argv and argv[0] == "--shorten":
        return shorten(argv[1], argv[2])
    out, glossary, about, stems, glossary_path = None, {}, "", [], None
    it = iter(argv)
    for a in it:
        if a == "--out":
            out = Path(next(it))
        elif a == "--glossary":
            glossary_path = next(it)  # (read once the language is known: English only)
        elif a == "--about":
            about = next(it)
        elif a == "--to":
            import languages
            TARGET["code"] = languages.lang(next(it)).code
        elif a == "--backend":
            BACKEND["name"] = next(it)
        else:
            stems.append(a)
    if TARGET["code"] != "en":  # (as pipeline.py: the glossary's names are English; Kazakh and Mongolian online)
        import languages
        if BACKEND["name"] == "hymt" and (why := languages.lang(TARGET["code"]).problem(offline=True)):
            sys.exit(why)
        if glossary_path:
            print(f"the names glossary is for English: not used for {target().name}")
            glossary_path = None
    if glossary_path:
        glossary = json.loads(Path(glossary_path).read_text(encoding="utf-8-sig"))
    script, names = {}, {}
    out.parent.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        try:
            # the pages before, as the pipeline's lane has them: not one whose translation failed, whole or in part
            script[stem] = translate_page(stem, glossary, about, earlier([e for e in script.values() if not failed(e)]),
                                          names)
            if not failed(script[stem]):  # (the pipeline fails such a page: its names are neither kept nor learned)
                remember(names, script[stem])
        except Exception as e:  # one bad page must not cost the others: record it and go on
            print(f"{stem}: translation FAILED ({type(e).__name__}: {e})", flush=True)
            script[stem] = {"lang": TARGET["code"], "error": f"{type(e).__name__}: {e}", "blocks": [], "skipped": []}
        out.write_text(json.dumps(script, ensure_ascii=False, indent=1), encoding="utf-8")  # after every page: nothing is lost
    print("wrote", out)
    if glossary_path:  # as pipeline.py: the names the pages used go into the glossary
        try:
            print(len(learn(glossary_path, names)), "new names added to the glossary")
        except OSError as e:
            print(f"new names not added to the glossary ({type(e).__name__})")
    if USAGE["requests"]:
        print(f"DeepSeek: {USAGE['requests']} requests, {USAGE['prompt']} prompt tokens ({USAGE['cache_hit']} cached), "
              f"{USAGE['completion']} completion tokens, {USAGE['seconds']:.1f} s in requests")


if __name__ == "__main__":
    main(sys.argv[1:])
