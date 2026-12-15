"""Lettering: typeset translated text into the erased pages.

Usage: .venv/bin/python -I letter.py [stem ...]          (default: every page in sample_script.json)
Needs out/erase/<stem>.ours.png (erased page), out/detect/<stem>.{json,masks.npz,glyphs.png},
out/crops/<stem>/boxes.json and sample_script.json.
Writes out/letter/<stem>.png, <stem>.side.jpg (original | lettered) and <stem>.layout.json.
"""
import json
from functools import lru_cache
from io import BytesIO
import re
import os
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
sys.path.insert(0, str(ROOT))  # -I drops the script dir from sys.path
import languages  # noqa: E402  (preload our FriBiDi on Windows before Pillow loads FreeType)
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
PAGES = Path(os.environ.get("PAGES_DIR") or ROOT.parent / "samples" / "demo" / "full")
DET = OUT_ROOT / "detect"
ERASE = OUT_ROOT / "erase"
CROPS = OUT_ROOT / "crops"
OUT = Path(os.environ.get("LETTER_OUT") or OUT_ROOT / "letter")  # LETTER_OUT: write elsewhere (e.g. a translation run)
FONT = os.environ.get("LETTER_FONT") or str(ROOT / "fonts" / "ComicNeue-Bold.ttf")             # dialogue
FONT_EMPH = os.environ.get("LETTER_FONT_EMPH") or str(ROOT / "fonts" / "ComicNeue-BoldItalic.ttf")  # *emphasis*
# symbols the comic font lacks (♪ ♥ ♡ ★ ☆ ※ arrows ♀ ♂...): drawn in this font, glued to their word
FONT_SYMBOLS = os.environ.get("LETTER_FONT_SYMBOLS") or str(ROOT / "fonts" / "DejaVuSans-Bold.ttf")

LEADING = 1.06        # line height / font size (comic lettering is set tight)
LANG = languages.lang("en")  # the page's language (the script's "lang"; letter_page sets it): its font and rules
SIZE_PER_SRC = 0.88   # English font size relative to the source character size
MIN_SIZE = 10        # smallest lettering size on a page of ~1100 px or more; smaller pages scale it down (>= 6 px),
                     # since a reader zooms a small page up: 6 px on a 340 px page is 36 px on a 2000 px screen


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.copy()


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.copy()


def fill_holes(mask):
    """Fill cavities not connected to the outside by a four-neighbour path. A one-pixel frame joins all exterior seeds in one flood."""
    h, w = mask.shape
    if max(h, w) > 32765:  # very long strips: avoid large coordinates in OpenCV's flood fill
        from scipy.ndimage import binary_fill_holes
        return binary_fill_holes(mask)
    work = np.zeros((h + 2, w + 2), np.uint8)
    work[1:-1, 1:-1] = mask
    cv2.floodFill(work, None, (0, 0), 2, flags=4)
    return work[1:-1, 1:-1] != 2


def near_colour(rgb, colour, tolerance):
    """8-bit RGB pixels strictly within an integer tolerance of a median in every channel.
    inRange is inclusive; the median can be a half step. Widen only the colour, not the page."""
    colour = np.asarray(colour, np.float64)
    if not rgb.size or not np.isfinite(colour).all():
        return np.zeros(rgb.shape[:2], bool)
    span = tolerance - 1
    return cv2.inRange(rgb, np.floor(colour) - span, np.ceil(colour) + span) > 0


def background_pixels(page, region):
    """Same pixels, in row order, as page[region], without walking the whole RGB page per balloon."""
    bb = mask_box(region)
    if bb is None:
        return page[:0, 0]
    y0, y1, x0, x1 = bb
    return page[y0:y1, x0:x1][region[y0:y1, x0:x1]]


def under_ink(page, foot, bbox, r):
    """Sample under the dilated lettering, including its halo but not the rest of the page.
    The footprint's getbbox() already locates every nonzero pixel, even after rotation."""
    if bbox is None:
        return page[:0, 0]
    left, top, right, bottom = bbox
    y0, y1, x0, x1 = window(page.shape, [(top, bottom, left, right)], r + 1)
    ink = np.asarray(foot.crop((x0, y0, x1, y1))) > 0
    return page[y0:y1, x0:x1][dilate(ink, r)]


def mask_box(m):
    """(y0, y1, x0, x1) of a mask's True pixels (ends exclusive), or None if it has none."""
    rows = np.flatnonzero(m.any(1))
    if not len(rows):
        return None
    cols = np.flatnonzero(m.any(0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def mask_centre(m):
    """(mean row, mean column) of a mask's True pixels, or None. The same numbers as np.nonzero(m) and .mean()
    over the whole page (the sums are exact integers, divided once), found inside the mask's bounding box."""
    bb = mask_box(m)
    if bb is None:
        return None
    ys, xs = np.nonzero(m[bb[0]:bb[1], bb[2]:bb[3]])
    n = len(ys)
    return (int(ys.sum()) + n * bb[0]) / n, (int(xs.sum()) + n * bb[2]) / n


def window(shape, boxes, pad):
    """The rectangle (y0, y1, x0, x1) around all boxes (y0, y1, x0, x1), grown by pad and clipped to the page.
    Per-balloon steps run in such a window instead of over the whole page: with a margin of zeros (pad) around
    the masks they work on, the result inside is the same as over the whole page, and outside it is empty."""
    return (max(0, min(b[0] for b in boxes) - pad), min(shape[0], max(b[1] for b in boxes) + pad),
            max(0, min(b[2] for b in boxes) - pad), min(shape[1], max(b[3] for b in boxes) + pad))


def lum(c):
    c = np.asarray(c, np.float32)
    return 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]


# ------------------------------------------------------------------ measuring the original
def text_tilt(glyph_box: np.ndarray) -> float:
    """Slant of a text block in degrees (counter-clockwise positive). Projection-profile skew detection: the
    glyphs are rotated through candidate angles; at the true slant the lines (or columns) line up, so the
    projection across them is sharpest. A slant is reported only if it is clearly sharper than upright."""
    ys, xs = np.nonzero(glyph_box)
    if len(xs) < 400:
        return 0.0
    if len(xs) > 6000:
        k = np.random.default_rng(0).choice(len(xs), 6000, replace=False)
        xs, ys = xs[k], ys[k]
    x, y = xs - xs.mean(), -(ys - ys.mean())  # y up: counter-clockwise positive

    def sharp(a, axis):
        r = math.radians(a)
        v = (-x * math.sin(r) + y * math.cos(r)) if axis == "h" else (x * math.cos(r) + y * math.sin(r))
        h, _ = np.histogram(v, bins=np.arange(v.min() - 2, v.max() + 3, 2.0))
        return float((h.astype(np.float64) ** 2).sum())

    best = (0.0, 0.0, "h")
    for axis in ("h", "v"):
        base = sharp(0.0, axis)
        for a in range(-35, 36):
            sc = sharp(float(a), axis) / max(base, 1e-9)
            if sc > best[0]:
                best = (sc, float(a), axis)
    sc, a, axis = best
    if sc < 1.25 or abs(a) < 4 or abs(a) >= 34:  # at the edge of the search range the estimate is unreliable
        return 0.0
    return a


def spike_count(mask: np.ndarray) -> int:
    """Number of deep notches in a balloon outline (convexity defects deeper than 6% of its size). A burst
    ("shout") balloon has many spikes; oval, double, chained and thought balloons have few or shallow ones."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0
    c = max(cs, key=cv2.contourArea)
    if len(c) < 10:
        return 0
    hull = cv2.convexHull(c, returnPoints=False)
    try:
        d = cv2.convexityDefects(c, hull)
    except cv2.error:
        return 0
    if d is None:
        return 0
    size = math.sqrt(max(1.0, cv2.contourArea(c)))
    return int((d.reshape(-1, 4)[:, 3] / 256.0 > 0.06 * size).sum())


def spiky_shape(mask: np.ndarray) -> bool:
    return spike_count(mask) >= 6


def jp_char_size(glyph_box: np.ndarray) -> float | None:
    """Size of the source characters from the glyph mask inside the block: widths of the columns (vertical
    text) or heights of the lines (horizontal text). Thin furigana columns/lines are ignored."""
    if glyph_box.sum() < 20:
        return None
    h, w = glyph_box.shape
    vertical = h > w * 1.15
    proj = glyph_box.any(0) if vertical else glyph_box.any(1)
    runs, start = [], None
    for i, v in enumerate(list(proj) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append(i - start)
            start = None
    runs = [r for r in runs if r >= 4]
    if not runs:
        return None
    big = max(runs)
    runs = [r for r in runs if r >= 0.55 * big]  # drop furigana
    return float(np.median(runs))


# ------------------------------------------------------------------ layout
def runs_through(row: np.ndarray, cx: int):
    """Interval [a, b) of True pixels in a mask row that contains column cx (or the nearest run).
    Found from the run boundaries of the row's True positions (it walked pixel by pixel in Python before: half
    the letterer's time on a large page)."""
    xs = np.flatnonzero(row)
    if len(xs) == 0:
        return None
    if not row[cx]:
        cx = int(xs[np.argmin(np.abs(xs - cx))])
    i = int(np.searchsorted(xs, cx))           # xs[i] == cx
    ends = np.flatnonzero(np.diff(xs) != 1)    # k: a run ends at xs[k]
    j = int(np.searchsorted(ends, i))          # runs that end before index i
    a = xs[ends[j - 1] + 1] if j > 0 else xs[0]
    b = xs[ends[j]] if j < len(ends) else xs[-1]
    return int(a), int(b) + 1


_RUNS = {}  # (id(R), cx) -> {row: interval}; an entry goes when its R is freed (an id can then be reused)


def row_run(R, r, cx):
    """runs_through(R[r], cx), remembered per region and centre: fitting tries many sizes and line counts in the
    same region, so the same rows come back again and again (967k calls on a large page)."""
    key = (id(R), cx)
    tab = _RUNS.get(key)
    if tab is None:
        import weakref
        tab = _RUNS[key] = {}
        weakref.finalize(R, _RUNS.pop, key, None)
    if r not in tab:
        tab[r] = runs_through(R[r], cx)
    return tab[r]


def line_intervals(R, y_top, n, lh, cap, cx):
    """For n lines starting at y_top: the horizontal interval each line can use (intersection over the rows the
    capitals actually occupy, so curved bubble edges are respected)."""
    out = []
    H = R.shape[0]
    for i in range(n):
        base = y_top + i * lh + (lh + cap) / 2  # baseline that vertically centres the capitals in the line slot
        r0, r1 = int(math.floor(base - cap - 0.15 * cap)), int(math.ceil(base + 0.15 * cap))
        if r0 < 0 or r1 >= H:
            return None
        a, b = 0, R.shape[1]
        for r in range(r0, r1 + 1):
            iv = row_run(R, r, cx)
            if iv is None:
                return None
            a, b = max(a, iv[0]), min(b, iv[1])
            if b - a <= 0:
                return None
        out.append((a, b, base))
    return out


def set_lang(code):
    """The language of the page being lettered (languages.LANGS); ValueError for one that isn't offered or whose
    font isn't installed."""
    global LANG
    x = languages.lang(code)
    if (why := x.problem()):
        raise ValueError(why)
    LANG = x


def kw():
    """The language's text-layout options for Pillow (raqm): right to left, and the language for its shaping.
    None for English, which is laid out as it always was."""
    if LANG.code == "en" or not languages.raqm():  # (without raqm: only the scripts that need no shaping, set_lang)
        return {}
    return {"direction": "rtl", "language": LANG.code} if LANG.rtl else {"language": LANG.code}


_FONTS = {}
_WINDOWS = sys.platform == "win32"


@lru_cache(maxsize=4)
def _font_bytes(path):
    return Path(path).read_bytes()


def _truetype(path, size):
    # Pillow reads the complete file per size for Windows paths outside ASCII.
    # Share those source bytes instead; keep the native path fast path elsewhere.
    if _WINDOWS and not os.fspath(path).isascii():
        return ImageFont.truetype(BytesIO(_font_bytes(path)), size)
    return ImageFont.truetype(path, size)


def lang_font(size):
    """The language's lettering font at this size, bold (a variable font's "Bold"; Shantell Sans also at its most
    informal, its hand-lettered look)."""
    key = (LANG.font, size)
    if key not in _FONTS:
        f = _truetype(LANG.font, size)
        try:
            f.set_variation_by_name("Bold")
            if LANG.font.endswith("ShantellSans-Variable.ttf"):
                f.set_variation_by_axes([700, 100, 0, 0])  # weight, informality, bounce, spacing
            elif LANG.width:
                f.set_variation_by_axes([700, LANG.width])  # weight, width (Noto's)
        except (OSError, ValueError):
            pass
        # Windows FreeType can hold one CRT handle per size, or a full copy
        # of a CJK font for a Unicode path. Bound the fitting search's cache.
        if _WINDOWS and len(_FONTS) >= 6:
            del _FONTS[next(iter(_FONTS))]
        _FONTS[key] = f
    return _FONTS[key]


def glen(font, text):
    return font.getlength(text, **kw())


def break_lines(widths, tokens, space, hyph_w):
    """Balanced line breaking over tokens (text, width, space_before). A line may end inside a word only at a
    hyphenation point (token with space_before False), which costs a penalty and adds a hyphen.
    Splits tokens into len(widths) non-empty lines that each fit their own width; minimises raggedness.
    Returns (list of (i, j) token ranges, cost) or None."""
    n, m = len(widths), len(tokens)
    if m < n:
        return None
    INF = float("inf")
    sp = [t[2] for t in tokens]
    # Advances from Pillow are multiples of 1/64 px. Subtracting these prefix sums is exact and
    # drops just the first token's leading space. A line break can save at most one such space.
    start, end = [], [0.0]
    for i, token in enumerate(tokens):
        start.append(end[-1] + (space if i and sp[i] is True else 0))
        end.append(start[-1] + token[1])
    if n and end[-1] > sum(widths) + (n - 1) * space:
        return None

    best = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[-1] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, n + 1):
        W = widths[k - 1]
        last = m - (n - k)
        for i in range(k - 1, last):  # visit predecessors in the same order on cost ties
            if best[k - 1][i] == INF:
                continue
            for j in range(m if k == n else i + 1, last + 1):
                L = end[j] - start[i]
                if L > W:
                    break  # advances are nonnegative; only a discretionary hyphen can disappear
                if j < m and sp[j] is False:
                    L += hyph_w
                    if L > W:
                        continue
                if j < m and sp[j] == "":
                    continue  # a symbol glued to its word ("SIR♪") never starts a line
                c = (1 - L / W) ** 2
                if j < m and sp[j] is False:
                    c += 0.9  # hyphenated break: only when nothing better fits
                elif j < m and sp[j] is None:
                    prev = tokens[j - 1][0]  # after a dash: natural; after a hyphen: fine; after a leading "...": last resort
                    c += 0.1 if prev.endswith("\u2014") else 0.3 if prev.endswith("-") else 0.9
                if k == n and n > 1 and L < 0.3 * W:
                    c += 0.6  # orphan on the last line
                if best[k - 1][i] + c < best[k][j]:
                    best[k][j], back[k][j] = best[k - 1][i] + c, i
    if best[n][m] == INF:
        return None
    lines, j = [], m
    for k in range(n, 0, -1):
        i = back[k][j]
        lines.append((i, j))
        j = i
    return lines[::-1], best[n][m]


def typography(text: str) -> str:
    """Comic-lettering typography: curly quotes and apostrophes, em dashes."""
    import re
    if LANG.script == "cjk" and LANG.code != "ko":
        return text.replace("--", "\u2014")  # (Chinese and Japanese keep their own punctuation and quotes)
    # punctuation a translator may carry over from the source: the comic font has no glyphs for it
    t = re.sub(r"(\u2026|\.\.\.)\u3002", r"\1", text)  # "…。" -> "…" (real dots like "......" stay as they are)
    t = t.translate(str.maketrans({"\u3002": ".", "\u3001": ",", "\uff01": "!", "\uff1f": "?", "\uff1a": ":",
                                      "\uff1b": ";", "\uff0c": ",", "\uff08": "(", "\uff09": ")", "\u300c": '"',
                                      "\u300d": '"', "\u300e": '"', "\u300f": '"', "\uff5e": "~", "\u301c": "~",
                                      "\u30fb": "\u00b7", "\u3000": " "}))
    t = t.replace("--", "\u2014")
    t = re.sub(r"(?<=\w)'(?=\w)", "\u2019", t)          # don't, it's
    t = re.sub(r"(^|[\s(\[\u2014])'", "\\1\u2018", t)    # opening single quote
    t = t.replace("'", "\u2019")                          # closing single quote / trailing apostrophe
    out, open_q = [], True
    for ch in t:
        if ch == '"':
            out.append("\u201c" if open_q else "\u201d")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


CLOSE = set("、。，．,.!！?？:：;；)）」』】〕〉》］｝〗〙…‥ー～〜ゃゅょっャュョッァィゥェォぁぃぅぇぉゎヵヶ々ゝゞヽヾ・%％"
            "\u201d\u2019")
OPEN = set("「『（【〔〈《(\u201c\u2018")


def units(text):
    """An unspaced language's text -> [(unit, "n", break)]: the pieces a line may break between, break True after a
    space, "c" otherwise. Chinese and Japanese: a character each, a Latin word or number whole; closing punctuation
    and small kana stay with the character before them, opening punctuation with the one after (no line starts with
    "」" or "。"). Tibetan: a syllable each, with the ་ or ། after it (the last one may have none)."""
    pieces = re.findall(r"\s+|[A-Za-z0-9]+(?:['’][A-Za-z]+)?|[\u0F00-\u0F0A\u0F0C\u0F0E-\u0FFF]+[་།]*|[་།]+|.", text) \
        if LANG.script == "tibetan" \
        else re.findall(r"\s+|[A-Za-z0-9]+(?:['’][A-Za-z]+)?|\u2014+|.", text)  # (—— one mark: never split)
    out, space, carry = [], False, ""
    for q in pieces:
        if q.isspace():
            space = True
            continue
        if q in CLOSE and carry:  # (「……」: with the opening mark it follows, in their order)
            carry += q
            continue
        if q in CLOSE and out:  # (even after a space: no line starts with it)
            out[-1][0] += q
            space = False
            continue
        if q in OPEN:
            carry += q
            continue
        out.append([carry + q, "n", True if (space and out) else "c"])
        carry, space = "", False
    if carry:
        out.append([carry, "n", "c"])
    return [tuple(u) for u in out]


def parse_words(text: str):
    """Text -> [(WORD, style)] in capitals (where the language has them). *word* or *several words* marks emphasis
    (style "e"; not right to left). An unspaced language gives units() instead."""
    import re
    if not LANG.spaced:
        return units(typography(text).replace("*", ""))
    words, emph = [], False
    t = re.sub(r"\*([.,!?\u2026:;\u201d\u2019)]+)", r"\1*", typography(text))  # "*word*." -> "*word.*"
    for w in t.split():
        start, end = w.startswith("*"), w.endswith("*") and len(w) > 1
        w2 = w.strip("*")
        style = "e" if (emph or start) else "n"
        if start and not end:
            emph = True
        if end and not start:
            emph = False
            style = "e"
        if w2:
            words.append((w2.upper() if LANG.code == "en" else LANG.upper(w2), "n" if LANG.rtl else style))
    if LANG.code != "en":  # (French sets ? ! : ; » off by a space, « too: a mark stays with its word, never a line's)
        out = []
        for w, st in words:
            if out and out[-1][0] in ("«", "‹"):
                out[-1] = (out[-1][0] + " " + w, st)
            elif out and (all(c in "?!:;»›…‽" for c in w)
                          or (w.startswith(("»", "›")) and all(c in "?!:;»›…‽,." for c in w))):
                out[-1] = (out[-1][0] + " " + w, out[-1][1])
            else:
                out.append((w, st))
        words = out
    return words


_CHARS = {}
INVISIBLE = {0x200B, 0x200C, 0x200D, 0x2060, 0xFE0E, 0xFE0F, 0xFEFF}  # zero-width marks and emoji selectors
JOINERS = {0x200C, 0x200D}  # (zero-width non-joiner and joiner: kept in the shaped scripts, Persian می‌روی, Hindi क्‌ष)


def font_chars(path):
    """The code points a font file has glyphs for (cached)."""
    if path not in _CHARS:
        from fontTools.ttLib import TTFont
        try:
            with TTFont(path, fontNumber=0, lazy=True) as font:
                _CHARS[path] = frozenset(font.getBestCmap())
        except Exception:
            _CHARS[path] = frozenset()
    return _CHARS[path]


def unsupported_rtl(words):
    """A right-to-left line is shaped as a whole; we can't insert a second font mid-line.
    Keep the source rather than lose an operator (2≠3 -> 23) or flatten a superscript (2² -> 22)."""
    if not LANG.rtl:
        return False
    main = font_chars(LANG.font)
    return any(ord(ch) not in main and (ord(ch) not in INVISIBLE or ord(ch) in JOINERS)
               for word, *_ in words for ch in word)


def drawable_runs(text, path):
    """text -> [(run, "m" | "s")]: runs the lettering font (path) draws, and runs only the symbol font has.
    A character neither has is replaced by its compatibility form (NFKC: a full-width letter, a circled digit)
    when the lettering font has that, else dropped. So nothing is ever drawn as a missing-glyph box."""
    import unicodedata
    main = font_chars(path)
    sym = font_chars(FONT_SYMBOLS) if os.path.exists(FONT_SYMBOLS) else frozenset()
    runs, dropped = [], []
    for ch in text:
        if ord(ch) in INVISIBLE and not (ord(ch) in JOINERS and LANG.script in languages.SHAPED):
            continue
        if ord(ch) in main:
            kind, c = "m", ch
        elif ord(ch) in sym:
            kind, c = "s", ch
        else:
            c = unicodedata.normalize("NFKC", ch)
            if not c or not all(ord(x) in main for x in c):
                dropped.append(f"U+{ord(ch):04X}")
                continue
            kind = "m"
        if runs and runs[-1][1] == kind:
            runs[-1][0] += c
        else:
            runs.append([c, kind])
    if dropped:
        print(f"  ! characters no font has, left out: {' '.join(dropped)}")
    return [(t, k) for t, k in runs]


def tokenize(words, font, hyphenate, font_e=None):
    """Words [(word, style)] -> tokens (text, width, space_before, style). space_before is True (a space), False
    (a hyphenation point: a break there adds "-") or None (a break point that needs no hyphen: after a leading
    "...", after an em dash or a written hyphen). With hyphenate, words of 9+ letters are split at their hyphenation points
    (pyphen, en_US) so a line can break inside them."""
    toks = []
    dic = None
    fsym = None
    if hyphenate and LANG.hyphen:
        import pyphen
        dic = pyphen.Pyphen(lang=LANG.hyphen)
    for w, style, *first in words:
        start = len(toks)
        f = font_e if (style == "e" and font_e is not None) else font
        parts = [w]
        if dic is not None and sum(c.isalpha() for c in w) >= 9:  # never hyphenate short words
            parts = dic.inserted(w.lower()).split("-")
            # restore the original (upper) case fragment by fragment
            out, k = [], 0
            for prt in parts:
                out.append(w[k:k + len(prt)])
                k += len(prt)
            parts = out if "".join(out) == w else [w]
        if hyphenate == 2 and LANG.cased and sum(c.isalpha() for c in w) >= 8:  # emergency, long words only
            fine = []
            for prt in parts:
                while len(prt) > 4:
                    fine.append(prt[:3])
                    prt = prt[3:]
                fine.append(prt)
            parts = fine
        for k, prt in enumerate(parts):
            # natural break points that need no hyphen: "...HUH?" -> "..." | "HUH?", "WAIT—WHAT" -> "WAIT—" | "WHAT"
            lead = r"(?<=^\.\.\.)(?=\w)|(?<=^\u2026)(?=\w)|" if len(words) == 1 else ""  # "..." alone: one-word blocks only
            sub = [q for q in re.split(lead + r"(?<=\u2014)(?=\w)|(?<=\w-)(?=\w)", prt) if q]
            for m_, q in enumerate(sub):
                sp0 = (k == 0) if m_ == 0 else None
                for t_, kind in drawable_runs(q, f.path):
                    if kind == "s" and LANG.rtl:
                        return []  # never fit only part of a right-to-left line (see unsupported_rtl)
                    if kind == "m":
                        toks.append((t_, glen(f, t_), sp0, style))
                    else:
                        if fsym is None:
                            fsym = _truetype(FONT_SYMBOLS, int(font.size))
                        toks.append((t_, fsym.getlength(t_), sp0, "s"))
                    sp0 = ""  # the next run of this piece is glued on: no space, no line break
        if start < len(toks):  # the word's first drawn run follows a space (a unit: its own break kind)
            toks[start] = toks[start][:2] + ((first[0] if first else True),) + toks[start][3:]
    return toks


def fit(R, words, size, cx, cy, hyphenate=False, *, compact=False):
    """Best layout of words inside region R, or None."""
    font = _truetype(FONT, size) if LANG.code == "en" else lang_font(size)
    fonts = {"n": font, "e": font}
    if os.path.exists(FONT_EMPH) and LANG.code == "en":
        fonts["e"] = _truetype(FONT_EMPH, size)
    if os.path.exists(FONT_SYMBOLS):
        fonts["s"] = _truetype(FONT_SYMBOLS, size)
    space = glen(font, " ")
    hyph_w = glen(font, "-")
    toks = tokenize(words, font, hyphenate, fonts["e"])
    cap = -font.getbbox("H" if LANG.code == "en" else LANG.cap, anchor="ls", **kw())[1]
    lh = size * (0.96 if compact else LEADING if LANG.code == "en" else LANG.leading)
    ys = np.flatnonzero(R.any(1))
    if len(ys) == 0:
        return None
    rh = ys[-1] - ys[0] + 1
    best = None
    for n in range(1, len(toks) + 1):
        if n * lh > rh:
            break
        for off in (0.0, -0.06, 0.06, -0.12, 0.12):
            y_top = cy - n * lh / 2 + off * rh
            iv = line_intervals(R, y_top, n, lh, cap, cx)
            if iv is None:
                continue
            res = break_lines([b - a for a, b, _ in iv], toks, space, hyph_w)
            if res is None:
                continue
            lines, cost = res
            cost += 0.8 * abs(off)  # prefer the optical centre
            if best is None or cost < best[0]:
                txt = []
                for k, (i, j) in enumerate(lines):
                    segs, x = [], 0.0  # [(text, style, x offset)]: runs of one style, spaces between words
                    for q in range(i, j):
                        t, w, sp, st = toks[q]
                        if q > i and sp is True:
                            x += space
                        if segs and segs[-1][1] == st and not (q > i and sp is True):
                            segs[-1] = (segs[-1][0] + t, st, segs[-1][2])   # continue a hyphenated word
                        elif segs and segs[-1][1] == st:
                            segs[-1] = (segs[-1][0] + " " + t, st, segs[-1][2])
                        else:
                            segs.append((t, st, x))
                        x += w
                    if j < len(toks) and toks[j][2] is False:
                        segs[-1] = (segs[-1][0] + "-", segs[-1][1], segs[-1][2])
                        x += hyph_w
                    # recompute exact width per segment (kerning/spaces measured in each segment's font)
                    x = segs[-1][2] + glen(fonts[segs[-1][1]], segs[-1][0])
                    txt.append((segs, iv[k], x))
                best = (cost, n, txt)
        if best is not None and n > best[1] + 2:
            break
    if best is None:
        return None
    return {"size": size, "lines": best[2], "font": font, "fonts": fonts}


# ------------------------------------------------------------------ page
def load_blocks(stem, script, *, masks=None):
    """Text blocks of a page. Boxes are grouped automatically (group.py: one block per utterance); each block
    takes the script text of the crops it contains. With LETTER_GROUPS=hand the script's own grouping is used."""
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8"))}
    if os.environ.get("LETTER_GROUPS") == "hand":
        groups = [{"files": blk["files"]} for blk in script["blocks"]]
    else:
        from group import group_blocks
        groups = group_blocks(stem, masks=masks)
    f2b = {}
    for k, blk in enumerate(script["blocks"]):
        for f in blk["files"]:
            f2b.setdefault(f, k)
    # a script block whose crops fall into several groups belongs to one of them only (the group holding most of
    # its crops, the first in reading order on a tie); otherwise its text would be lettered twice
    hold = {}
    for gi, g in enumerate(groups):
        for f in g["files"]:
            if f in f2b:
                hold.setdefault(f2b[f], {}).setdefault(gi, 0)
                hold[f2b[f]][gi] += 1
    home = {k: max(c, key=lambda gi: (c[gi], -gi)) for k, c in hold.items()}
    # Edit text can open an old script without resuming the job. If grouping now splits a line,
    # move all its crops with its text, including the ones we must restore when no translation fits.
    if any(len(c) > 1 for c in hold.values()):
        assigned = [[] for _ in groups]
        for gi, g in enumerate(groups):
            for f in g["files"]:
                assigned[home.get(f2b.get(f), gi)].append(f)
        groups = [{"files": files} for files in assigned]
    # crops the script says the eraser kept (a sound effect in a group with a name tag): still on the page as
    # drawn, so the group's English goes where its other crops were, not across both
    kept = {f for blk in script.get("skipped", []) if "kept by the eraser" in blk.get("skip", "") for f in blk["files"]}
    blocks = []
    for g in groups:
        ks = []
        for f in g["files"]:
            k = f2b.get(f)
            if k is not None and k not in ks:
                ks.append(k)
        if not ks:
            continue  # no text for this block (not in the script: e.g. the other half of a spread)
        # a script block with no English (translate.py's no_english) beside ones with English: a block of its own,
        # so its original text is put back instead of vanishing under the others' English
        empty = [k for k in ks if not script["blocks"][k]["text"].strip()]
        parts = [ks] if len(empty) in (0, len(ks)) else [[k for k in ks if k not in empty]] + [[k] for k in empty]
        for part in parts:
            if len(parts) == 1:  # (as it always was)
                files = [f for f in g["files"] if f not in kept] or g["files"]
            elif part is parts[0]:  # the English: every crop of the group but those of the blocks without
                files = [f for f in g["files"] if f not in kept and f2b.get(f) not in empty] or \
                    [f for f in g["files"] if f2b.get(f) not in empty]
            else:
                files = [f for f in g["files"] if f2b.get(f) in part]
            bs = [boxes[f] for f in files]
            x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
            x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
            blocks.append({"box": [max(0, int(x0)), max(0, int(y0)), int(math.ceil(x1)), int(math.ceil(y1))],
                           "text": " ".join(script["blocks"][k]["text"] for k in part), "files": files})
    return blocks


def source_char_size(stem, files, boxes):
    """Size of the source characters from the OCR: the block's area over its number of characters (a cell per
    character, with room between lines or columns). Unlike the glyph-mask measure it holds up on low-resolution
    pages, where the mask merges neighbouring columns into one blob. None without routed OCR for the page."""
    f = CROPS / stem / "ocr_routed.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text(encoding="utf-8"))

    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def inter(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    keep = []  # a crop inside a bigger crop of the same block repeats its text
    for x in sorted((x for x in files if x in r), key=lambda x: -area(boxes[x])):
        if not any(inter(boxes[x], boxes[k]) >= 0.85 * area(boxes[x]) for k in keep):
            keep.append(x)
    n = sum(len("".join(r[x]["text"].split())) for x in keep)
    if n == 0:
        return None
    a = area([min(boxes[x][0] for x in keep), min(boxes[x][1] for x in keep),
              max(boxes[x][2] for x in keep), max(boxes[x][3] for x in keep)])
    return math.sqrt(a / (1.4 * n))


def block_owners(shape, boxes):
    """The nearest text box at each pixel. Keep OpenCV's exact 3x3 distances and ties to the earlier box.
    Reuse the scratch arrays across blocks and free them before the page's balloon masks are built."""
    if not boxes:
        return None
    owner = np.zeros(shape, np.min_scalar_type(len(boxes) - 1))
    if len(boxes) == 1:
        return owner
    mask = np.ones(shape, np.uint8)
    distance = np.empty(shape, np.float32)
    closer = np.empty(shape, bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mask[y0:y1, x0:x1] = 0
        if i == 0:
            best = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        else:
            cv2.distanceTransform(mask, cv2.DIST_L2, 3, dst=distance)
            np.less(distance, best, out=closer)
            owner[closer] = i
            np.minimum(best, distance, out=best)
        mask[y0:y1, x0:x1] = 1
    return owner


def kept_stroke_tips(glyph, box, bounds, translated, disputed):
    """The nearest box can lose a stroke just outside a clipped detection. Attribute disputed ink to
    actual glyphs inside the boxes, never to the rectangle edge alone."""
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = bounds
    if not (disputed & glyph[Y0:Y1, X0:X1]).any():
        return False

    # Inspect only the local neighbourhood, also on the far side of the restoration margin.
    reach = 12
    h, w = glyph.shape
    L, T, R, B = max(0, X0 - reach), max(0, Y0 - reach), min(w, X1 + reach), min(h, Y1 + reach)
    ink = glyph[T:B, L:R]
    crop = np.s_[Y0 - T:Y1 - T, X0 - L:X1 - L]
    ours = np.zeros_like(ink)
    ours[y0 - T:y1 - T, x0 - L:x1 - L] = ink[y0 - T:y1 - T, x0 - L:x1 - L]
    if not ours.any():
        return False

    theirs = np.zeros_like(ink)
    for a, b, c, d in translated:
        if a < R and L < c and b < B and T < d:
            theirs[max(0, b - T):d - T, max(0, a - L):c - L] = True
    consider = disputed & ink[crop] & ~theirs[crop]
    if not consider.any():
        return False

    theirs_ink = theirs & ink
    n, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    ids = labels[crop][consider]
    ours_ids, theirs_ids = np.unique(labels[ours]), np.unique(labels[theirs_ink])

    # A severed stroke (e.g. the top bar of 三) may not connect to any other pixels.
    # Require nearby evidence inside the kept box, distinctly closer than any translated ink.
    distances = []
    for support in (ours, theirs_ink):
        closest = np.full(n, np.inf, np.float32)
        d = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
        np.minimum.at(closest, ids, d[crop][consider])
        distances.append(closest)
    to_ours, to_theirs = distances
    selected = (to_ours <= reach) & (to_ours + 1 <= to_theirs)
    selected[ours_ids] = True
    selected[theirs_ids] = False
    selected[0] = False
    # The ink mask may exclude antialiased edge pixels. Recover that fringe only outside other boxes.
    return dilate(selected[labels], 1)[crop] & disputed & ~theirs[crop]


def letter_page(stem, script, page_size_override=None, measured=None, measure_only=False):
    """Letter one page. measured: a dict shared by the two passes of a chapter run, holding each block's largest
    fitting size (the expensive search) so the second pass reuses it. measure_only: stop once the page size is
    known and return (None, page_size); page_size is None when no block fits."""
    set_lang(script.get("lang", "en"))  # (its font, direction and rules; ValueError for one not offered)
    det = json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))
    orig = np.asarray(Image.open(PAGES / det["page"]).convert("RGB"))
    erased = np.asarray(Image.open(ERASE / f"{stem}.ours.png").convert("RGB"))
    from group import read_masks
    glyph, bubbles = read_masks(DET, stem, det)
    H, W = glyph.shape
    min_size = min(MIN_SIZE, max(6, int(H / 110)))
    panels = [x["box"] for x in det["koharu"] if x["cls"] == "panel"]
    ogk_bubbles = [x["box"] for x in det["ogkalu"] if x["cls"] == "bubble"]
    blocks = load_blocks(stem, script, masks=(glyph, bubbles))
    boxes_all = {x["file"]: x["box"] for x in json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8"))}
    from ocr_route import load_json
    protected = []
    for key in load_json(CROPS / stem / "skip.json", default=[]):
        if key not in boxes_all:
            continue
        x0, y0, x1, y1 = map(round, boxes_all[key])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x0 < x1 and y0 < y1:
            protected.append((x0, y0, x1, y1))

    def leave_protected(region):
        # A manual skip reserves space even when it is not one of the translated blocks.
        for x0, y0, x1, y1 in protected:
            region[y0:y1, x0:x1] = False
        return region

    # 1) which bubble each block belongs to; measure the source characters and colours
    for b in blocks:
        x0, y0, x1, y1 = b["box"]
        area = max(1, (x1 - x0) * (y1 - y0))
        scores = [bm[y0:y1, x0:x1].sum() / area for bm in bubbles]
        k = int(np.argmax(scores)) if scores else -1
        b["bubble"] = k if k >= 0 and scores[k] >= 0.45 else None
        gb = glyph[y0:y1, x0:x1]
        b["jp"] = jp_char_size(gb)
        core = erode(gb, 1) if erode(gb, 1).sum() > 20 else gb
        px = orig[y0:y1, x0:x1][core]
        b["color"] = np.median(px, 0) if len(px) else np.array([20, 20, 20], np.float32)
        ring = dilate(gb, 4) & ~dilate(gb, 1)
        b["ring"] = np.median(orig[y0:y1, x0:x1][ring], 0) if ring.any() else None
        if b["ring"] is not None and len(px) >= 20:
            # at low resolution the glyph mask covers whole letter shapes, so the median mixes the strokes with the
            # background between them (white caption letters on a black band came out grey). The text colour is
            # then the glyph pixels farthest from the surroundings; crisp masks (median ~ those pixels) keep theirs.
            dist = np.abs(px.astype(np.float32) - b["ring"]).max(1)
            far = np.median(px[dist >= np.percentile(dist, 60)], 0)
            # ...but hollow lettering (white letters drawn with a black outline, common in sound effects) has its
            # contrasting pixels at the edge of the mask, not in its core: there the median is closer to the truth
            sub = orig[y0:y1, x0:x1].astype(np.float32)
            edge, core2 = gb & ~erode(gb, 2), erode(gb, 2)
            thr = 0.5 * float(dist.max())

            def far_share(m):
                return float((np.abs(sub[m] - b["ring"]).max(1) > thr).mean()) if m.any() else 0.0
            hollow = far_share(edge) > far_share(core2) + 0.25
            if not hollow and abs(lum(b["color"]) - lum(b["ring"])) < 0.6 * abs(lum(far) - lum(b["ring"])):
                b["color"] = far
        b["tilt"] = text_tilt(gb)

    sizes = [SIZE_PER_SRC * b["jp"] for b in blocks if b["jp"]]
    base = float(np.median(sizes)) if sizes else H / 55
    for b in blocks:
        # signs, titles and big shouts: source letters much larger than the page's text. They may be set larger
        # than dialogue and do not count towards the page's dialogue size. Two independent estimates must agree,
        # since each fails in its own way: area per OCR character (too big when the OCR under-reads a dense block)
        # and area per glyph shape in the mask (too big when the mask merges letters, at low resolution).
        cs = source_char_size(stem, b["files"], boxes_all)
        x0, y0, x1, y1 = b["box"]
        n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(glyph[y0:y1, x0:x1].astype(np.uint8))
        shapes = int((st_cc[1:, cv2.CC_STAT_AREA] >= 8).sum())
        cs_cc = math.sqrt((x1 - x0) * (y1 - y0) / (1.4 * shapes)) if shapes else None
        b["src"] = SIZE_PER_SRC * min(cs, cs_cc) if cs and cs_cc else None
        b["big"] = bool(b["src"] and b["src"] >= 1.6 * base)

    # space allocation: every page pixel belongs to the nearest text block (by distance to its original box),
    # so expanded regions of neighbouring blocks can never overlap
    owner = block_owners((H, W), [b["box"] for b in blocks])

    # bubbles the detector missed: in the erased page, the plain area around the text enclosed by a drawn
    # outline (flood region bounded by edges) is a balloon if it is compact and uniform in colour
    gray = cv2.cvtColor(erased, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), disk(1)) > 0

    page_cc = {}

    def traced_balloon(b):
        x0, y0, x1, y1 = b["box"]
        area_box = (x1 - x0) * (y1 - y0)
        # the second detector (ogkalu) often finds balloons the first one missed. Inside its box the balloon
        # is traced with the box as a wall, because balloons that run into the white gutter between panels
        # would otherwise leak into the whole page margin. Compact CJK text is much smaller than its balloon,
        # so the traced shape may be as large as that box. Without a hint, a balloon hugs its text.
        cxt, cyt = (x0 + x1) / 2, (y0 + y1) / 2
        hint = [q for q in ogk_bubbles if q[0] <= cxt <= q[2] and q[1] <= cyt <= q[3]]
        q = min(hint, key=lambda q: (q[2] - q[0]) * (q[3] - q[1])) if hint else None
        # the work is done in a window C that holds the traced shape with 12 px to spare (the closing below
        # reaches 10 px), which gives the same shape as tracing over the whole page
        if q is not None:
            qw, qh = q[2] - q[0], q[3] - q[1]
            wy0, wy1 = max(0, int(q[1] - 0.03 * qh)), min(H, int(q[3] + 0.03 * qh))
            wx0, wx1 = max(0, int(q[0] - 0.03 * qw)), min(W, int(q[2] + 0.03 * qw))
            if wy1 <= wy0 or wx1 <= wx0:
                return None
            C = window((H, W), [(wy0, wy1, wx0, wx1)], 12)
            free = np.zeros((C[1] - C[0], C[3] - C[2]), bool)  # free pixels inside the wall only
            free[wy0 - C[0]:wy1 - C[0], wx0 - C[2]:wx1 - C[2]] = ~edges[wy0:wy1, wx0:wx1]
            n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        else:
            if "lab" not in page_cc:  # without a wall every block traces in the same page-wide components
                page_cc["lab"] = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)[1]
            C, lab = (0, H, 0, W), page_cc["lab"]
        inner = lab[max(y0, C[0]) - C[0]:min(y1, C[1]) - C[0], max(x0, C[2]) - C[2]:min(x1, C[3]) - C[2]]
        vals, cnt = np.unique(inner[inner > 0], return_counts=True)
        if len(vals) == 0:
            return None
        comp = lab == vals[np.argmax(cnt)]
        if q is None:  # the shape's own window
            cb = mask_box(comp)
            C2 = window((H, W), [cb], 12)
            comp = comp[C2[0]:C2[1], C2[2]:C2[3]]
            C = C2
        limit = 1.3 * qw * qh if q is not None else 3 * area_box

        def sized(comp):
            """A shape of a balloon's size that stays clear of the page's edge: its box in C, else None."""
            cy0, cy1, cx0, cx1 = mask_box(comp)
            # the inside is at least 80% of the text's box, or half of it for a balloon several letters across: a
            # balloon its text fills (vertical text in a thought cloud) has an inside smaller than the detector's
            # box, which reaches into the outline (0.67-0.73, ~150 px across, measured 2026-11-07). Small name
            # labels trace to 0.51-0.66 of their box too; look for their actual paper separately (printed_label)
            lo = 0.5 if min(cy1 - cy0, cx1 - cx0) >= 4 * base else 0.8
            if not (lo * area_box <= comp.sum() <= limit):
                return None
            if cy0 + C[0] == 0 or cx0 + C[2] == 0 or cy1 + C[0] == H or cx1 + C[2] == W:
                return None
            return cy0, cy1, cx0, cx1
        if sized(comp) is None:
            return None
        sub = erased[C[0]:C[1], C[2]:C[3]]
        if float(lum(sub[comp]).std()) > 18:  # art, not a balloon interior...
            # ...or a balloon with a soft edge: with no outline for the edges to follow, the flood took the picture
            # around it too (a white cloud on a pale sky; its English was then set as free text, wider than the
            # balloon). Inside the second detector's box the balloon is the area of the erased text's own colour
            # around the text: the same shape for any tolerance from 8 to 30 on that page
            if q is None:
                return None
            col = np.median(erased[y0:y1, x0:x1].reshape(-1, 3), 0).astype(np.int16)
            like = np.zeros(comp.shape, bool)
            like[wy0 - C[0]:wy1 - C[0], wx0 - C[2]:wx1 - C[2]] = \
                near_colour(erased[wy0:wy1, wx0:wx1], col, 16)
            lab = cv2.connectedComponents(like.astype(np.uint8), connectivity=4)[1]
            inner = lab[max(y0, C[0]) - C[0]:min(y1, C[1]) - C[0], max(x0, C[2]) - C[2]:min(x1, C[3]) - C[2]]
            vals, cnt = np.unique(inner[inner > 0], return_counts=True)
            if len(vals) == 0:
                return None
            comp = lab == vals[np.argmax(cnt)]
            if sized(comp) is None:
                return None
        g = glyph[y0:y1, x0:x1]
        if g.sum() > 20:
            gy0, gy1, gx0, gx1 = max(y0, C[0]), min(y1, C[1]), max(x0, C[2]), min(x1, C[3])
            near = dilate(comp, 3)[gy0 - C[0]:gy1 - C[0], gx0 - C[2]:gx1 - C[2]]
            if (near & glyph[gy0:gy1, gx0:gx1]).sum() < 0.85 * g.sum():
                return None  # the shape does not enclose this text: a patch of the drawing, not its balloon
        filled = np.zeros((H, W), bool)
        filled[C[0]:C[1], C[2]:C[3]] = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE, disk(5)) > 0
        return filled

    # 2) the region each block may use
    reg = ERASE / f"{stem}.regions.json"
    regions = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else []  # optional for old jobs and standalone lettering
    cards = [r["box"] for r in regions if r.get("method") == "card" and not r.get("in_bubble")]

    def printed_label(i, b):
        """A name on a small, bordered card belongs inside the paper, not across the frame. The eraser's
        'card' fill alone isn't enough (it works on open paper too): require a closed, nearly rectangular
        patch of the erased colour, about the size of the text box. Leave the clip and folded corners out."""
        x0, y0, x1, y1 = b["box"]
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if not (0 < h < w and cx < W and cy < H):
            return None
        if not any(left <= cx < right and top <= cy < bottom for left, top, right, bottom in cards):
            return None
        y, u, x, r = window((H, W), [(y0, y1, x0, x1)], h + 2)
        sub = erased[y:u, x:r]
        box = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        col = np.median(sub[box].reshape(-1, 3), 0).astype(np.int16)
        like = near_colour(sub, col, 20)
        _, lab, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=4)
        k = lab[cy - y, cx - x]
        if not k:
            return None
        a, t, width, height, area = (int(v) for v in stats[k])
        if (not a or not t or a + width == sub.shape[1] or t + height == sub.shape[0]
                or height > 3 * base or width < 1.5 * height or area < 0.9 * width * height or area > 3 * w * h):
            return None
        face = lab == k
        if face[box].mean() < 0.5:
            return None
        # A detector can take the coloured frame for part of the name. Sample only strokes the eraser
        # removed inside the card, favouring the solid stroke over its lighter antialiasing.
        original = orig[y:u, x:r][box]
        change = np.abs(original.astype(np.int16) - sub[box]).max(2)
        ink = face[box] & (change > 20)
        if ink.sum() < 12:
            return None
        b["color"] = np.median(original[ink & (change >= np.percentile(change[ink], 60))], 0)
        b["ring"] = None  # the frame isn't an outline; add contrast only when the ink itself needs it
        if abs(lum(col) - lum(b["color"])) < 90:
            b["ring"] = (255, 255, 255) if lum(b["color"]) < 128 else (0, 0, 0)
        face &= owner[y:u, x:r] == i
        b["label"] = x, y, face
        region = np.zeros((H, W), bool)
        region[y:u, x:r] = erode(face, max(1, round(0.06 * height)))
        return region

    def caption_box(b, pan):
        """The flat, non-paper area a free block's text sits in (its erased box is one uniform colour, not
        white): the rectangle of that colour around the text, inside the block's panel and clear of other
        text still on the page, minus a margin; else None."""
        x0, y0, x1, y1 = b["box"]
        sub = erased[y0:y1, x0:x1].reshape(-1, 3).astype(np.int16)
        if len(sub) < 20:
            return None
        col = np.median(sub, 0)
        if lum(col) > 200 or (np.abs(sub - col).max(1) < 25).mean() < 0.9:
            return None  # paper, or not one colour (art): the box-based region stays
        like = near_colour(erased, col.astype(np.int16), 25)
        there = glyph & ~like  # source text that is still on the erased page: never read, or kept (a sound effect)
        if pan:
            p = min(pan, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
            lim = np.zeros_like(like)
            lim[max(0, int(p[1])):int(p[3]), max(0, int(p[0])):int(p[2])] = True
            like &= lim
        n, lab = cv2.connectedComponents(like.astype(np.uint8), connectivity=4)
        ids, cnt = np.unique(lab[y0:y1, x0:x1], return_counts=True)
        cnt, ids = cnt[ids > 0], ids[ids > 0]
        if not len(ids):
            return None
        band = fill_holes(lab == ids[np.argmax(cnt)])
        if band.sum() > 0.25 * H * W:
            return None  # the colour is all over the page: where the band ends can't be told from it
        # the band or panel itself is the rectangle of that colour around the text: as wide as the colour runs
        # beside the text, then up and down while a row is still all that colour. The colour often runs on into
        # the artwork (a black subtitle strip under a dark picture), and that is not the text's area: with it the
        # margin was taken from the whole shape (49 px for a 64 px strip) and the lines were centred on its
        # middle, so the English was set up in the picture, or nothing fitted and the source text stayed
        full = 0.97
        col_ok = band[y0:y1].mean(0) >= full
        # ...a break of about a character is not where the band ends: a thin line beside a subtitle, a patch the
        # eraser left at the text's end (on 240 subtitle lines the breaks were 1-2 px, 25 px, or over 200 px)
        gap = int(round(1.5 * (b["jp"] or min(x1 - x0, y1 - y0))))
        col_ok = cv2.morphologyEx(col_ok.astype(np.uint8)[None, :], cv2.MORPH_CLOSE,
                                  np.ones((1, gap + 1), np.uint8))[0] > 0
        # ...but other text still on the page is: a second sentence in the same strip that was never read (the
        # English was centred in the strip, on top of it), a sound the eraser kept. Its letters are holes in the
        # band's colour, so the band itself does not show them. A line of text is the glyph pixels left on the
        # erased page that run on for more than that character and a half, along a row or down a column; less
        # is the patch at the text's end again
        text = np.zeros_like(band)
        for kernel in (np.ones((1, gap + 1), np.uint8), np.ones((gap + 1, 1), np.uint8)):
            run = cv2.morphologyEx(there.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            text |= cv2.morphologyEx(run, cv2.MORPH_OPEN, kernel) > 0
        col_ok &= ~text[y0:y1].any(0)
        a, c = x0, x1
        while a > 0 and col_ok[a - 1]:
            a -= 1
        while c < W and col_ok[c]:
            c += 1
        row_ok = (band[:, a:c].mean(1) >= full) & ~text[:, a:c].any(1)
        t, u = y0, y1
        while t > 0 and row_ok[t - 1]:
            t -= 1
        while u < H and row_ok[u]:
            u += 1
        if (u - t) * (c - a) < 2 * max(1, (x1 - x0) * (y1 - y0)):
            return None  # hardly more than the text's own box
        rect = np.zeros_like(band)
        rect[t:u, a:c] = True  # the whole rectangle: a stray pixel or a thin mark in it does not split the lines
        return erode(rect, max(4, int(round(0.12 * min(u - t, c - a)))))

    near = {}

    def near_bubbles():
        """Every balloon grown by 20 px, once per page (the union's dilation is the union of the dilations)."""
        if "m" not in near:
            u = np.zeros(bubbles[0].shape, bool)
            for bb in bubbles:  # one at a time: stacking them all would take n x the page in RAM
                u |= bb
            near["m"] = dilate(u, 20)
        return near["m"]

    def free_region(i, b):
        # free text: Japanese columns are tall and narrow; English needs width. Grow the box sideways
        # within its panel and its share of the page, away from every balloon.
        x0, y0, x1, y1 = b["box"]
        w, h = x1 - x0, y1 - y0
        cxb = (x0 + x1) / 2
        nw = max(w * 1.6, min(1.15 * h, 3.5 * w), 2.2 * h if w > h else 0)  # English needs width
        nx0, nx1 = int(cxb - nw / 2), int(cxb + nw / 2)
        ny0, ny1 = int(y0 - 0.03 * h), int(y1 + 0.03 * h)
        pan = [p for p in panels if p[0] <= cxb <= p[2] and p[1] <= (y0 + y1) / 2 <= p[3]]
        if pan:
            p = min(pan, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
            nx0, ny0 = max(nx0, int(p[0]) + 8), max(ny0, int(p[1]) + 8)
            nx1, ny1 = min(nx1, int(p[2]) - 8), min(ny1, int(p[3]) - 8)
        R = np.zeros((H, W), bool)
        R[max(0, ny0):min(H, ny1), max(0, nx0):min(W, nx1)] = True
        R[y0:y1, x0:x1] = True
        if bubbles:
            R &= ~near_bubbles()
        R &= owner == i
        # a caption box (a black band, a coloured panel: one flat colour that isn't paper) is the block's area:
        # the detector's box only covers the source letters ("そう" in a band as wide as the panel)
        cb = caption_box(b, pan)
        if cb is not None and (cb & (owner == i)).sum() > R.sum():
            return leave_protected(cb & (owner == i))
        # on plain paper, keep clear of drawings (ink that survived erasing); over art the outline handles it
        sub = background_pixels(erased, R)
        if len(sub) and lum(np.median(sub, 0)) > 215 and float(lum(sub).std()) < 40:
            ink = (gray < 150) & R
            R2 = R & ~dilate(ink, 7)
            if R2.sum() >= 0.5 * R.sum():  # if drawings fill the area, use it anyway (with an outline)
                R = R2
        return leave_protected(R)

    bub_box = {}
    for i, b in enumerate(blocks):
        label = printed_label(i, b) if cards and b["bubble"] is None else None
        if b["bubble"] is not None:
            bm = bubbles[b["bubble"]]
            if b["bubble"] not in bub_box:
                bub_box[b["bubble"]] = mask_box(bm)
            bb = bub_box[b["bubble"]]
        else:
            bm = traced_balloon(b) if label is None else None
            if bm is not None:
                bb = mask_box(bm)
        if bm is not None:
            # margin from the balloon's own thickness where the text sits (its inscribed radius there), not from
            # the mask's bounding box, which a tail or a connector to the next balloon can make much larger.
            # For an ordinary oval this equals the old 7% of the short side.
            # (Each step below runs in a window around the balloon and its text; see window().)
            x0_, y0_, x1_, y1_ = b["box"]
            if y1_ > y0_ and x1_ > x0_:
                bx = (y0_, y1_, x0_, x1_)
                D = window((H, W), [bb, bx], 2)  # the 5x5 distance mask steps up to 2 px: a 2 px margin of zeros
                dt = cv2.distanceTransform(bm[D[0]:D[1], D[2]:D[3]].astype(np.uint8), cv2.DIST_L2, 5)
                r_in = float(dt[max(y0_, D[0]) - D[0]:min(y1_, D[1]) - D[0],
                                max(x0_, D[2]) - D[2]:min(x1_, D[3]) - D[2]].max())
            else:
                r_in = 0.0
            m_box = 0.07 * min(bb[1] - bb[0], bb[3] - bb[2])
            m = max(4, int(round(min(m_box, 0.14 * r_in) if r_in > 0 else m_box)))
            if b["bubble"] is not None:
                # the detector's mask can stop short of the balloon's own text (a balloon opening into the page
                # margin, an "!" left out as a hole): the balloon contains the area its text occupied (now
                # erased to the balloon colour) and has no holes
                x0, y0, x1, y1 = b["box"]
                bx = (y0, min(y1, H), x0, min(x1, W))
                V = window((H, W), [bb, (bx[0] - m - 4, bx[1] + m + 4, bx[2] - m - 4, bx[3] + m + 4)], 1)
                bmw = bm[V[0]:V[1], V[2]:V[3]]
                gt = np.zeros_like(bmw)
                gt[bx[0] - V[0]:bx[1] - V[0], bx[2] - V[2]:bx[3] - V[2]] = glyph[bx[0]:bx[1], bx[2]:bx[3]]
                inner = bmw & ~dilate(gt, 3)
                if inner.sum() > 50 and gt.any():
                    ew = erased[V[0]:V[1], V[2]:V[3]]
                    col = np.median(ew[inner], 0).astype(np.float32)
                    like = near_colour(ew, col, 30)
                    # grow only through balloon-coloured pixels connected to the detected shape: never across
                    # the outline into a neighbouring balloon
                    cand = (bmw | (dilate(gt, m + 4) & like)).astype(np.uint8)
                    n2, lab2 = cv2.connectedComponents(cand, connectivity=4)
                    keep = np.unique(lab2[bmw])
                    bm = np.zeros((H, W), bool)
                    bm[V[0]:V[1], V[2]:V[3]] = fill_holes(np.isin(lab2, keep[keep > 0]))
                    bb = mask_box(bm)
                # ...and can miss part of the balloon itself (a lobe that runs into the page margin): the traced
                # interior (flood fill inside the second detector's box) completes it when the two agree
                tb = traced_balloon(b)
                if tb is not None and (tb & bm).sum() >= 0.6 * tb.sum():
                    bm = bm | tb
                    bb = mask_box(bm)
            E = window((H, W), [bb], m + 2)  # erosion by m: a margin of zeros wider than m
            b["R"] = np.zeros((H, W), bool)
            b["R"][E[0]:E[1], E[2]:E[3]] = erode(bm[E[0]:E[1], E[2]:E[3]], m) & (owner[E[0]:E[1], E[2]:E[3]] == i)
            b["kind"] = "bubble" if b["bubble"] is not None else "traced"
        elif label is not None:
            b["R"] = label
            b["kind"] = "card"
        else:
            b["R"] = free_region(i, b)
            b["kind"] = "free"
        leave_protected(b["R"])
        # shouting: a burst balloon, or a short exclamation; it is set bigger and bolder
        b["spikes"] = spike_count(bm) if bm is not None else 0
        b["spiky"] = b["spikes"] >= 6
        t = b["text"]
        b["loud"] = any(q in t for q in ("!!", "?!", "!?", "！！", "？！")) and len(t.split()) <= 8
        b["shout"] = b["spiky"] or b["loud"]
        # slanted text (signs, captions set at an angle): fit it in a straightened frame, draw it back slanted
        b["R_page"], b["rot"] = b["R"], None
        letters = sum(ch.isalpha() for ch in b["text"])
        if b["kind"] == "free" and 4 <= abs(b["tilt"]) <= 35 and letters >= 4:
            x0, y0, x1, y1 = b["box"]
            c0 = ((x0 + x1) / 2, (y0 + y1) / 2)
            Mr = cv2.getRotationMatrix2D(c0, -b["tilt"], 1.0)
            b["R"] = cv2.warpAffine(b["R"].astype(np.uint8), Mr, (W, H), flags=cv2.INTER_NEAREST) > 0
            b["rot"] = (c0, b["tilt"])

    # 3) sizing in two passes: largest size each block can take, then one page size for all of them
    def positions(lay, cx):
        # one centre axis for all lines (as a letterer sets them): the balloon centre, shifted just enough that
        # every line fits centred on it; only if no common axis exists is each line clamped on its own
        lo = max(a + lw / 2 for _, (a, bb, _), lw in lay["lines"])
        hi_ax = min(bb - lw / 2 for _, (a, bb, _), lw in lay["lines"])
        axis = min(max(cx, lo), hi_ax) if lo <= hi_ax else cx
        pos = []  # (text, x, y, font): runs of text on their baselines
        for segs, (a, bb, base_y), lw in lay["lines"]:
            xl = min(max(axis - lw / 2, a), bb - lw)  # line centred on the axis, inside its interval
            for t, st, off in segs:
                pos.append((t, xl + off, base_y, lay["fonts"][st]))
        return pos

    def stroke_width(b, size, outline):
        if outline:
            return max(2, int(round((0.16 if b["kind"] == "free" else 0.13) * size)))
        # slight embolden for large sizes (1 px from ~34 px), more for shouts; small text stays crisp
        return max(1, int(round(0.03 * size))) if b["shout"] else int(0.03 * size)

    def fits_protection(b, lay, size):
        if not protected:
            return True
        # The fitting interval covers advances, not every accent or possible outline. Check the
        # maximum stroke before drawing, so restoring the protected pixels cannot cut a translation.
        style = dict(anchor="ls", stroke_width=stroke_width(b, size, True), **kw())
        for text, x, y, fnt in positions(lay, b["cx"]):
            l, t, r, d = fnt.getbbox(text, **style)
            x0, y0, x1, y1 = math.floor(x) + l, math.floor(y) + t, math.ceil(x) + r, math.ceil(y) + d
            if b["rot"]:
                centre, angle = b["rot"]
                mat = cv2.getRotationMatrix2D(centre, angle, 1.0)
                corners = np.array([[x0, y0, 1], [x0, y1, 1], [x1, y0, 1], [x1, y1, 1]]) @ mat.T
                x0, y0 = corners.min(0) - 2  # bicubic raster fringe
                x1, y1 = corners.max(0) + 2
            if any(x0 < c and a < x1 and y0 < d and t < y1 for a, t, c, d in protected):
                return False
        return True

    def do_fit(b, size, lv):
        lay = fit(b["R"], b["words"], size, b["cx"], b["cy"], hyphenate=lv)
        if lay and not fits_protection(b, lay, size):
            return None
        if lay and b["kind"] == "card":
            # On a small label a single accent, italic overhang or stroke can cross the frame even when its
            # advance fits. Try the actual ink in this small window; take a smaller size rather than clip it.
            left, top, face = b["label"]
            ink = Image.new("L", (face.shape[1], face.shape[0]))
            pen = ImageDraw.Draw(ink)
            style = dict(anchor="ls", stroke_width=stroke_width(b, size, b["ring"]), **kw())
            for text, x, y, fnt in positions(lay, b["cx"]):
                # A detached tone mark can land entirely outside this window and disappear from the test.
                xy = x - left, y - top
                x0, y0, x1, y1 = pen.textbbox(xy, text, font=fnt, **style)
                if x0 < 0 or y0 < 0 or x1 > ink.width or y1 > ink.height:
                    return None
                pen.text(xy, text, font=fnt, fill=255, **style)
            if np.asarray(ink)[~face].any():
                return None
        return lay

    def max_size(b, lv, hi, lo=None):
        lo = min_size if lo is None else lo
        c = mask_centre(b["R"])
        if c is None:
            return None
        b["cy"], b["cx"] = c[0], int(round(c[1]))
        for sz in range(int(round(hi)), lo - 1, -1):
            if do_fit(b, sz, lv):
                return sz
        return None

    hi = base * 1.3

    def hi_b(b):
        h = hi * (1.6 if b.get("shout") else 1.0)  # a shout may fill its burst balloon
        return max(h, min(0.85 * b["src"], 2.5 * base)) if b.get("big") else h
    for i, b in enumerate(blocks):
        b["words"] = parse_words(b["text"])
        if unsupported_rtl(b["words"]):
            b["keep_reason"] = "unsupported RTL glyph"
            b["words"] = []  # both passes: don't size, shorten or partially render this balloon
        if not b["words"]:  # no English for it (the translator gave none): its original text is put back below
            b["max"] = None
            continue
        key = f"{b['box']}|{b['text']}"
        if measured is not None and key in measured:  # same region and text: the same result as the search
            b["max"] = measured[key]
            c = mask_centre(b["R"])
            if c is not None:
                b["cy"], b["cx"] = c[0], int(round(c[1]))
            continue
        b["max"] = max_size(b, 0, hi_b(b))
        if measured is not None:
            measured[key] = b["max"]
    dialogue = [b["max"] for b in blocks if b["max"] and 3 <= len(b["words"]) <= 40 and not b["big"]]
    # one size for the page's dialogue: what a typical balloon allows. With fewer than three dialogue blocks a
    # single tight balloon would set it for everything, so the source lettering size (base) votes as a prior
    pool = dialogue + [base] * max(0, 3 - len(dialogue))
    page_size = float(np.percentile(pool, 50))
    page_size = min(page_size, base * 1.25)
    if measure_only:
        return None, (page_size if any(b["max"] for b in blocks) else None)
    if page_size_override:  # chapter-wide size: every page of a chapter is set at the same size
        page_size = float(page_size_override)
    target = page_size * 1.06
    for b in blocks:
        b["hyph"] = 0
        m0 = b["max"]
        if not b["words"] or (m0 is not None and m0 >= 0.85 * page_size):
            continue  # no English (its original text is kept), or fits at (near) page size: never hyphenate
        for lv in (1, 2):  # dictionary hyphens first; 3-letter chunks only if still nothing fits
            m = max_size(b, lv, target, (m0 or min_size - 1) + 2)
            if m is not None:
                b["max"], b["hyph"] = m, lv
                break
            if m0 is not None:
                break  # level 2 is only for blocks that do not fit at all
    for i, b in enumerate(blocks):
        if b["max"] is None and b["kind"] in ("bubble", "traced") and b["words"]:  # not across a card's frame
            b["R"], b["kind"], b["hyph"] = free_region(i, b), "free", 0
            b["R_page"], b["rot"] = b["R"], None  # background and outline are judged on the region actually used
            b["max"] = max_size(b, 0, hi_b(b))

    def compact_dialogue(b, size, bg):
        # Before asking for a shorter line, try up to three slightly larger sizes with less leading. Never
        # squeeze an accent into the line above, hang ink over the inset, or move type onto art needing a halo.
        R, paper = b["R"], lum(bg)
        for sz in range(min(round(page_size), size + 4), size + 1, -1):
            alt = fit(R, b["words"], sz, b["cx"], b["cy"], compact=True)
            if not alt or len(alt["lines"]) < 2 or not fits_protection(b, alt, sz):
                continue
            if alt["lines"][-1][2] < 0.35 * max(line[2] for line in alt["lines"]):
                continue  # no tiny last word
            pos = positions(alt, b["cx"])
            if "".join(t.replace(" ", "") for t, *_ in pos) != "".join(w for w, _ in b["words"]):
                continue
            rows = {}
            pad = max(2, sz // 6)  # same neighbourhood as the halo check
            for t, x, y, f in pos:
                a, u, c, v = f.getbbox(t, anchor="ls", stroke_width=stroke_width(b, sz, None))
                x0, x1 = math.floor(x) + a, math.ceil(x) + c
                y0, y1 = math.floor(y) + u, math.ceil(y) + v
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H or not R[y0:y1, x0:x1].all():
                    break
                near = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                if near.min() < paper - 59 or near.max() > paper + 59:  # 60, allowing for rounding
                    break
                top, bottom = rows.get(y, (y0, y1))
                rows[y] = min(top, y0), max(bottom, y1)
            else:
                spans = list(rows.values())
                if all(top - prev >= max(2, round(0.12 * sz)) for (_, prev), (top, _) in zip(spans, spans[1:])):
                    return alt
        return None

    def final_layout(b, size):
        for lv in sorted({b["hyph"], 2}):
            lay = do_fit(b, size, lv)
            if lay:
                return lay
        return None

    layout = []
    canvas = Image.fromarray(erased.copy())
    draw = ImageDraw.Draw(canvas)

    def keep_source(b, why="no fit"):
        """Mark this block for restoration once we know which neighbours were actually lettered."""
        layout.append({"box": b["box"], "kind": "source-kept", "size": 0, "max": None, "base": round(base, 1),
                       "page_size": round(page_size, 1), "lines": [], "outline": None,
                       "crossing": 0, "shout": False, "spikes": 0, "tilt": 0, "tight": False, "color": [],
                       "src_size": None, "why": why})
    for i, b in enumerate(blocks):
        if not b["words"]:
            why = b.get("keep_reason", "no English")
            print(f"  ! {why} for the block at {b['box']}; original text kept")
            keep_source(b, why)
            continue
        if b["max"] is None:
            ys_, xs_ = np.nonzero(b["R"])
            dims = (int(np.ptp(xs_)) + 1, int(np.ptp(ys_)) + 1, int(b["R"].sum())) if len(ys_) else (0, 0, 0)
            print(f"  ! no fit: {b['text'][:40]!r} kind={b['kind']} region w,h,px={dims}; original text kept")
            keep_source(b)
            continue
        size = int(min(b["max"], round(page_size * (1.6 if b["spiky"] else 1.25 if b["shout"] else 1.06))))
        src = b["src"]
        if src and src >= 1.6 * page_size:
            # a sign, a title or a big shout: its source letters are much larger than the dialogue's, so the English
            # follows them instead of the page's dialogue size (still never beyond what fits)
            size = int(min(b["max"], max(size, round(min(0.85 * src, 2.5 * page_size)))))
        lay = final_layout(b, size)
        if lay is None and size != b["max"]:  # the final size was never tested on its own; the max is known to fit
            size = b["max"]
            lay = final_layout(b, size)
        if lay is None and b["kind"] in ("bubble", "traced"):  # its text is already erased: set it next to the balloon
            b["R"], b["kind"], b["hyph"] = free_region(i, b), "free", 0
            b["R_page"], b["rot"] = b["R"], None
            m = max_size(b, 0, hi_b(b))
            if m is not None:
                b["max"] = m
                size = int(min(m, round(page_size * (1.6 if b["spiky"] else 1.25 if b["shout"] else 1.06))))
                lay = final_layout(b, size) or (final_layout(b, m) if m != size else None)
                size = size if lay is None or lay["size"] == size else m
        if lay is None:
            print(f"  ! no layout at {size} px: {b['text'][:40]!r} kind={b['kind']}; original text kept")
            keep_source(b)
            continue
        # colours: keep the original text colour; outline if the original had one or the text is over art
        tc = tuple(int(v) for v in b["color"])
        bgpx = background_pixels(erased, b["R_page"])
        bg = np.median(bgpx, 0)
        busy = float(lum(bgpx).std())
        outline = None
        if b["kind"] == "card":
            outline = b["ring"]
        elif b["ring"] is not None and abs(lum(b["ring"]) - lum(tc)) > 80 and abs(lum(b["ring"]) - lum(bg)) > 18:
            outline = tuple(int(v) for v in b["ring"])
        elif b["kind"] == "free" and (busy > 22 or abs(lum(bg) - lum(tc)) < 90):
            outline = (255, 255, 255) if lum(tc) < 128 else (0, 0, 0)
        # Only crowded English dialogue already in a balloon, not labels, shouts, titles or a no-fit fallback.
        if (LANG.code == "en" and size < 0.75 * page_size and b["kind"] in ("bubble", "traced")
                and not (b["shout"] or b["big"] or outline) and 4 <= len(b["words"]) <= 40):
            alt = compact_dialogue(b, size, bg)
            if alt:
                lay, size = alt, alt["size"]
                b["max"] = size
        # where will the letters land? if drawn lines (panel art, speed lines, screentone) pass behind them,
        # give the text a white (or black) halo so it stays readable, the way scanlators do
        pos = positions(lay, b["cx"])
        foot = Image.new("L", (W, H), 0)
        fd = ImageDraw.Draw(foot)
        for text, x, y, fnt in pos:
            fd.text((x, y), text, font=fnt, fill=255, anchor="ls", **kw())
        if b["rot"]:  # footprint back in page coordinates
            foot = foot.rotate(b["rot"][1], center=b["rot"][0], resample=Image.NEAREST)
        text_box = foot.getbbox()  # where the letters are on the page (the desktop app outlines it in Edit text)
        crossing = 0  # a label's ink is already checked against the paper; padding it would pick up the frame
        if b["kind"] != "card":
            under = under_ink(erased, foot, text_box, max(2, size // 6))
            crossing = int((np.abs(lum(under) - lum(bg)) > 60).sum()) if len(under) else 0  # line-art pixels
            if outline is None and crossing > max(12, 0.002 * len(under)):
                outline = (255, 255, 255) if lum(tc) < 128 else (0, 0, 0)
        sw = stroke_width(b, size, outline)
        fill_stroke = outline or tc
        if b["rot"]:
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            for text, x, y, fnt in pos:
                ld.text((x, y), text, font=fnt, fill=tc + (255,), anchor="ls",
                        stroke_width=sw, stroke_fill=tuple(fill_stroke) + (255,), **kw())
            layer = layer.rotate(b["rot"][1], center=b["rot"][0], resample=Image.BICUBIC)
            canvas.paste(layer, (0, 0), layer)
        else:
            for text, x, y, fnt in pos:
                draw.text((x, y), text, font=fnt, fill=tc, anchor="ls",
                          stroke_width=sw, stroke_fill=fill_stroke, **kw())
        layout.append({"box": b["box"], "kind": b["kind"], "size": size, "max": b["max"],
                       "base": round(base, 1), "page_size": round(page_size, 1),
                       "lines": [q[0] for q in pos], "outline": outline,
                       "crossing": crossing, "shout": b["shout"], "spikes": b["spikes"], "tilt": round(b["tilt"], 1) if b["rot"] else 0,
                       # the balloon is too small for this wording: the translator is asked for a shorter line
                       "tight": bool(size < 0.75 * page_size),
                       "color": [int(v) for v in tc], "src_size": round(src, 1) if src else None,
                       # the English as set, with its outline: "box" is the source text's
                       "text_box": [max(0, text_box[0] - sw), max(0, text_box[1] - sw), min(W, text_box[2] + sw),
                                    min(H, text_box[3] + sw)] if text_box else None})

    # One layout entry per block, in owner order. Keep the original box, plus a 6 px margin for stroke
    # tips, but not the erased ends of a neighbouring translation. Preserve pixels changed by lettering.
    kept = np.array([e["kind"] == "source-kept" for e in layout], bool)
    translated = [e["box"] for e, keep in zip(layout, kept) if not keep]
    for i in np.flatnonzero(kept):
        x0, y0, x1, y1 = layout[i]["box"]
        X0, Y0, X1, Y1 = max(0, x0 - 6), max(0, y0 - 6), min(W, x1 + 6), min(H, y1 + 6)
        o, e = orig[Y0:Y1, X0:X1], erased[Y0:Y1, X0:X1]
        restore = kept[owner[Y0:Y1, X0:X1]]
        restore[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
        patch = np.asarray(canvas.crop((X0, Y0, X1, Y1))).copy()
        erased_ink = (o != e).any(-1) & (patch == e).all(-1)
        if translated:
            restore |= kept_stroke_tips(glyph, layout[i]["box"], (X0, Y0, X1, Y1), translated,
                                        erased_ink & ~restore)
        restore &= erased_ink
        patch[restore] = o[restore]
        canvas.paste(Image.fromarray(patch), (X0, Y0))
    # Keep manual skips exact after the final composite too, including antialiasing and rotation.
    for x0, y0, x1, y1 in protected:
        canvas.paste(Image.fromarray(orig[y0:y1, x0:x1]), (x0, y0))
    return canvas, layout


def chapter_sizes(sizes, dims):
    """One dialogue size for a chapter (letter.py --chapter, pipeline.py). sizes: {page: its own dialogue size,
    or None when no block fits}; dims: {page: (width, height)}. Returns {page: size} for every page, {} when no
    page has a size. The size is the median of the pages' sizes, in pixels. A page at another resolution (a
    colour insert scanned larger, a credits page) gets it scaled to that resolution, so a 3500 px page doesn't
    force its size onto 1200 px pages. A page counts as the chapter's resolution when its width or its height
    is within 3% of the most common one (spreads and webtoon strips of any length keep the pixel size);
    otherwise it scales by the geometric mean of the two ratios. A chapter of one resolution gets exactly the
    plain median."""
    from collections import Counter
    W0 = Counter(w for w, _ in dims.values()).most_common(1)[0][0]
    H0 = Counter(h for _, h in dims.values()).most_common(1)[0][0]

    def scale(k):
        w, h = dims[k]
        return 1.0 if abs(w / W0 - 1) <= 0.03 or abs(h / H0 - 1) <= 0.03 else math.sqrt(w / W0 * h / H0)
    sc = {k: scale(k) for k in sizes}
    known = {k: round(v, 1) for k, v in sizes.items() if v is not None}
    if not known:
        return {}
    ch = float(np.median([v / sc[k] for k, v in known.items()]))
    return {k: ch if sc[k] == 1.0 else round(ch * sc[k], 1) for k in sizes}


def main(stems):
    OUT.mkdir(parents=True, exist_ok=True)
    script = json.loads(Path(os.environ.get("LETTER_SCRIPT") or ROOT / "sample_script.json").read_text(encoding="utf-8"))  # LETTER_SCRIPT: e.g. a translation
    chapter = "--chapter" in stems  # treat all given pages as one chapter: one text size for all of them
    stems = [x for x in stems if x != "--chapter"]
    keys = stems or [k for k in script if not k.startswith("_")]
    override = {}
    measured = {key: {} for key in keys}  # per page: largest fitting sizes, found once and reused
    if chapter:
        sizes, dims = {}, {}
        for key in keys:
            entry = script[key]
            stem = entry.get("stem", key)
            _, sizes[key] = letter_page(stem, entry, measured=measured[key], measure_only=True)
            dims[key] = tuple(json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))["size"])
        override = chapter_sizes(sizes, dims)
        if override:
            print(f"chapter size {', '.join(f'{k}={v:.1f}' for k, v in override.items())}  "
                  f"(pages' own: {', '.join(f'{k}={v:.1f}' for k, v in sizes.items() if v is not None)})")
    for key in keys:
        entry = script[key]
        stem = entry.get("stem", key)        # "page@variant" keys letter the same page with another script (@long)
        img, layout = letter_page(stem, entry, override.get(key), measured=measured[key])
        det = json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))
        orig = Image.open(PAGES / det["page"]).convert("RGB")
        crop = entry.get("crop")
        stem = key.replace("@", ".")
        if crop:
            img, orig = img.crop(crop), orig.crop(crop)
        img.save(OUT / f"{stem}.png")
        side = Image.new("RGB", (orig.width * 2 + 20, orig.height), "white")
        side.paste(orig, (0, 0))
        side.paste(img, (orig.width + 20, 0))
        side.save(OUT / f"{stem}.side.jpg", quality=92)
        (OUT / f"{stem}.layout.json").write_text(json.dumps(layout, indent=1), encoding="utf-8")
        sizes = sorted({l["size"] for l in layout})
        print(f"{stem}: {len(layout)} blocks, sizes {sizes}, page size {layout[0]['page_size'] if layout else '-'}, "
              f"kinds {[l['kind'] for l in layout]}")
        for l in layout:
            if l["tight"]:
                print(f"  tight: {' / '.join(l['lines'])!r} at {l['size']} px (page {l['page_size']}) -> needs a shorter line")


if __name__ == "__main__":
    main(sys.argv[1:])
