"""The languages s-translator translates into (standard library only: cli.py, the apps and the stages import it).

Every language here is one both translators handle (Hy-MT2-7B's list, which DeepSeek covers too) and the letterer
can set: a font with its glyphs, its direction, whether its words are spaced, its hyphenation dictionary. English is
the default and is lettered exactly as before (ComicNeue). Mongolian is in its Cyrillic alphabet, Cantonese in
traditional characters. Not offered: Thai, Khmer and Burmese, whose words are not spaced (lettering them needs a
word splitter), and Mongolian's traditional script (written top to bottom) (FINDINGS, "Other languages than
English").
"""
import os
import errno
from pathlib import Path

import runtime_os

ROOT = Path(__file__).resolve().parent
NOTO = ROOT / "models" / "fonts_noto"  # fetched by setup.sh (models.json, group "fonts")
SHAPED = ("arabic", "hebrew", "indic", "tibetan")  # scripts set only with Pillow's raqm layout (right to left, shaping)
_RAQM = {}

# Pillow's _imagingft looks up FriBiDi when imported. Load our verified copy by
# absolute name first, without changing PATH or the system DLL search order.
if os.name == "nt":
    import ctypes
    try:
        _FRIBIDI = ctypes.WinDLL(str(ROOT / ".tools" / "fribidi" / "fribidi.dll"))
    except OSError:
        _FRIBIDI = None  # below, check actual Pillow support; unshaped scripts still work


def raqm():
    """Whether Pillow lays text out with raqm. Pillow's wheel has raqm and HarfBuzz, but loads FriBiDi from the
    system (libfribidi.so.0, the distro's fribidi package) when it is there: without it, the scripts in SHAPED can't
    be lettered (the others can)."""
    if "ok" not in _RAQM:
        try:
            from PIL import features
            _RAQM["ok"] = bool(features.check("raqm"))
        except Exception:
            _RAQM["ok"] = False
    return _RAQM["ok"]
SHANTELL = ROOT / "fonts" / "ShantellSans-Variable.ttf"


class Lang:
    """code: the app's code (the file names' .CODE.cbz); name: in English (the translators' prompts); native: as
    it writes itself; script: latin, cyrillic, cjk, arabic, hebrew, indic, tibetan; font: the lettering font (None:
    English's own); rtl: written right to left; spaced: words separated by spaces (else lines break between
    characters, or Tibetan's syllables); cased: upper case exists (balloons are lettered in capitals); hyphen: a
    pyphen dictionary, or None; leading: line height / size; cap: a character of the script's full height, to
    measure it; width: a Noto font's width axis, for a script of long words (100: normal); offline: Hy-MT2 writes
    it in the script the letterer sets (False: DeepSeek only); sample: a line of the language (the tests letter it)."""
    def __init__(self, code, name, native, script, font, rtl=False, spaced=True, hyphen=None, leading=1.12,
                 cap="H", width=None, offline=True, sample=""):
        self.code, self.name, self.native, self.script, self.font = code, name, native, script, font
        self.rtl, self.spaced, self.hyphen, self.width = rtl, spaced, hyphen, width
        self.leading, self.cap, self.sample, self.offline = leading, cap, sample, offline
        self.cased = script in ("latin", "cyrillic")

    def upper(self, text):
        if not self.cased:
            return text
        if self.code == "tr":  # (Turkish dotted i: i -> İ, ı -> I)
            text = text.replace("i", "İ")
        return text.upper()

    def fonts_present(self):
        return self.font is None or Path(self.font).exists()

    def problem(self, offline=False):
        """Why this language can't be lettered on this system (offline: or translated by Hy-MT2), or None."""
        if offline and not self.offline:
            return (f"Hy-MT2 (offline) doesn't write {self.name} in the {self.script.capitalize()} alphabet the "
                    "letterer sets: choose DeepSeek for it")
        if not self.fonts_present():
            setup = r".\setup.cmd" if os.name == "nt" else "./setup.sh"
            return f"the font for {self.name} isn't installed: {setup} --models=fonts"
        if self.script in SHAPED and not raqm():
            if os.name == "nt":
                return rf"lettering {self.name} needs FriBiDi: run .\setup.cmd --models=fonts"
            return (f"lettering {self.name} needs FriBiDi, a system library (libfribidi.so.0: the fribidi package), "
                    "which this system lacks")
        return None


def _l(*a, **k):
    return Lang(*a, **k)


_LATIN = dict(script="latin", font=str(SHANTELL))
_CYR = dict(script="cyrillic", font=str(SHANTELL))
LANGS = {x.code: x for x in (
    _l("en", "English", "English", "latin", None, hyphen="en_US", leading=1.06, sample="Wait, where are you going?"),
    _l("fr", "French", "Français", hyphen="fr", sample="Attends, où vas-tu ? Ça déjà été très près !", **_LATIN),
    _l("es", "Spanish", "Español", hyphen="es", sample="¿Adónde vas? ¡Espera, señor! Pingüino", **_LATIN),
    _l("pt", "Portuguese", "Português", hyphen="pt_PT", sample="Espera, aonde você vai? Ação, não!", **_LATIN),
    _l("it", "Italian", "Italiano", hyphen="it_IT", sample="Aspetta, dove vai? Perché così?", **_LATIN),
    _l("de", "German", "Deutsch", hyphen="de_DE", sample="Warte, wohin gehst du? Größe, Äpfel, Öl!", **_LATIN),
    _l("nl", "Dutch", "Nederlands", hyphen="nl_NL", sample="Wacht, waar ga je heen? Één ijsje!", **_LATIN),
    _l("pl", "Polish", "Polski", hyphen="pl_PL", sample="Czekaj, dokąd idziesz? Zażółć gęślą jaźń!", **_LATIN),
    _l("cs", "Czech", "Čeština", hyphen="cs_CZ", sample="Počkej, kam jdeš? Příliš žluťoučký kůň!", **_LATIN),
    _l("tr", "Turkish", "Türkçe", sample="Bekle, nereye gidiyorsun? İstanbul'da ışık!", **_LATIN),
    _l("vi", "Vietnamese", "Tiếng Việt", leading=1.3, sample="Khoan đã, cậu đi đâu thế? Đường Nguyễn!", **_LATIN),
    _l("id", "Indonesian", "Bahasa Indonesia", hyphen="id_ID", sample="Tunggu, kamu mau ke mana?", **_LATIN),
    _l("ms", "Malay", "Bahasa Melayu", sample="Tunggu, awak nak ke mana?", **_LATIN),
    _l("tl", "Filipino", "Filipino", sample="Sandali, saan ka pupunta? Salamat po!", **_LATIN),
    _l("ru", "Russian", "Русский", hyphen="ru_RU", sample="Подожди, куда ты идёшь? Съешь же ещё!", **_CYR),
    _l("uk", "Ukrainian", "Українська", hyphen="uk_UA", sample="Зачекай, куди ти йдеш? Їжак, ґанок, є!", **_CYR),
    # (DeepSeek only: Hy-MT2 wrote Kazakh mostly in the Arabic script, Mongolian in its traditional one, even when
    # asked for Cyrillic: FINDINGS, "Other languages than English")
    _l("kk", "Kazakh", "Қазақ тілі", offline=False, sample="Тоқта, қайда барасың? Әке, ұл, қыз!", **_CYR),
    _l("mn", "Mongolian", "Монгол", hyphen="mn_MN", offline=False, sample="Хүлээ, чи хаашаа явж байна? Өдөр!",
       **_CYR),
    _l("zh", "Chinese", "简体中文", "cjk", str(NOTO / "NotoSansSC.ttf"), spaced=False, leading=1.18, cap="国",
       sample="等等，你要去哪里？「我马上回来！」"),
    _l("zh-Hant", "Traditional Chinese", "繁體中文", "cjk", str(NOTO / "NotoSansTC.ttf"), spaced=False, leading=1.18,
       cap="國", sample="等等，你要去哪裡？「我馬上回來！」"),
    _l("yue", "Cantonese", "粵語", "cjk", str(NOTO / "NotoSansTC.ttf"), spaced=False, leading=1.18, cap="國",
       sample="等陣，你去邊度呀？我即刻返嚟！"),
    _l("ja", "Japanese", "日本語", "cjk", str(NOTO / "NotoSansJP.ttf"), spaced=False, leading=1.18, cap="国",
       sample="待って、どこへ行くの？「すぐ戻るよ！」"),
    _l("ko", "Korean", "한국어", "cjk", str(NOTO / "NotoSansKR.ttf"), leading=1.18, cap="국",
       sample="잠깐, 어디 가는 거야? 금방 돌아올게!"),
    _l("ar", "Arabic", "العربية", "arabic", str(NOTO / "NotoSansArabic.ttf"), rtl=True, leading=1.55, cap="ك",
       sample="انتظر، إلى أين أنت ذاهب؟ سأعود حالاً!"),
    _l("fa", "Persian", "فارسی", "arabic", str(NOTO / "NotoSansArabic.ttf"), rtl=True, leading=1.55, cap="ک",
       sample="صبر کن، کجا داری می‌روی؟ زود برمی‌گردم!"),
    _l("ur", "Urdu", "اردو", "arabic", str(NOTO / "NotoSansArabic.ttf"), rtl=True, leading=1.6, cap="ک",
       sample="رکو، تم کہاں جا رہے ہو؟ میں ابھی آتا ہوں!"),
    _l("ug", "Uyghur", "ئۇيغۇرچە", "arabic", str(NOTO / "NotoSansArabic.ttf"), rtl=True, leading=1.55, cap="ك",
       sample="توختا، نەگە بارىسەن؟ ھازىرلا قايتىمەن!"),
    _l("he", "Hebrew", "עברית", "hebrew", str(NOTO / "NotoSansHebrew.ttf"), rtl=True, leading=1.25, cap="ש",
       sample="חכה, לאן אתה הולך? אני כבר חוזר!"),
    _l("hi", "Hindi", "हिन्दी", "indic", str(NOTO / "NotoSansDevanagari.ttf"), leading=1.5, cap="क",
       sample="रुको, तुम कहाँ जा रहे हो? मैं अभी आता हूँ!"),
    _l("mr", "Marathi", "मराठी", "indic", str(NOTO / "NotoSansDevanagari.ttf"), leading=1.5, cap="क",
       sample="थांब, तू कुठे जात आहेस? मी लगेच येतो!"),
    _l("bn", "Bengali", "বাংলা", "indic", str(NOTO / "NotoSansBengali.ttf"), leading=1.5, cap="ক",
       sample="দাঁড়াও, তুমি কোথায় যাচ্ছ? আমি এখনই আসছি!"),
    _l("gu", "Gujarati", "ગુજરાતી", "indic", str(NOTO / "NotoSansGujarati.ttf"), leading=1.5, cap="ક",
       sample="થોભો, તમે ક્યાં જાઓ છો? હું હમણાં આવું છું!"),
    _l("te", "Telugu", "తెలుగు", "indic", str(NOTO / "NotoSansTelugu.ttf"), leading=1.6, cap="క",
       sample="ఆగు, నువ్వు ఎక్కడికి వెళ్తున్నావు? నేను వెంటనే వస్తాను!"),
    # (condensed: its long words had it lettered at 30 px where the others got ~43, 7 balloons of 15 tight; at width
    # 75 and leading 1.35, 35 px and 3: FINDINGS, "Other languages than English")
    _l("ta", "Tamil", "தமிழ்", "indic", str(NOTO / "NotoSansTamil.ttf"), leading=1.35, cap="க", width=75,
       sample="நில், நீ எங்கே போகிறாய்? நான் இப்போதே வருகிறேன்!"),
    _l("bo", "Tibetan", "བོད་ཡིག", "tibetan", str(NOTO / "NotoSerifTibetan.ttf"), spaced=False, leading=1.7, cap="ཀ",
       sample="སྒུག་དང་། ཁྱེད་རང་ག་པར་འགྲོ་གི་ཡོད། ང་ལམ་སང་ཡོང་གི་ཡིན།"),
)}
DEFAULT = "en"


def lang(code):
    """The Lang of a code; ValueError for one that isn't offered."""
    try:
        return LANGS[code or DEFAULT]
    except KeyError:
        raise ValueError(f"not a language s-translator translates into: {code!r}") from None


def suffix(code):
    """The output's name before ".cbz": ".en", ".fr", ".zh-Hant"."""
    return "." + (code or DEFAULT)


READ_FROM = ("ja", "ko", "zh", "zh-Hant", "yue")  # the languages the app reads: a raw is often named so (ch.ko.cbz)


MARK = b"s-translator"  # the ZIP comment of our translations into another language than English (English's untouched)


def ours(path):
    """Whether a CBZ is one of our translations (MARK)."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return z.comment.startswith(MARK)
    except Exception:  # (not a ZIP, or one zipfile can't read: not ours)
        return False


def marked_for(comment, code):
    return comment == MARK + b" " + code.encode("ascii")


def owns_output(path, code):
    """Require the exact target marker before treating an explicit input as a replaceable output."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return marked_for(z.comment, code)
    except Exception:  # an unreadable or unsupported archive is not proof of ownership
        return False


def stranger(path, code):
    """A file where a translation into a language the app reads would go, and that isn't one of ours: someone's raw
    named ch.ja.cbz beside ch.cbz. Never written over, never taken for the translation."""
    if code not in READ_FROM:
        return False
    try:
        Path(path).lstat()  # a dangling link still occupies the destination
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return not owns_output(path, code)


def too_long(path):
    """Why a translation can't be saved at path, or None: its name with the staging suffix past the file system's
    component limit, or (Windows without long paths) the whole path past 260 characters. Checked before any work."""
    part = Path(path).with_name(Path(path).name + ".part")
    if runtime_os.name_length(part.name) > 255:
        return "file name would be too long"
    # (publish also gives it, or the file there, a staging name of its own in the folder: .incoming, .previous)
    if any(runtime_os.path_too_long(p) for p in (part, part.with_name(".s-translator-00000000.previous"))):
        return ("path would be too long for Windows (over 260 characters): use a shorter folder or name, or turn on "
                "Windows' long paths")
    return None


def _renameat2(old, new, flags):
    """Linux's renameat2 (glibc >= 2.28): flags 1 = RENAME_NOREPLACE (fails if new exists), 2 = RENAME_EXCHANGE (swaps
    the two names). OSError as the system gives it, or ENOSYS/EINVAL where the file system can't."""
    if runtime_os.WINDOWS:
        if flags == 1:  # Unlike POSIX rename, Windows rename always refuses an occupied destination.
            os.rename(old, new)
            return
        raise OSError(errno.ENOSYS, "atomic exchange not available")
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError(errno.ENOSYS, "renameat2 not available")
    if libc.renameat2(-100, os.fsencode(old), -100, os.fsencode(new), flags) != 0:  # (-100: AT_FDCWD)
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


NOT_SUPPORTED = getattr(errno, "EOPNOTSUPP", errno.ENOSYS)
UNSUPPORTED = (errno.ENOSYS, errno.EINVAL, NOT_SUPPORTED, getattr(errno, "ENOTSUP", NOT_SUPPORTED))


def _noreplace(src, dst):
    """Rename src to dst unless a file is there (FileExistsError): renameat2's RENAME_NOREPLACE, or where the file
    system lacks it (NFS, FUSE), a hard link, which fails the same way, and an unlink. OSError with an UNSUPPORTED
    errno where neither can be done."""
    import os
    try:
        _renameat2(src, dst, 1)
        return
    except OSError as e:
        if e.errno not in UNSUPPORTED:
            raise
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno in (errno.EPERM,) + UNSUPPORTED:  # (no hard links here either: vfat, some FUSE)
            raise OSError(NOT_SUPPORTED, "this file system can't rename without replacing") from e
        raise
    os.unlink(src)


def probe(folder):
    """Why a translation can't be put in this folder safely (publish), or None; tried with files of our own, before
    any work (a folder not made yet: None)."""
    import secrets
    folder = Path(folder)
    if not folder.is_dir():
        return None
    a, b = (folder / f".s-translator-{secrets.token_hex(4)}.probe{k}" for k in (1, 2))
    try:
        a.write_bytes(b"")
        _noreplace(a, b)
        return None
    except OSError as e:
        return (f"the output folder can't take the translation safely ({e.strerror or e}): choose another output "
                "folder")
    finally:
        for path in (a, b):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # don't mask the filesystem error already reported above


def publish(tmp, out, code, shown=None, kept="the translation is kept in its .part file"):
    """Put a finished CBZ (tmp) in place as out without ever writing over, or deleting, someone's file. It is first
    renamed to a short staging name of its own that no cleanup removes; then, where no file is, renamed to out by a
    rename that fails if one turned up meanwhile (_noreplace); where one is, swapped with it, and if the one that was
    there isn't ours (a raw: stranger), swapped back. A file system that can't swap (exFAT, CIFS, NFS) moves the file
    there aside instead, looks at it, and puts it back if it isn't ours. Whatever ends up under the staging name and
    isn't ours stays there (the error says so), never deleted. FileExistsError when out isn't ours, or this file
    system can't do these renames (then nothing is replaced: another output folder will do). shown: the output's
    name in messages (--private: none); kept: where the translation is then (for the messages)."""
    import os
    import secrets
    out, shown = Path(out), shown or Path(out).name
    kept = f"; {kept}" if kept else ""
    if runtime_os.WINDOWS:
        import win_publish
        return win_publish.publish(tmp, out, code, shown, kept)
    stage = out.with_name(f".s-translator-{secrets.token_hex(4)}.incoming")
    os.rename(tmp, stage)
    try:
        _noreplace(stage, out)
        return
    except OSError as e:
        if e.errno != errno.EEXIST:
            os.rename(stage, tmp)
            if e.errno in UNSUPPORTED:
                raise FileExistsError(f"the output folder can't take {shown} safely (its file system can't rename "
                                      f"without replacing): choose another output folder{kept}") from e
            raise
    try:
        _renameat2(stage, out, 2)  # RENAME_EXCHANGE: ours at out, what was there at stage
    except OSError as e:
        if e.errno not in UNSUPPORTED:
            os.rename(stage, tmp)
            raise
        return _aside(tmp, stage, out, code, shown, kept)
    # The displaced file may be unreadable. Only a positive match permits deletion.
    if owns_output(stage, code):
        os.unlink(stage)  # (our earlier translation)
        return
    try:
        _renameat2(stage, out, 2)  # (back: theirs at out, ours at stage)
    except OSError as e:
        raise FileExistsError(f"{shown} isn't one of our translations and couldn't be put back: the translation is "
                              f"in its place, and the file that was there is now {stage.name} in the same folder: "
                              "rename it back") from e
    if owns_output(stage, code):  # otherwise preserve a file that turned up meanwhile
        os.rename(stage, tmp)
        raise FileExistsError(f"{shown} isn't one of our translations; it was left as it is{kept}")
    raise FileExistsError(f"{shown} isn't one of our translations; it was left as it is. Another file turned up "
                          f"meanwhile and is now {stage.name} in the same folder: nothing was deleted")


def _aside(tmp, stage, out, code, shown, kept):
    """publish where the file system can't swap: the file at out goes to a name of its own (a plain rename, which
    takes whatever is there), is looked at, and goes back unless it is ours; ours then goes in where nothing is."""
    import os
    import secrets
    aside = out.with_name(f".s-translator-{secrets.token_hex(4)}.previous")
    try:
        os.rename(out, aside)
    except FileNotFoundError:  # (gone meanwhile)
        aside = None
    except OSError:
        os.rename(stage, tmp)
        raise
    if aside is not None and not owns_output(aside, code):
        os.rename(stage, tmp)
        try:
            _noreplace(aside, out)
        except OSError as e:
            raise FileExistsError(f"{shown} isn't one of our translations and couldn't be put back: it is now "
                                  f"{aside.name} in the same folder: rename it back{kept}") from e
        raise FileExistsError(f"{shown} isn't one of our translations; it was left as it is{kept}")
    try:
        _noreplace(stage, out)
    except OSError as e:
        os.rename(stage, tmp)
        if e.errno == errno.EEXIST:
            raise FileExistsError(f"another file turned up as {shown} meanwhile; it was left as it is"
                                  + (f", and our earlier translation is {aside.name} in the same folder" if aside else "")
                                  + kept) from e
        if aside is not None:
            try:
                _noreplace(aside, out)
            except OSError as restore:
                raise OSError(e.errno, f"{e.strerror or e}; couldn't restore the previous translation "
                              f"({restore.strerror or restore}); it is still at {aside.name}{kept}") from e
        raise
    if aside is not None:
        os.unlink(aside)  # (our earlier translation)


def output_code(name):
    """The language of one of our translations, from its file name (NAME.CODE.cbz), else None. Not for the languages
    the app reads from: ch.ja.cbz may be a raw to translate (and one of our Japanese translations can be read)."""
    low = name.lower()
    return next((c for c in LANGS if c not in READ_FROM and low.endswith(f".{c.lower()}.cbz")), None)


def own_code(path):
    """The language of one of our translations: output_code by its name, or for a language the app reads, a file
    marked ours (ours) named NAME.CODE.cbz; else None."""
    name = Path(path).name
    if (c := output_code(name)):
        return c
    low = name.lower()
    return next((c for c in READ_FROM if low.endswith(f".{c.lower()}.cbz") and owns_output(path, c)), None)


def is_output(path):
    """Whether a file is one of our translations (own_code)."""
    return own_code(path) is not None
