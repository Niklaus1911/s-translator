"""Letter one page of a finished job again with the owner's fixes (edits.py), as the pipeline letters it: the same
letterer, the chapter's text size (the page's own layout keeps it), the page written whole or not at all, and the
chapter's .en.cbz rewritten with the new page. CPU only: no GPU, no translator. Used by the desktop app.

  reletter.py balloons JOB STEM          the page's lettered balloons: the source text's box, the box of the
                                         English as set (text_box; none for a page lettered before the letterer
                                         recorded it), kind, whether it is tight or kept in the original, and
                                         its script blocks (key, source, machine English, the owner's fix)
  reletter.py page JOB STEM OUT_CBZ      take the changes on stdin ({"set": {key: {"text", "src"}}, "drop": [key]},
                                         or nothing), letter the page again and put it into OUT_CBZ

Prints {"balloons": [...], "fixes": how many of the job's fixes apply} as JSON (the source and English text go to
the app that asked, never to a log). Holds the job's lock (<job>.lock, as pipeline.py does while it runs), so it
never letters a page while the pipeline works on the same job: then it exits 4 and changes nothing."""
import contextlib
import json
import os
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import archive_io  # noqa: E402
import runtime_os  # noqa: E402
from pipeline import IMAGE_EXT  # noqa: E402


def setup(job):
    """The stage modules read their folders from the environment at import time, as in pipeline.py."""
    os.environ["BENCH_OUT"], os.environ["PAGES_DIR"] = str(job), str(job / "pages")
    for k in ("ERASE_OUT", "LETTER_OUT", "LETTER_SCRIPT", "LETTER_GROUPS"):
        os.environ.pop(k, None)


class Busy(Exception):
    pass


def lock(job):
    """The job's lock, or Busy while the pipeline (or another re-letter) holds it."""
    f = open(job.with_name(job.name + ".lock"), "a+b")
    try:
        runtime_os.lock(f, blocking=False)
    except BlockingIOError:
        f.close()
        raise Busy("the chapter is being translated (its job is in use); try again when it has finished")
    return f


def balloons(job, stem):
    import edits
    import letter
    entry = edits.machine_script(job)[stem]
    fixes = edits.load(job).get(stem, {})
    shown = edits.apply(entry, fixes)
    try:
        layout = json.loads((job / "letter" / f"{stem}.layout.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        layout = []
    by_file = {f: i for i, b in enumerate(entry["blocks"]) for f in b["files"]}
    out = []
    for n, b in enumerate(letter.load_blocks(stem, shown)):  # the letterer's own blocks, in the layout's order
        lay = layout[n] if n < len(layout) and layout[n]["box"] == b["box"] else {}
        ks = sorted({by_file[f] for f in b["files"] if f in by_file})
        out.append({"box": b["box"], "text_box": lay.get("text_box"), "kind": lay.get("kind"), "why": lay.get("why"),
                    "tight": bool(lay.get("tight")),
                    "size": lay.get("size"), "page_size": lay.get("page_size"),
                    "blocks": [{"key": edits.key(entry["blocks"][k]), "src": entry["blocks"][k].get("src", ""),
                                "alt": entry["blocks"][k].get("alt", ""), "machine": entry["blocks"][k]["text"],
                                "fix": (fixes.get(edits.key(entry["blocks"][k])) or {}).get("text")
                                if edits.applies(entry["blocks"][k], fixes.get(edits.key(entry["blocks"][k])))
                                else None} for k in ks]})
    return out


def chapter_size(job, stem):
    """The text size this page was lettered at (every page of a chapter is set at the chapter's size, scaled for a
    page at another resolution): from the page's layout, else from the other pages' through letter.chapter_sizes
    (a page whose balloons all kept their original text has none of its own)."""
    import letter

    def size(s):
        try:
            return next((x["page_size"] for x in json.loads((job / "letter" / f"{s}.layout.json").read_text(encoding="utf-8-sig"))
                         if x.get("page_size")), None)
        except (OSError, ValueError):
            return None
    if (own := size(stem)) is not None:
        return own
    stems = [p["stem"] for p in json.loads((job / "job.json").read_text(encoding="utf-8-sig"))["pages"]]
    dims = {}
    for s in stems:
        try:
            dims[s] = tuple(json.loads((job / "detect" / f"{s}.json").read_text(encoding="utf-8-sig"))["size"])
        except (OSError, ValueError, KeyError):
            pass
    if stem not in dims:
        return None
    sizes = {s: (None if s == stem else size(s)) for s in dims}
    return letter.chapter_sizes(sizes, dims).get(stem)


def page(job, stem, out_cbz, changes):
    """Under the job's lock: the page lettered again with the changes, then edits.json, the CBZ, the job's page and
    its layout. Nothing changes when the CBZ is missing or damaged, the disk is full or the job is busy (no temp
    file is left); the fixes are saved before anything else is replaced, so a fix is never lost."""
    import edits
    import letter
    if not out_cbz.is_file():
        raise FileNotFoundError(f"{out_cbz.name} isn't there (moved or deleted); nothing was changed")
    held = lock(job)  # noqa: F841  (released when the process ends)
    meta = json.loads((job / "job.json").read_text(encoding="utf-8-sig"))
    import languages
    target = meta.get("options", {}).get("target", "en")
    if languages.stranger(out_cbz, target):
        raise FileExistsError(f"{out_cbz.name} isn't one of our translations (a chapter of its own?); nothing was "
                              "changed")
    p = next(x for x in meta["pages"] if x["stem"] == stem)
    fixes = edits.load(job)
    page_fixes = fixes.setdefault(stem, {})
    page_fixes.update((changes or {}).get("set", {}))
    for k in (changes or {}).get("drop", []):
        page_fixes.pop(k, None)
    entry = edits.apply(edits.machine_script(job)[stem], page_fixes)  # (saved once the new page is written whole)
    img, layout = letter.letter_page(stem, entry, chapter_size(job, stem))
    # the page's name as pipeline.final_path gives it (--format: the job's option)
    fmt = meta.get("options", {}).get("format", "same")
    final = job / "final" / (stem + archive_io.output_ext(p["ext"], fmt))
    final.parent.mkdir(parents=True, exist_ok=True)
    letter.OUT.mkdir(parents=True, exist_ok=True)
    layout_f = letter.OUT / f"{stem}.layout.json"
    tmp = final.with_name(final.stem + ".tmp" + final.suffix)
    tmp_layout = layout_f.with_name(layout_f.name + ".tmp")
    part = out_cbz.with_name(out_cbz.name + ".part")
    try:
        img.save(tmp, quality=92) if final.suffix.lower() in (".jpg", ".jpeg") else img.save(tmp)
        tmp_layout.write_text(json.dumps(layout, indent=1), encoding="utf-8")
        # the .en.cbz: every entry as it was, this page's lettered version in its place (the page's original, if
        # it had been kept untranslated); written whole or not at all, like the pipeline writes it
        name = archive_io.output_name(p["name"], final.suffix)
        part.unlink(missing_ok=True)  # never write into a file a previous run left behind
        with zipfile.ZipFile(out_cbz) as zin, zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zout:
            members = [n for n in zin.namelist() if PurePosixPath(n).suffix.lower() in IMAGE_EXT]
            matched = archive_io.page_members([page["name"] for page in meta["pages"]], members, fmt)
            old = matched[meta["pages"].index(p)]
            if old is None or (name != old and name in members):
                raise ValueError("The archive's page names no longer match the job unambiguously; nothing was changed")
            for info in zin.infolist():
                if info.filename == old:
                    archive_io.write_page(zout, tmp, name)
                else:
                    zout.writestr(info, zin.read(info))
            zout.comment = zin.comment  # (our mark, for a translation into another language)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        # everything is written: the fixes first (if this fails, nothing else changes; if a rename after it fails,
        # the fix is kept and the next lettering puts it in), then the CBZ, the job's page and its layout
        edits.save(job, fixes)
        try:
            if target in languages.READ_FROM:  # (a raw named like the translation may have turned up meanwhile)
                languages.publish(part, out_cbz, target, kept="")
            else:
                runtime_os.replace(part, out_cbz)
            runtime_os.replace(tmp, final)
            runtime_os.replace(tmp_layout, layout_f)
        except FileExistsError as e:  # (publish: someone else's file there, or a folder that can't take it safely)
            raise OSError(f"the fix is saved, but the page couldn't be replaced: {e}") from e
        except OSError as e:
            raise OSError(f"the fix is saved, but the page couldn't be replaced ({e.strerror or e}): Letter again "
                          "or Translate again puts it in") from e
    finally:
        for f in (tmp, tmp_layout, part):  # (left only when something failed)
            f.unlink(missing_ok=True)
    return balloons(job, stem)


def result(job, bs):
    import edits
    return {"balloons": bs, "fixes": edits.count(job)}


def main(argv):
    runtime_os.configure_utf8()
    if len(argv) < 3 or argv[0] not in ("balloons", "page") or (argv[0] == "page") != (len(argv) == 4):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    job = Path(argv[1]).resolve()
    setup(job)
    out = sys.stdout  # its JSON only: what the letterer prints along the way ("! no English ...") goes to stderr,
    try:  # else the app reading the answer finds no JSON
        with contextlib.redirect_stdout(sys.stderr):
            if argv[0] == "balloons":
                held = lock(job)  # noqa: F841  (the pipeline rewrites what this reads)
                bs = balloons(job, argv[2])
            else:
                data = sys.stdin.read() if not sys.stdin.isatty() else ""
                bs = page(job, argv[2], Path(argv[3]).resolve(), json.loads(data) if data.strip() else None)
            answer = json.dumps(result(job, bs), ensure_ascii=False)
    except Busy as e:
        print(f"Busy: {e}", file=sys.stderr)
        return 4
    print(answer, file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
