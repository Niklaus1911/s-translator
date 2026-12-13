"""Browsing a folder must not admit symlinked files outside its permitted root. No GPU."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)
    base = tmp / "browse"
    chapter = base / "chapter"
    chapter.mkdir(parents=True)
    (chapter / "page.png").write_bytes(b"page")
    outside = tmp / "outside.png"
    outside.write_bytes(b"outside")
    nested = chapter / "nested"
    nested.mkdir()
    link = nested / "linked.png"
    link.symlink_to(outside)
    lib = web.Library.__new__(web.Library)
    lib.roots = [base]
    lib.add_inputs = lambda inputs, **kwargs: (len(inputs), [])
    try:
        lib.add_browsed(0, ["chapter"])
    except web.Refused:
        pass
    else:
        raise AssertionError("folder admitted a nested file outside the browse root")
    print("ok: nested external image symlinks are refused before adding a chapter")
    link.unlink()
    link.symlink_to(chapter / "page.png")
    assert lib.add_browsed(0, ["chapter"]) == (1, [])
    print("ok: internal image symlinks and ordinary page folders remain usable")
    link.unlink()
    link = nested / "metadata.txt"
    link.symlink_to(outside)
    try:
        lib.add_browsed(0, ["chapter"])
    except web.Refused:
        pass
    else:
        raise AssertionError("folder admitted external metadata read by the pipeline")
    print("ok: external non-image files are also kept out of pipeline inputs")
    link.unlink()
    (base / "escape.png").symlink_to(outside)
    for rels in (["escape.png"], ["../outside.png"], []):
        try:
            lib.add_browsed(0, rels)
        except web.Refused:
            pass
        else:
            raise AssertionError(f"invalid browse selection accepted: {rels}")
    empty = base / "empty"
    empty.mkdir()
    assert lib.add_browsed(0, ["empty"]) == (1, [])  # scan() reports the empty chapter, not containment
    print("ok: direct escapes and empty selections are refused; empty folders reach scan()")
    lib.add_inputs = web.Library.add_inputs.__get__(lib)
    lib.chapter_opts = lambda: ({}, None)
    lib.save = lib.next = lambda: None
    lib.chapters = []
    output = base / "chapter.en.cbz"
    output.symlink_to(outside)
    added, messages = lib.add_browsed(0, ["chapter"])
    assert added == 0 and messages, "chapter admitted a translation linked outside the browse root"
    assert not lib.chapters and outside.read_bytes() == b"outside"
    print("ok: external translation symlinks cannot become chapter downloads or outputs")
    output.unlink()
    target = base / "inside.en.cbz"
    target.write_bytes(b"translation")
    output.symlink_to(target)
    assert lib.add_browsed(0, ["chapter"]) == (1, [])
    print("ok: a translation linked within the browse root remains usable")
print("all passed")
