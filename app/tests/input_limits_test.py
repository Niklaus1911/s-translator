"""The input limits (pipeline.LIMITS): a normal chapter passes and unpacks unchanged; a ZIP bomb, a too-compressed
entry, too many files, giant pages and too many pages are refused before anything is unpacked, and pipeline.py
exits with 5 ("INPUT REFUSED"). No GPU: refusal comes before any model loads. Run from app/:
  .venv/bin/python -I tests/input_limits_test.py
"""
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline  # noqa: E402
from pipeline import InputRefused, check_inputs, unpack  # noqa: E402

ZH = ROOT.parent / "samples" / "zh" / "pages"
fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def refused(inputs):
    try:
        check_inputs(inputs)
    except InputRefused as e:
        return str(e)
    return None


def cbz(path, entries, method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", method) as z:
        for name, data in entries:
            z.writestr(name, data)
    return path


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    pages = sorted(ZH.glob("*.jpg"))
    normal = cbz(d / "normal.cbz", [(p.name, p.read_bytes()) for p in pages] + [("ComicInfo.xml", b"<x/>")],
                 zipfile.ZIP_STORED)
    expect("a normal chapter passes", refused([normal]) is None)
    got, other = unpack([normal], d / "job" / "pages")
    expect("it unpacks unchanged", len(got) == len(pages) and all(
        (d / "job" / "pages" / g["file"]).read_bytes() == p.read_bytes() for g, p in zip(got, pages)))
    expect("its other entries are kept", other == [("ComicInfo.xml", b"<x/>")])

    bomb = cbz(d / "bomb.cbz", [("p1.png", b"\0" * (250 * 2**20))])
    r = refused([bomb])
    expect(f"a 250 MB entry is refused ({r})", r is not None)
    squeezed = cbz(d / "squeezed.cbz", [("p1.png", b"\0" * (50 * 2**20))])
    r = refused([squeezed])
    expect(f"a 50 MB entry compressed ~1000x is refused ({r})", r is not None and "compressed" in r)
    many = cbz(d / "many.cbz", [(f"{i:05d}.txt", b"x") for i in range(3001)])
    r = refused([many])
    expect(f"3001 files are refused ({r})", r is not None and "files" in r)

    big = png(Image.new("1", (12000, 9000)))  # 108 MP, but only a few hundred KB
    r = None
    try:
        pipeline.check_page(big)
    except InputRefused as e:
        r = str(e)
    expect(f"a 108 MP page is refused ({r})", r is not None and "108 MP" in r)
    huge = png(Image.new("1", (20000, 10000)))  # 200 MP: over Pillow's own bomb limit
    r = None
    try:
        pipeline.check_page(huge)
    except InputRefused as e:
        r = str(e)
    expect(f"a 200 MP page is refused ({r})", r is not None)
    ok = True
    try:
        pipeline.check_page(b"not an image")
    except InputRefused:
        ok = False
    expect("an unreadable file passes (its page fails later, as before)", ok)

    saved = dict(pipeline.LIMITS)
    pipeline.LIMITS["pages"] = 3
    r = refused([normal])
    expect(f"over the page limit is refused ({r})", r is not None and "pages" in r)
    pipeline.LIMITS.update(saved)
    pipeline.LIMITS["total_mb"] = 1
    r = refused([ZH])
    expect(f"a folder over the total limit is refused ({r})", r is not None and "MB" in r)
    pipeline.LIMITS.update(saved)

    p = subprocess.run([str(ROOT / ".venv/bin/python"), "-I", str(ROOT / "pipeline.py"), str(bomb),
                        "--job", str(d / "bombjob"), "-o", str(d / "out.cbz")], capture_output=True, text=True)
    expect(f"pipeline.py exits 5 on a ZIP bomb (exit {p.returncode})",
           p.returncode == 5 and "INPUT REFUSED" in p.stdout and not (d / "out.cbz").exists())

print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
