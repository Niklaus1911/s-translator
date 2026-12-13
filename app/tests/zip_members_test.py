"""Unpack each ZIP entry, even when member names repeat. No GPU or models."""
import io
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import unpack, unpack_others  # noqa: E402


def png(color):
    out = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(out, "PNG")
    return out.getvalue()


with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
    tmp = Path(tmp)
    images = [png("red"), png("blue")]
    metadata = [("ComicInfo.xml", b"first"), ("ComicInfo.xml", b"second")]
    archive = tmp / "chapter.cbz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(archive, "w") as z:
            for data in images:
                z.writestr("nested/001.PNG", data)
            for name, data in metadata:
                z.writestr(name, data)
    pages, other = unpack([archive], tmp / "job/pages")
    got = [(tmp / "job/pages" / p["file"]).read_bytes() for p in pages]
    assert got == images, "duplicate member names repeated the last page"
    assert len({p["stem"] for p in pages}) == 2
    assert other == metadata, "duplicate metadata names repeated the last entry"
    assert unpack_others([archive]) == metadata
    print("ok: duplicate page and metadata names retain each entry's bytes")
    with zipfile.ZipFile(tmp / "empty.zip", "w"):
        pass
    assert unpack([tmp / "empty.zip"], tmp / "empty/pages") == ([], [])
    assert unpack_others([tmp / "empty.zip"]) == []
    print("ok: empty archives stay empty")
    with zipfile.ZipFile(tmp / "broken.zip", "w") as z:
        z.writestr("bad.png", b"not an image")
    pages, _ = unpack([tmp / "broken.zip"], tmp / "broken/pages")
    assert (tmp / "broken/pages" / pages[0]["file"]).read_bytes() == b"not an image"
    print("ok: unreadable pages retain their original bytes")
print("all passed")
