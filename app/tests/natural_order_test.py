"""Natural page ordering accepts Unicode numerals that are not decimal digits. No GPU."""
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import natural, sha256_of, unpack  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
    tmp = Path(tmp)
    names = ["²10.png", "²2.png", "p10.PNG", "p2.png", "١٠.png", "٢.png"]
    expected = ["٢.png", "١٠.png", "p2.png", "p10.PNG", "²2.png", "²10.png"]
    assert sorted(names, key=natural) == expected
    print("ok: superscripts stay text; ASCII and Arabic decimal digits sort numerically")
    folder = tmp / "input"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(name.encode())
    digest = sha256_of([folder])
    assert len(digest) == 64
    pages, _ = unpack([folder], tmp / "folder-job/pages")
    assert [p["name"] for p in pages] == expected
    print("ok: folder hashing and unpacking accept these filenames")
    with zipfile.ZipFile(tmp / "input.cbz", "w") as z:
        for name in names:
            z.writestr(name, name.encode())
    pages, _ = unpack([tmp / "input.cbz"], tmp / "zip-job/pages")
    assert [p["name"] for p in pages] == expected
    assert len({p["stem"] for p in pages}) == len(names)
    print("ok: ZIP pages have the same order and distinct working stems")
    assert sorted([], key=natural) == []
    assert natural("") == [""]
    assert natural("1²2.png") == ["", 1, "²", 2, ".png"]
    print("ok: empty names and numerals between decimal runs are handled")
print("all passed")
