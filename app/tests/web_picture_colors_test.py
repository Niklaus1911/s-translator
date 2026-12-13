"""Browser JPEGs keep deep-grey brightness and put PNG color-key transparency on white. No GPU."""
import io
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)
    pictures = web.Pictures()

    def pixel(path, member=None):
        data = pictures.make((str(path), member, (1,)), (64, 64), 95)
        assert data is not None, "readable page failed to render"
        return Image.open(io.BytesIO(data)).convert("RGB").getpixel((16, 16))

    for value, expected in ((65535, 255), (32896, 128), (1028, 4), (0, 0)):
        path = tmp / "deep.png"
        Image.new("I;16", (32, 32), value).save(path)
        got = pixel(path)
        assert all(abs(v - expected) <= 1 for v in got), f"16-bit {value}: got {got}, expected {expected}"
    print("ok: 16-bit white, mid-grey, dark grey and black keep their brightness")
    for mode, color, key in (("RGB", (0, 0, 0), (0, 0, 0)), ("L", 0, 0)):
        path = tmp / "key.png"
        Image.new(mode, (32, 32), color).save(path, transparency=key)
        assert min(pixel(path)) >= 254, f"{mode} color-key transparency was not put on white"
        with zipfile.ZipFile(tmp / "pages.cbz", "w") as archive:
            archive.write(path, "nested/page.png")
        assert min(pixel(tmp / "pages.cbz", "nested/page.png")) >= 254
    print("ok: RGB and grey color-key transparency becomes white, from files and ZIP members")
    for mode, color, expected in (("RGB", (25, 25, 25), 25), ("L", 90, 90),
                                  ("RGBA", (0, 0, 0, 0), 255)):
        path = tmp / "ordinary.png"
        Image.new(mode, (32, 32), color).save(path)
        assert all(abs(v - expected) <= 1 for v in pixel(path))
    print("ok: opaque RGB/grey and alpha-channel pages retain existing rendering")
    for contents in (b"", b"not a picture"):
        path = tmp / "bad.png"
        path.write_bytes(contents)
        assert pictures.make((str(path), None, ()), (64, 64), 95) is None
    assert pictures.make((str(tmp / "missing.png"), None, ()), (64, 64), 95) is None
    print("ok: empty, corrupt and missing pictures remain unreadable")
print("all passed")
