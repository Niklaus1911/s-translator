"""Page normalization without models or a GPU. Run from app/: .venv/bin/python -I tests/normalized_test.py"""
import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import normalized  # noqa: E402


def png(image, **options):
    buf = io.BytesIO()
    image.save(buf, "PNG", **options)
    return buf.getvalue()


for mode, color, transparent in (("RGB", (0, 0, 0), (0, 0, 0)), ("L", 0, 0)):
    image = Image.new(mode, (2, 1), color)
    image.putpixel((1, 0), (80, 80, 80) if mode == "RGB" else 80)
    fixed = normalized(png(image, transparency=transparent))
    assert fixed is not None, f"{mode} color-key transparency was not normalized"
    with Image.open(io.BytesIO(fixed)) as result:
        assert result.mode == "RGB"
        assert result.getpixel((0, 0)) == (255, 255, 255)
        assert result.getpixel((1, 0)) == (80, 80, 80)
    print(f"ok: {mode} color-key transparency becomes white; opaque pixels stay unchanged")

assert normalized(png(Image.new("RGB", (2, 1), "black"))) is None
assert normalized(b"") is None
assert normalized(b"not an image") is None
print("ok: opaque, empty and unreadable inputs retain existing behavior")
print("all passed")
