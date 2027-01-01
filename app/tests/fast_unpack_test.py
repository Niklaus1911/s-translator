"""Ordinary JPEG/WebP pages need no decode at unpack; the originals still back failed pages.
From app/: .venv/bin/python -I tests/fast_unpack_test.py (no GPU or network).
"""
import io
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageOps, JpegImagePlugin, WebPImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline  # noqa: E402

pipeline.cuda_runtime.requested = lambda: False  # (whatever this PC's setup selected: PyTorch is a stub here)


def image(fmt, mode="RGB", **options):
    buf = io.BytesIO()
    im = Image.new(mode, (80, 48))
    im.paste("red" if mode == "RGB" else 128, (20, 10, 40, 30))
    im.save(buf, fmt, **options)
    return buf.getvalue()


def normalize():
    for fmt, plugin, modes in (("JPEG", JpegImagePlugin.JpegImageFile, ("RGB", "L", "CMYK")),
                               ("WEBP", WebPImagePlugin.WebPImageFile, ("RGB",))):
        for mode in modes:
            data = image(fmt, mode, icc_profile=b"profile")
            with patch.object(plugin, "load") as load:
                assert pipeline.normalized(data) is None
                load.assert_not_called()
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[274] = orientation
            data = image(fmt, exif=exif)
            got = pipeline.normalized(data)
            if orientation == 1:
                assert got is None
            else:
                with Image.open(io.BytesIO(data)) as im:
                    ref = io.BytesIO()
                    ImageOps.exif_transpose(im).save(ref, "PNG")
                    assert got == ref.getvalue()
        xmp = image(fmt, xmp=b'<rdf tiff:Orientation="6"/>')
        assert Image.open(io.BytesIO(pipeline.normalized(xmp))).size == (48, 80)
    for profile in (None, b"broken print profile"):
        for orientation in range(2, 9):
            exif = Image.Exif()
            exif[274] = orientation
            data = image("JPEG", "CMYK", exif=exif, icc_profile=profile)
            with Image.open(io.BytesIO(data)) as original, Image.open(io.BytesIO(pipeline.normalized(data))) as got:
                expected = ImageOps.exif_transpose(original).convert("RGB")
                assert got.mode == "RGB" and got.size == expected.size and got.tobytes() == expected.tobytes()
                assert not got.info.get("icc_profile") and got.getexif().get(274, 1) == 1
    rgba = image("WEBP", "RGBA", lossless=True)
    assert Image.open(io.BytesIO(pipeline.normalized(rgba))).getpixel((0, 0)) == (255, 255, 255)
    # A PNG can carry the EXIF after IDAT. A header-only decision here would miss it.
    exif = Image.Exif()
    exif[274] = 8
    png = image("PNG", exif=exif)
    start, end = png.index(b"eXIf") - 4, png.index(b"IDAT") - 4
    late = png[:start] + png[end:-12] + png[start:end] + png[-12:]
    assert Image.open(io.BytesIO(pipeline.normalized(late))).size == (48, 80)
    print("ok: opaque pages, profiles, all orientations, XMP, alpha and late PNG EXIF")


def failed_pages(tmp):
    # Both files have a valid header. One is truncated, the other starts a new image inside its scan.
    jpg = image("JPEG")
    sos = jpg.index(b"\xff\xda") + 2
    scan = sos + int.from_bytes(jpg[sos:sos + 2], "big")
    pages = {"1.jpg": jpg[:-20], "2.jpg": jpg[:scan] + b"\xff\xd8\xff\xd9"}
    for data in pages.values():
        with Image.open(io.BytesIO(data)) as im:
            assert im.size == (80, 48)
        assert pipeline.normalized(data) is None
    source, job, out = tmp / "test.cbz", tmp / "job", tmp / "out.cbz"
    members = {**pages, "ComicInfo.xml": b"<ComicInfo/>"}
    with zipfile.ZipFile(source, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)

    def read(clock, stem, path, **kw):
        with Image.open(path) as im:
            im.load()

    gpu = SimpleNamespace(flux=None, read=read, close=lambda: None, drop_server=lambda: None,
                          vram={}, vram_step={}, prof={})
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None), OutOfMemoryError=MemoryError)
    with patch.object(pipeline, "GpuLane", return_value=gpu), patch.dict(sys.modules, torch=torch), \
            patch.object(pipeline, "ProcessPoolExecutor", return_value=pipeline.Inline()) as pool, \
            patch.object(pipeline, "unpack_others", wraps=pipeline.unpack_others) as metadata:
        args = [str(source), "--job", str(job), "-o", str(out), "--workers", "8"]
        for resumed in (False, True):
            assert pipeline.main(args + (["--resume"] if resumed else [])) == 1
            assert pool.call_args.args[0] == 2  # no more workers than pages
            assert metadata.call_count == 1 + int(resumed)  # metadata is re-read when packaging
            with zipfile.ZipFile(out) as z:
                assert z.namelist() == list(members)
                assert all(z.read(n) == data for n, data in members.items())
            for stem in ("1", "2"):
                assert not (job / "progress" / f"{stem}.read").exists()
    print("ok: broken JPEGs stay byte-identical in the CBZ, with metadata on both fresh and resumed jobs")


if __name__ == "__main__":
    normalize()
    with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
        failed_pages(Path(tmp))
    print("all passed")
