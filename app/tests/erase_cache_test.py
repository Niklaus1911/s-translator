"""Fast erase cache only: lossless pixels, guarded disk use and unchanged save errors.
From app/: .venv/bin/python -I tests/erase_cache_test.py (no models or GPU needed).
"""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import erase  # noqa: E402


def main():
    rng = np.random.default_rng(91)
    rgb = rng.integers(0, 256, (512, 768, 3), dtype=np.uint8)
    assert erase.cache_png_options(rgb) == {"compress_type": zlib.Z_RLE}
    assert not erase.cache_png_options(np.repeat(rgb[:, :, :1], 3, axis=2))
    # Repeated texture: plenty of colours but the default exploits repetition much better.
    tile = np.tile(rgb[:, :97], (1, 8, 1))
    assert not erase.cache_png_options(tile)
    # A view above the guard must not allocate or compress even the sample.
    with patch.object(Image, "fromarray", side_effect=AssertionError("unexpected probe")):
        assert not erase.cache_png_options(np.broadcast_to(np.uint8(0), (8193, 8192, 3)))
        assert not erase.cache_png_options(rgb[:80])

    # An empty detection page exercises the production save without any inference.
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        out = tmp / "épreuve"
        det = {"page": "p.png", "size": [768, 512], "koharu": [], "ogkalu": []}
        (tmp / "p.json").write_text(json.dumps(det))
        Image.fromarray(rgb).save(tmp / "p.png")
        Image.new("L", (768, 512)).save(tmp / "p.glyphs.png")
        np.savez(tmp / "p.masks.npz")
        cached = out / "p.ours.png"
        with patch.multiple(erase, OUT=out, DET=tmp, OUT_ROOT=tmp, PAGES=tmp):
            for art, extras in (("lama", False), ("lama", True), ("flux", False)):
                erase.erase_page("p", None, art, None, None, None, extras=extras)
                with Image.open(cached) as im:
                    assert im.mode == "RGB" and not im.info and np.array_equal(rgb, np.asarray(im))
                if extras or art != "lama":
                    assert cached.read_bytes() == (tmp / "p.png").read_bytes()
            cached.unlink()
            cached.mkdir()
            try:
                erase.erase_page("p", None, "lama", None, None, None, extras=False)
            except (IsADirectoryError, PermissionError):  # (Windows refuses to open a folder as a file)
                pass
            else:
                raise AssertionError("write failure hidden")
    print("ok   Fast cache pixels, palette and size safeguards, diagnostics, Unicode path and write failures")


if __name__ == "__main__":
    main()
