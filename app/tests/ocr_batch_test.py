"""The OCR reader's batching (ocr_route.reader) and its timing (pipeline.Timed): an engine with .batch reads the
crops a page still needs BATCH per call, every reading lands on its own crop, a cached reading never asks for the
engine, two crops of one box are read once, and an engine without .batch is called crop by crop as before. No GPU
and no model: the engines are stand-ins. Run from app/:
  .venv/bin/python -I tests/ocr_batch_test.py
"""
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ocr_route  # noqa: E402
import ocr_engines  # noqa: E402
import pipeline  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    # The production CPT-flex wrapper must expose the model's list interface
    # so reader() can batch Japanese crops. Keep this check model-free.
    seen = []

    class FakeCpt:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, images):
            seen.append(images)
            if isinstance(images, list):
                return [f"text {im.width}" for im in images]
            return f"text {images.width}"

    with patch.dict(sys.modules, {"manga_ocr_cpt": types.SimpleNamespace(MangaOcrCPT=FakeCpt)}):
        cpt = ocr_engines.eng_cpt_flex()
        im = Image.new("RGB", (12, 8))
        expect("CPT-flex keeps the single-image interface", cpt(im) == "text 12")
        expect("CPT-flex exposes list inference",
               cpt.batch([im, Image.new("RGB", (13, 8))]) == ["text 12", "text 13"])
        expect("CPT-flex batch reaches the model", isinstance(seen[-1], list) and len(seen[-1]) == 2)

    with tempfile.TemporaryDirectory() as tmp:
        ocr_route.CROPS = Path(tmp)
        n = 2 * ocr_route.BATCH + 5
        d = Path(tmp) / "page"
        d.mkdir()
        files = [f"{i:02d}.png" for i in range(n)]
        for i, f in enumerate(files):  # each crop's width says which one it is
            Image.new("RGB", (10 + i, 8), "white").save(d / f)
        boxes = {f: [i, 0, i + 5, 5] for i, f in enumerate(files)}
        calls, asked = [], []

        def one(im):
            calls.append(1)
            return f" crop {im.width - 10} "
        one.batch = lambda ims: calls.append(len(ims)) or [f" crop {im.width - 10} " for im in ims]

        def get(name):
            asked.append(name)
            return one
        cached = ocr_route.reader(get)
        got = cached("page", "hayai", files, boxes)
        expect("every crop gets its own reading, stripped", got == {f: f"crop {i}" for i, f in enumerate(files)})
        expect("BATCH crops per call, the rest in the last", calls == [ocr_route.BATCH, ocr_route.BATCH, 5])
        cache = json.loads((d / "ocr_route_cache.json").read_text())
        expect("the readings are cached by box", cache["hayai"]["3,0,8,5"] == "crop 3" and len(cache["hayai"]) == n)
        calls.clear(), asked.clear()
        expect("read again: all from the cache", cached("page", "hayai", files, boxes) == got and not calls)
        expect("...and the engine isn't asked for", not asked)
        # one more crop, and a second crop of a box already there
        Image.new("RGB", (10 + n, 8), "white").save(d / "new.png")
        Image.new("RGB", (11 + n, 8), "white").save(d / "twin.png")  # (read, it would say "crop n+1")
        boxes2 = boxes | {"new.png": [900, 0, 905, 5], "twin.png": [900, 0, 905, 5]}
        got2 = cached("page", "hayai", files + ["new.png", "twin.png"], boxes2)
        expect("only the new box is read, once, from its first crop, for both",
               calls == [1] and got2["new.png"] == got2["twin.png"] == f"crop {n}")
        # an engine that reads one crop per call
        calls.clear()
        plain = lambda im: calls.append(1) or f"crop {im.width - 10}"
        got3 = ocr_route.reader(lambda name: plain)("page", "cpt-flex", files[:4], boxes)
        expect("an engine without .batch reads crop by crop", calls == [1, 1, 1, 1] and got3["03.png"] == "crop 3")
        short = lambda ims: ["only one"]
        try:
            ocr_route.reader(lambda name: types.SimpleNamespace(batch=short))("page", "broken", files[:2], boxes)
        except ValueError as e:
            expect("a short batch result raises a clear error", str(e) ==
                   "OCR engine 'broken' returned 1 readings for 2 crops")
        else:
            expect("a short batch result raises a clear error", False)
    # the pipeline's timer: a batch counts as that many calls, and only a model with .batch has one
    prof = {}
    timed = pipeline.Timed(one, "read: ocr hayai", prof)
    out = timed.batch([Image.new("RGB", (12, 8)), Image.new("RGB", (13, 8))])
    timed(Image.new("RGB", (14, 8)))
    expect("Timed.batch returns the readings and counts each crop", out == [" crop 2 ", " crop 3 "]
           and prof["read: ocr hayai"][1] == 3)
    expect("Timed has no .batch for a model without one",
           getattr(pipeline.Timed(plain, "x", prof), "batch", None) is None)
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
