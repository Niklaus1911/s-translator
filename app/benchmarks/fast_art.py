"""Fast erasing on CPU against a known background (no detector, OCR, GPU, downloads or translator).

Run from app/, with the base LaMa weights installed:
  .venv/bin/python -I benchmarks/fast_art.py
  mkdir -p out && git show 4bb41ce:app/erase.py > out/before.py
  .venv/bin/python -I benchmarks/fast_art.py --before out/before.py

The art is Pepper&Carrot by David Revoy (CC BY 4.0, samples/{color,zh}/LICENSE.txt). Overlay type, mark
it as text to erase (no language/SFX routing), then run erase.ours with a tight box and the glyph core.
This tests neither detection nor translation. Both versions use the current helpers and model weights.
Inspect the PNGs and per-case scores in out/fast_art/.

RGB mean absolute error (0–255, lower is better), averaged equally across cases: ink = the overlay
including outlines; rim = the 16 px of art around it; area = both together. These sets are fixed, not
the eraser's mask. A missed outline can give perfect rim error! Also count contrasting overlay pixels
(strong: ≥64 levels in any channel) barely changed (stuck: ≤2 in all channels), and changes beyond
the rim (changed_far). These are diagnostics, not a measure of how convincing an inpainting looks.
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "fast_art"
WEIGHTS = ROOT / "models/lama/anime-manga-big-lama.pt"

# Two centres per page. Tune on color; keep the other episode (zh) for confirmation.
CENTRES = {
    "color": [("31p02", (595, 525), (693, 3024)), ("37p01", (567, 1575), (1813, 1204)),
              ("37p02", (546, 777), (1603, 1127)), ("37p03", (1155, 1645), (1960, 1813))],
    "zh": [("06p01", (658, 525), (1582, 1183)), ("06p02", (1218, 476), (1022, 1057)),
           ("06p03", (1575, 371), (1463, 2989)), ("06p04", (1365, 1148), (1869, 2737))],
}
# Type, size, ink, outline, width, missing edge of the glyph mask.
STYLES = [("GO!", 56, "#f8f6df", "black", 0, 0), ("31", 84, "#271102", "white", 3, 1),
          ("?!", 70, "white", "black", 6, 0), ("NOW", 42, "black", "white", 8, 0),
          ("12", 74, "#edc53e", "#402f26", 10, 2), ("HEY", 56, "#3e3051", "#efe4cb", 5, 1),
          ("?", 84, "#202735", "white", 0, 1), ("!", 90, "#ffffff", "#181421", 10, 0)]


def cases(edition):
    styles = iter(STYLES)
    for page, *centres in CENTRES[edition]:
        with Image.open(ROOT.parent / f"samples/{edition}/pages/pc_e{page}.jpg") as im:
            for i, (x, y) in enumerate(centres):
                bg = im.crop((x - 192, y - 192, x + 192, y + 192)).convert("RGB")
                text, size, ink, edge, stroke, shrink = next(styles)
                opts = dict(xy=(192, 192), text=text, anchor="mm",
                            font=ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), size))
                layer = Image.new("RGBA", bg.size)
                ImageDraw.Draw(layer).text(**opts, fill=ink, stroke_width=stroke, stroke_fill=edge)
                core = Image.new("L", bg.size)
                ImageDraw.Draw(core).text(**opts, fill=255)
                glyphs = cv2.erode(np.asarray(core), np.ones((3, 3), np.uint8), iterations=shrink) > 127
                src = Image.alpha_composite(bg.convert("RGBA"), layer).convert("RGB")
                yield f"{page}-{i}", np.asarray(bg), np.asarray(src), glyphs, np.asarray(layer)[..., 3] > 0


def score(truth, src, ink, out):
    area = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
    rim = area & ~ink
    if not ink.any() or not rim.any():
        raise ValueError("need both overlay and surrounding artwork")
    error = np.abs(out.astype(np.int16) - truth)
    movement = np.abs(out.astype(np.int16) - src).max(2)
    strong = ink & (np.abs(src.astype(np.int16) - truth).max(2) >= 64)
    return {"area_mae": float(error[area].mean()), "ink_mae": float(error[ink].mean()),
            "rim_mae": float(error[rim].mean()),
            "stuck": int((strong & (movement <= 2)).sum()), "strong": int(strong.sum()),
            "changed_far": int((~area & (movement > 0)).sum())}


def sheet(path, images):
    h, w = next(iter(images.values())).shape[:2]
    canvas = Image.new("RGB", (len(images) * w, h + 56), "#202530")
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 14)
    for i, (label, rgb) in enumerate(images.items()):
        d.text((i * w + 8, 6), label, font=font, fill="white")
        canvas.paste(Image.fromarray(rgb), (i * w, 28))
    d.text((8, h + 34), f"{path.stem}   /   Pepper&Carrot by David Revoy (peppercarrot.com), "
           "creativecommons.org/licenses/by/4.0/   /   cropped, synthetic type", font=font, fill="white")
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", type=Path, help="also run a trusted earlier erase.py")
    p.add_argument("--set", choices=CENTRES, help="default: both")
    args = p.parse_args()
    sys.path.insert(0, str(ROOT))
    import erase
    import fetch_models
    import torch
    item = next(i for i in fetch_models.load(["base"]) if i["dir"] == "lama")
    if not WEIGHTS.is_file() or fetch_models.sha256(WEIGHTS) != item["files"][WEIGHTS.name]["sha256"]:
        sys.exit("Install the base LaMa weights (see models.json) before running this benchmark.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    runs = {}
    if args.before:
        if not args.before.is_file() or args.before.suffix != ".py":
            p.error("--before needs a Python file")
        spec = importlib.util.spec_from_file_location("before", args.before)
        runs["before"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runs["before"])
    runs["current"] = erase
    for mod in runs.values():
        mod.DEV = "cpu"
    models = {k: mod.Lama(WEIGHTS) for k, mod in runs.items()}
    for edition in ([args.set] if args.set else CENTRES):
        dest = OUT / edition
        dest.mkdir(exist_ok=True, parents=True)
        rows = []
        print(edition, " | ".join(["input", *runs, "truth"]), flush=True)
        for case, truth, src, glyphs, ink in cases(edition):
            x, y, w, h = cv2.boundingRect(glyphs.astype(np.uint8))
            images = {"Input (synthetic type)": src}
            for key, mod in runs.items():
                region = {"box_i": [x, y, x + w, y + h]}
                out, mask, log = mod.ours(src.copy(), [region], glyphs.copy(), [], models[key])
                if np.any(out[~mask] != src[~mask]):
                    sys.exit(f"{case} {key}: changed pixels outside erase mask")
                method = log[0]["method"]
                images[f"{key.capitalize()} ({method})"] = out
                rows.append(dict(case=case, run=key, method=method, **score(truth, src, ink, out)))
            images["Original art"] = truth
            sheet(dest / f"{case}.png", images)
        for key in runs:
            got = [row for row in rows if row["run"] == key]
            routes = dict(Counter(r["method"] for r in got))
            means = ("area_mae", "ink_mae", "rim_mae")
            print(f"{key} {routes}:", *(f"{k}={np.mean([r[k] for r in got]):.3f}" for k in means),
                  *(f"{k}={sum(r[k] for r in got)}" for k in ("stuck", "strong", "changed_far")))
        (dest / "scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
