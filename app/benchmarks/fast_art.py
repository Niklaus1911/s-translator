"""Fast erasing on CPU against a known background (no detector, OCR, GPU, downloads or translator).

Run from app/, with the base LaMa weights installed:
  .venv/bin/python -I benchmarks/fast_art.py
  mkdir -p out && git show 4bb41ce:app/erase.py > out/before.py
  .venv/bin/python -I benchmarks/fast_art.py --before out/before.py

Add --set cjk for a separate transfer test using Chinese and Korean balloon lettering and fresh
background crops from the same eight pages, not font-rendered Latin. Its core mask is thresholded from
the isolated text, not predicted by a detector, and outlines are synthetic. No image downloads.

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Before Pillow's fonts: on Windows this loads our FriBiDi, so the overlays are laid out with raqm as on Linux.
# Without it Pillow's basic layout draws the type a little differently, and a punctuation case flipped routes.
import languages  # noqa: E402,F401

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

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


# Real letter shapes lifted from white balloons, transferred to 16 other 384 px crops on the same
# licensed pages. These backgrounds don't overlap the Latin tests. No new models or fonts.
# Edition, glyph source and crop (right/bottom exclusive), background page and two centres.
CJK = [
    ("zh", "06p01", (190, 1018, 542, 1076), "06p02", (1766, 995), (692, 3112)),
    ("zh", "06p02", (842, 1803, 1119, 1867), "06p03", (1183, 1362), (2030, 1949)),
    ("zh", "06p03", (571, 851, 1090, 990), "06p04", (433, 870), (542, 3009)),
    ("zh", "06p04", (277, 1647, 548, 1711), "06p01", (1183, 683), (1333, 3112)),
    ("color", "31p02", (350, 1611, 461, 1720), "37p03", (485, 1406), (1967, 3038)),
    ("color", "37p01", (735, 2271, 1022, 2314), "37p02", (1887, 1672), (1927, 2938)),
    ("color", "37p03", (179, 164, 387, 343), "31p02", (1229, 1300), (1789, 3103)),
    ("color", "37p03", (867, 3204, 1171, 3258), "37p01", (767, 450), (1379, 1625)),
]


def cjk_cases():
    for i, (edition, source, box, page, *centres) in enumerate(CJK):
        root = ROOT.parent / "samples" / edition / "pages"
        with Image.open(root / f"pc_e{source}.jpg") as im:
            alpha = im.crop(box).convert("L").point(lambda v: max(0, min(255, (245 - v) * 255 / 225)))
        # Clip JPEG speckle, preserve antialiasing, then centre the type on the background.
        alpha = alpha.crop(alpha.getbbox())
        scale = min(204 / alpha.width, 128 / alpha.height)
        alpha = alpha.resize((round(alpha.width * scale), round(alpha.height * scale)), Image.Resampling.BILINEAR)
        core = Image.new("L", (384, 384))
        core.paste(alpha, ((384 - alpha.width) // 2, (384 - alpha.height) // 2))
        glyphs = np.asarray(core) > 127
        with Image.open(root / f"pc_e{page}.jpg") as im:
            for j, (x, y) in enumerate(centres):
                bg = im.crop((x - 192, y - 192, x + 192, y + 192)).convert("RGB")
                _, _, ink, edge, stroke, _ = STYLES[(i + 3 * j) % len(STYLES)]
                outline = np.asarray(core)
                src = bg.copy()
                if stroke:
                    side = 2 * stroke + 1
                    outline = cv2.dilate(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
                    src.paste(Image.new("RGB", bg.size, edge), mask=Image.fromarray(outline))
                src.paste(Image.new("RGB", bg.size, ink), mask=core)
                yield f"{source}-on-{page}-{j}", np.asarray(bg), np.asarray(src), glyphs, outline > 0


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
           "creativecommons.org/licenses/by/4.0/   /   cropped, overlaid type", font=font, fill="white")
    canvas.save(path)


def report(rows):
    for key in dict.fromkeys(row["run"] for row in rows):
        got = [row for row in rows if row["run"] == key]
        routes = dict(Counter(r["method"] for r in got))
        means = ("area_mae", "ink_mae", "rim_mae")
        print(f"{key} {routes}:", *(f"{k}={np.mean([r[k] for r in got]):.3f}" for k in means),
              *(f"{k}={sum(r[k] for r in got)}" for k in ("stuck", "strong", "changed_far")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", type=Path, help="also run a trusted earlier erase.py")
    p.add_argument("--set", choices=[*CENTRES, "cjk"], help="default: both Latin sets")
    args = p.parse_args()
    sys.path.insert(0, str(ROOT))
    import erase
    import fetch_models
    import torch
    item = next(i for i in fetch_models.load(["base"]) if i["dir"] == "lama")
    if not WEIGHTS.is_file() or fetch_models.sha256(WEIGHTS) != item["files"][WEIGHTS.name]["sha256"]:
        sys.exit("Install the base LaMa weights (see models.json) before running this benchmark.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    editions = [args.set] if args.set else CENTRES
    sets = {k: cjk_cases() if k == "cjk" else cases(k) for k in editions}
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
    pooled = []
    for edition, examples in sets.items():
        dest = OUT / edition
        dest.mkdir(exist_ok=True, parents=True)
        rows = []
        # Supply known isolated punctuation labels like the OCR result in production.
        # Both arms get the same label; this still never runs an OCR model.
        punctuation = ({f"{page}-{i}": STYLES[2 * j + i][0]
                        for j, (page, *_) in enumerate(CENTRES[edition]) for i in range(2)
                        if STYLES[2 * j + i][0] in ("?", "!")} if edition in CENTRES else {})
        print(edition, " | ".join(["input", *runs, "truth"]), flush=True)
        for case, truth, src, glyphs, ink in examples:
            x, y, w, h = cv2.boundingRect(glyphs.astype(np.uint8))
            images = {"Input (transferred)" if edition == "cjk" else "Input (synthetic type)": src}
            for key, mod in runs.items():
                region = {"box_i": [x, y, x + w, y + h], "ocr": punctuation.get(case)}
                out, mask, log = mod.ours(src.copy(), [region], glyphs.copy(), [], models[key])
                if np.any(out[~mask] != src[~mask]):
                    sys.exit(f"{case} {key}: changed pixels outside erase mask")
                method = log[0]["method"]
                images[f"{key.capitalize()} ({method})"] = out
                result = dict(case=case, run=key, method=method, **score(truth, src, ink, out))
                # This transferred Korean contour is the regression fixture for broad
                # gradient recovery. It must erase the thick text outline while keeping
                # the blue artwork around it. Keep the assertion on the current code only
                # so a comparison run can still report the old baseline.
                if (edition == "cjk" and case == "37p03-on-37p01-0" and key == "current"
                        and (result["stuck"] > 64 or result["area_mae"] >= 5.0)):
                    raise AssertionError(f"{case} recovery regressed: {result}")
                rows.append(result)
            images["Original art"] = truth
            sheet(dest / f"{case}.png", images)
        report(rows)
        pooled.extend(rows)
        (dest / "scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    if len(sets) > 1:
        print("Pooled across editions:")
        report(pooled)
    if args.before:
        # A few corrected flat fills can dominate the mean. Show the typical change and matched routes too.
        pairs = list(zip(pooled[::2], pooled[1::2], strict=True))
        assert all(a["case"] == b["case"] and (a["run"], b["run"]) == ("before", "current") for a, b in pairs)
        gain = np.array([a["area_mae"] - b["area_mae"] for a, b in pairs])
        print(f"Area MAE (before − current): median {np.median(gain):.3f}, "
              f"{sum(gain > 0)} improved, {sum(gain == 0)} tied, {sum(gain < 0)} worse")
        both = [r for a, b in pairs if a["method"] == b["method"] == "lama" for r in (a, b)]
        if both:
            print(f"LaMa in both versions ({len(both) // 2}/{len(pairs)} cases):")
            report(both)


if __name__ == "__main__":
    main()
