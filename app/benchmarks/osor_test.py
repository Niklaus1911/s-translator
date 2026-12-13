"""OSOR-SDXL (osor.py) on the hard over-art regions, next to FLUX: one comparison sheet per region.

Usage: .venv/bin/python -I benchmarks/osor_test.py   (OSOR_UPSCALE=1: upscale small crops, as the pipeline does)
Reads out/erase/<stem>.{orig,ours,ours_mask}.png (run erase.py with ERASE_ART=flux first). Writes out/osor/*.png
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
sys.path.insert(0, str(ROOT))
from osor import Osor, cache_prompt  # noqa: E402

E = ROOT / "out" / "erase"
OUT = ROOT / "out" / "osor"
CASES = [("hair", "mt_example_original", (619, 783, 728, 1099)),
         ("see_through", "ja_color_vertical", (1969, 1745, 2170, 2273)),
         ("blossoms", "ja_color_vertical", (118, 2436, 379, 2953)),
         ("glow_bubble", "ja_color_vertical", (1409, 1603, 1710, 2089)),
         ("yellow_bubble", "ja_color_vertical", (1830, 2571, 2056, 3009))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    t = time.time(); cache_prompt(); model = Osor(); print(f"loaded in {time.time() - t:.1f}s", flush=True)
    font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 18)
    from scipy.ndimage import gaussian_filter
    for name, stem, (x0, y0, x1, y1) in CASES:
        if not (E / f"{stem}.orig.png").exists():  # (mt_example_original can't be fetched: benchmarks/fetch_demo.py)
            print(f"{name}: skipped, no out/erase/{stem}.orig.png", flush=True)
            continue
        orig = Image.open(E / f"{stem}.orig.png").convert("RGB")
        flux = Image.open(E / f"{stem}.ours.png").convert("RGB")
        mask = Image.open(E / f"{stem}.ours_mask.png").convert("L")
        M = 128
        box = (max(0, x0 - M), max(0, y0 - M), min(orig.width, x1 + M), min(orig.height, y1 + M))
        crop, m = np.asarray(orig.crop(box)), np.asarray(mask.crop(box)) > 127
        model(crop, m)  # warm-up for this shape (AMD kernel selection), not timed
        torch.cuda.synchronize(); t = time.time()
        res = model(crop, m)
        torch.cuda.synchronize(); dt = time.time() - t
        a = np.clip(gaussian_filter(m.astype(np.float32), 1.0) * 1.6, 0, 1)[..., None]
        comp = Image.fromarray((res * a + crop * (1 - a)).astype(np.uint8))
        cells = [(Image.fromarray(crop), "original"), (flux.crop(box), "FLUX.2-klein (pipeline)"), (comp, f"OSOR-SDXL 1 step {dt:.1f}s")]
        sh = Image.new("RGB", (sum(c.width for c, _ in cells) + 40, crop.shape[0] + 30), "white")
        d = ImageDraw.Draw(sh); x = 0
        for c, lab in cells:
            d.text((x + 4, 4), lab, fill=(190, 0, 0), font=font); sh.paste(c, (x, 28)); x += c.width + 20
        sh.save(OUT / f"{name}{os.environ.get('OSOR_TAG', '')}.png")
        print(f"{name}: {crop.shape[1]}x{crop.shape[0]} -> {dt:.2f}s", flush=True)


if __name__ == "__main__":
    main()
