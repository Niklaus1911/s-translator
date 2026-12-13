"""One row per over-art region: original | LaMa | OSOR | FLUX (from erase.py runs with ERASE_ART=lama/osor/flux).

Usage: .venv/bin/python -I benchmarks/compare3.py   -> out/compare3/<stem>.jpg (+ index of regions)
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
E = ROOT / "out" / "erase"
OUT = ROOT / "out" / "compare3"
ART = {"lama", "osor", "flux"}
FONT = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 16)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for rf in sorted(E.glob("*.regions.json")):
        stem = rf.name.removesuffix(".regions.json")
        regs = [r for r in json.loads(rf.read_text()) if r["method"] in ART]
        if not regs or not all((E / f"{stem}.ours_{a}.png").exists() for a in ART):
            continue
        ims = [Image.open(E / f"{stem}.{k}.png").convert("RGB") for k in ("orig", "ours_lama", "ours_osor", "ours_flux")]
        rows = []
        for i, r in enumerate(regs):
            x0, y0, x1, y1 = r["box"]
            m = 40
            box = (max(0, x0 - m), max(0, y0 - m), min(ims[0].width, x1 + m), min(ims[0].height, y1 + m))
            cr = [im.crop(box) for im in ims]
            s = min(2.0, 360 / cr[0].height)  # every row ~360 px tall; small regions are magnified
            cr = [c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS) for c in cr]
            rows.append((f"{stem} #{i}  box={r['box']}", cr))
        for k in range(0, len(rows), 4):  # 4 regions per sheet, each sheet as wide as its own widest row
            part = rows[k:k + 4]
            W = max(sum(c.width for c in cr) + 70 for _, cr in part)
            H = sum(cr[0].height + 26 for _, cr in part) + 30
            sh = Image.new("RGB", (W, H), (235, 235, 235))
            d = ImageDraw.Draw(sh)
            d.text((6, 6), "original  |  LaMa  |  OSOR  |  FLUX", fill=(0, 0, 0), font=FONT)
            y = 30
            for label, cr in part:
                d.text((6, y), label, fill=(190, 0, 0), font=FONT)
                x = 0
                for c in cr:
                    sh.paste(c, (x, y + 22))
                    x += c.width + 20
                y += cr[0].height + 26
            sh.save(OUT / f"{stem}_{k // 4}.jpg", quality=90)
        total += len(rows)
        print(stem, len(rows), "regions", sh.size)
    print("total over-art regions:", total)


if __name__ == "__main__":
    main()
