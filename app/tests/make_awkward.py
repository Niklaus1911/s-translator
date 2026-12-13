"""The awkward-page test CBZ (out/awkward/awkward.cbz), from the demo pages (benchmarks/fetch_demo.py) and
Pepper&Carrot: edge boxes, sizes,
image modes, EXIF rotation, spreads, webtoon strips, blank/black/English pages, a corrupt file, odd names.
Run: .venv/bin/python -I tests/make_awkward.py   then   .venv/bin/python -I pipeline.py out/awkward/awkward.cbz"""
import io, json, zipfile
from pathlib import Path
from PIL import Image
B = Path(__file__).resolve().parent.parent
S = B.parent / "samples"
out = {}

def jpg(im, **k):
    b = io.BytesIO(); im.save(b, "JPEG", quality=92, **k); return b.getvalue()
def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()

kd = Image.open(S / "demo/full/koharu_det_1.jpg").convert("RGB")
st = Image.open(S / "demo/full/ja_bw_starry.png").convert("RGB")
mt = st  # (until 2026-12-13 mt_example_original, a page with no source left to fetch it from)
# 01/02: a text box cut by the page edge: crop through the middle of the first koharu text box
det_f = B / "out/detect/ja_bw_starry.json"  # cut through the first text box (the page's middle without it)
if det_f.exists():
    tb = [x["box"] for x in json.loads(det_f.read_text())["koharu"] if x["cls"] == "text"][0]
    cx, cy = int((tb[0] + tb[2]) / 2), int((tb[1] + tb[3]) / 2)
else:
    cx, cy = mt.width // 2, mt.height // 2
out["01_edge_topleft.jpg"] = jpg(mt.crop((cx, cy, mt.width, mt.height)))
out["02_edge_bottomright.jpg"] = jpg(mt.crop((0, 0, cx, cy)).resize((max(cx, 300), max(cy, 300))) if cx < 300 or cy < 300 else mt.crop((0, 0, cx, cy)))
out["03_tiny.png"] = png(kd.resize((240, round(240 * kd.height / kd.width)), Image.LANCZOS))
pc = Image.open(S / "color/pages/pc_e37p02.jpg").convert("RGB")
out["04_huge.jpg"] = jpg(pc.resize((round(pc.width * 1.5), round(pc.height * 1.5)), Image.LANCZOS))
out["05_gray.png"] = png(mt.convert("L"))
out["06_cmyk.jpg"] = jpg(kd.convert("CMYK"))
rgba = st.convert("RGBA")  # white paper made transparent (a PNG exported with a transparent background)
px = rgba.load()
for y in range(rgba.height):
    for x in range(rgba.width):
        r, g, b, _ = px[x, y]
        if r > 235 and g > 235 and b > 235:
            px[x, y] = (0, 0, 0, 0)
out["07_transparent.png"] = png(rgba)
out["08_palette.png"] = png(mt.quantize(256))
out["09_16bit.png"] = png(st.convert("L").point(lambda v: v * 256, "I").convert("I;16"))
e1 = Image.open(S / "zh/pages/pc_e06p01.jpg").convert("RGB"); e2 = Image.open(S / "zh/pages/pc_e06p02.jpg").convert("RGB")
w = 1200; e1 = e1.resize((w, round(w * e1.height / e1.width))); e2 = e2.resize((w, round(w * e2.height / e2.width)))
sp = Image.new("RGB", (2 * w, max(e1.height, e2.height)), "white"); sp.paste(e2, (0, 0)); sp.paste(e1, (w, 0))
out["10_spread.jpg"] = jpg(sp)
ko = Image.open(S / "demo/full/ko_manhwa.jpg").convert("RGB")
strip = Image.new("RGB", (ko.width, ko.height * 3), "white")
for k in range(3):
    strip.paste(ko, (0, k * ko.height))
out["11_webtoon.jpg"] = jpg(strip)
out["12_blank.png"] = png(Image.new("RGB", (800, 1150), "white"))
out["13_black.png"] = png(Image.new("RGB", (800, 1150), "black"))
out["14_english.jpg"] = jpg(Image.open(S / "color/reference_en/pc_e37p02.en.jpg").convert("RGB").resize((1240, 1751)))
good = jpg(kd)
out["15_corrupt.jpg"] = good[: len(good) * 2 // 5]
# 16: pixels stored sideways with an EXIF orientation tag (6 = rotate 90° clockwise to view): viewers show it upright
ex = Image.Exif(); ex[0x0112] = 6
out["16_exif_rotated.jpg"] = jpg(kd.rotate(90, expand=True), exif=ex.tobytes())
b = io.BytesIO(); kd.save(b, "WEBP", quality=90); out["17_webp.webp"] = b.getvalue()
out["chapter 1/18_第1話 ページ.png"] = png(st)
b = io.BytesIO(); kd.resize((200, 280)).save(b, "GIF"); out["19_cover.gif"] = b.getvalue()
out["ComicInfo.xml"] = b'<?xml version="1.0"?><ComicInfo><Title>awkward test</Title></ComicInfo>'
(B / "out/awkward").mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(B / "out/awkward/awkward.cbz", "w", zipfile.ZIP_STORED) as z:
    for n, data in out.items():
        z.writestr(n, data)
print(len(out), "entries;", ", ".join(f"{n} {len(d) // 1024} KB" for n, d in out.items()))
