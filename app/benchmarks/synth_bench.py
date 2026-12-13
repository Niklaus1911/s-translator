"""Synthetic text-over-art benchmark: real artwork without text + rendered manga-style text, so every eraser can
be scored against the true background.

  .venv/bin/python -I benchmarks/synth_bench.py make            -> out/synth/cases/NN_{win,truth,mask}.png + cases.json
  ERASER=lama|osor|flux .venv/bin/python -I benchmarks/synth_bench.py run   -> out/synth/res_<eraser>/NN.png
  .venv/bin/python -I benchmarks/synth_bench.py score           -> table (LPIPS, PSNR inside the erased area) + sheets
"""
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
sys.path.insert(0, str(ROOT))
PAGES = ROOT.parent / "samples" / "demo" / "full"
DET = Path(os.environ.get("BENCH_OUT") or ROOT / "out") / "detect"  # BENCH_OUT: a job of samples/demo/full
OUT = ROOT / "out" / "synth"
CASES = OUT / "cases"
# the test text's CJK font, from the system: SYNTH_FONT, else Arch's or Fedora's Noto Sans CJK
FONT = os.environ.get("SYNTH_FONT") or next((f for f in (
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc") if Path(f).exists()), None)


def cjk_font(size):
    if not FONT:
        sys.exit("no CJK font found for the test text: set SYNTH_FONT to a Noto Sans CJK file")
    font = ImageFont.truetype(FONT, size, index=0)  # index 0 = JP
    try:
        font.set_variation_by_name("Bold")  # Fedora's is a variable font, Thin by default
    except OSError:
        pass
    return font


PHRASES = ["そうだよどうでもいい事じゃねーか", "今ならまだどこかに隠すこともできるが", "俺には関係ないし放っておくか",
           "桜を見ると思い出す", "さっきのお節介焼き", "これで春からまた一緒だね", "朝からいきなり変な奴に会った",
           "調子狂うけど気にするな", "銀行を襲う", "実戦剣術も一流です", "素直にあやまるしか", "少し黙っていろ",
           "警察にも先生にも", "ノートにかわいい動物を描いて", "立川で見た巨大な眼は"]


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def text_free_mask(stem, shape):
    det = json.loads((DET / f"{stem}.json").read_text())
    m = np.zeros(shape, np.uint8)
    for x in det["koharu"] + det["ogkalu"]:
        if x["cls"] == "panel":
            continue
        x0, y0, x1, y1 = [int(v) for v in x["box"]]
        m[max(0, y0):y1, max(0, x0):x1] = 1
    g = np.asarray(Image.open(DET / f"{stem}.glyphs.png")) > 0
    m |= g.astype(np.uint8)
    return cv2.dilate(m, disk(25)) > 0


def render_text(w, h, rng, light_text):
    """Vertical Japanese text, 2-3 columns, outlined like manga text over art. Returns RGBA layer + glyph core."""
    size = rng.randint(max(18, w // 11), max(22, w // 7))
    font = cjk_font(size)
    cols = rng.randint(2, 3)
    stroke = max(2, size // 7)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    core = Image.new("L", (w, h), 0)
    d, dc = ImageDraw.Draw(layer), ImageDraw.Draw(core)
    fill, outline = ((255, 255, 255), (20, 20, 20)) if light_text else ((20, 20, 20), (255, 255, 255))
    total_w = cols * int(size * 1.25)
    x = (w + total_w) // 2 - int(size * 1.15) + rng.randint(-w // 10, w // 10)
    for c in range(cols):
        phrase = rng.choice(PHRASES)
        n = min(len(phrase), max(3, int(h * 0.8 / (size * 1.05))))
        y = (h - int(n * size * 1.05)) // 2 + rng.randint(-h // 12, h // 12)
        for ch in phrase[:n]:
            d.text((x, y), ch, font=font, fill=fill + (255,), stroke_width=stroke, stroke_fill=outline + (255,))
            dc.text((x, y), ch, font=font, fill=255)
            y += int(size * 1.05)
        x -= int(size * 1.25)
    return layer, np.asarray(core) > 0, stroke


def make(n_cases=32, seed=0):
    rng = random.Random(seed)
    CASES.mkdir(parents=True, exist_ok=True)
    cands = []
    for p in sorted(PAGES.iterdir()):
        page = np.asarray(Image.open(p).convert("RGB"))
        H, W = page.shape[:2]
        busy = text_free_mask(p.stem, (H, W))
        gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        cw, ch = int(W * 0.16), int(H * 0.2)  # text area; the window adds 128 px of context around it
        for _ in range(400):
            x0, y0 = rng.randint(128, max(129, W - cw - 128)), rng.randint(128, max(129, H - ch - 128))
            if x0 + cw + 128 > W or y0 + ch + 128 > H:
                continue
            if busy[y0:y0 + ch, x0:x0 + cw].mean() > 0.01:
                continue
            patch = page[y0:y0 + ch, x0:x0 + cw]
            if patch.std() < 6:  # plain paper is handled by flat fills, not by these erasers
                continue
            cands.append((float(lap[y0:y0 + ch, x0:x0 + cw].mean()), p.stem, x0, y0, cw, ch))
    # keep a spread of detail levels, at most 5 per page, no overlapping picks
    cands.sort(reverse=True)
    picked, per_page = [], {}
    for c in cands:
        _, stem, x0, y0, cw, ch = c
        if per_page.get(stem, 0) >= 5:
            continue
        if any(s == stem and abs(x0 - a) < cw and abs(y0 - b) < ch for _, s, a, b, _, _ in picked):
            continue
        picked.append(c)
        per_page[stem] = per_page.get(stem, 0) + 1
    picked = picked[:n_cases]
    meta = []
    for i, (detail, stem, x0, y0, cw, ch) in enumerate(picked):
        page = Image.open(next(PAGES.glob(stem + ".*"))).convert("RGB")
        win_box = (x0 - 128, y0 - 128, x0 + cw + 128, y0 + ch + 128)
        truth = page.crop(win_box)
        layer, core, stroke = render_text(cw, ch, rng, light_text=rng.random() < 0.3)
        full_layer = Image.new("RGBA", truth.size, (0, 0, 0, 0))
        full_layer.paste(layer, (128, 128))
        win = Image.alpha_composite(truth.convert("RGBA"), full_layer).convert("RGB")
        alpha = np.zeros((truth.height, truth.width), bool)
        alpha[128:128 + ch, 128:128 + cw] = np.asarray(layer)[..., 3] > 0
        gcore = np.zeros_like(alpha)
        gcore[128:128 + ch, 128:128 + cw] = core
        # same mask rule as the real pipeline: whole outline + 6 px, glyph core + 16 px
        mask = (cv2.dilate(alpha.astype(np.uint8), disk(6)) > 0) | (cv2.dilate(gcore.astype(np.uint8), disk(16)) > 0)
        truth.save(CASES / f"{i:02d}_truth.png")
        win.save(CASES / f"{i:02d}_win.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(CASES / f"{i:02d}_mask.png")
        meta.append({"id": i, "page": stem, "box": win_box, "detail": round(detail, 1)})
    (CASES / "cases.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta)} cases; detail range {meta[-1]['detail']}-{meta[0]['detail']}")


def run(eraser):
    import torch
    from erase import FluxSdcpp, Lama
    meta = json.loads((CASES / "cases.json").read_text())
    if eraser == "lama":
        model = Lama(ROOT / "models/lama/anime-manga-big-lama.pt")
    elif eraser == "osor":
        from osor import Osor, cache_prompt
        cache_prompt()
        model = Osor(upscale=True)
    else:
        model = FluxSdcpp()
    od = OUT / f"res_{eraser}"
    od.mkdir(parents=True, exist_ok=True)
    import time
    times = []
    for c in meta:
        win = np.asarray(Image.open(CASES / f"{c['id']:02d}_win.png").convert("RGB"))
        cm = np.asarray(Image.open(CASES / f"{c['id']:02d}_mask.png")) > 127
        torch.cuda.synchronize(); t = time.time()
        res = model(win, cm).astype(np.float32)
        torch.cuda.synchronize(); times.append(time.time() - t)
        if eraser == "lama":
            out = win.astype(np.float32).copy()
            out[cm] = res[cm]
        else:
            out = postprocess(win, cm, res)
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(od / f"{c['id']:02d}.png")
    print(f"{eraser}: {len(meta)} cases, {np.mean(times):.2f}s/case (first incl. warm-up {times[0]:.1f}s)")


def postprocess(win, cm, res):
    """Post-processing for diffusion erasers, identical to erase.py: colour-drift correction, smooth-surround
    colour matching, 1-2 px soft edge. win uint8 HxWx3, cm bool HxW, res float32 HxWx3 -> uint8."""
    from scipy.ndimage import gaussian_filter
    from erase import dilate
    out = win.astype(np.float32).copy()
    if True:
            known = (~cm & dilate(cm, 24)).astype(np.float32)
            diff = (win.astype(np.float32) - res) * known[..., None]
            num = np.stack([gaussian_filter(diff[..., k], 12) for k in range(3)], -1)
            den = gaussian_filter(known, 12)[..., None]
            res = np.clip(res + np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0), 0, 255)
            ring = dilate(cm, 10) & ~cm
            base = gaussian_filter(win.astype(np.float32), (4, 4, 0))
            if ring.sum() > 50 and base[ring].std(0).max() < 12:
                smooth = cv2.inpaint(np.ascontiguousarray(win), cm.astype(np.uint8) * 255, 12, cv2.INPAINT_TELEA).astype(np.float32)
                smooth = gaussian_filter(smooth, (10, 10, 0))
                low = gaussian_filter(res, (10, 10, 0))
                res = np.where(cm[..., None], np.clip(res - low + smooth, 0, 255), res)
            a = np.clip(gaussian_filter(cm.astype(np.float32), 1.0) * 1.6, 0, 1)[..., None]
            wr = dilate(cm, 2)
            out[wr] = res[wr] * a[wr] + out[wr] * (1 - a[wr])
    return np.clip(out, 0, 255).astype(np.uint8)


def score():
    import lpips
    import torch
    net = lpips.LPIPS(net="alex", verbose=False).cuda()
    meta = json.loads((CASES / "cases.json").read_text())
    erasers = [e for e in ("lama", "osor", "flux") if (OUT / f"res_{e}").exists()]
    erasers += sorted(p.name.removeprefix("res_") for p in OUT.glob("res_sdcpp_*") if len(list(p.glob("[0-9][0-9].png"))) >= len(meta))
    rows = []
    for c in meta:
        truth = np.asarray(Image.open(CASES / f"{c['id']:02d}_truth.png").convert("RGB")).astype(np.float32)
        cm = np.asarray(Image.open(CASES / f"{c['id']:02d}_mask.png")) > 127
        ys, xs = np.nonzero(cm)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        row = {"id": c["id"], "detail": c["detail"], "page": c["page"]}
        for e in erasers:
            res = np.asarray(Image.open(OUT / f"res_{e}" / f"{c['id']:02d}.png").convert("RGB")).astype(np.float32)
            mse = ((res[cm] - truth[cm]) ** 2).mean()
            row[f"psnr_{e}"] = float(10 * np.log10(255 ** 2 / max(float(mse), 1e-6)))
            t = lambda a: torch.from_numpy(a[y0:y1, x0:x1].transpose(2, 0, 1)[None] / 127.5 - 1).float().cuda()
            with torch.no_grad():
                row[f"lpips_{e}"] = float(net(t(res), t(truth)))
        rows.append(row)
    (OUT / "scores.json").write_text(json.dumps(rows, indent=1))
    med = np.median([r["detail"] for r in rows])
    for name, sel in (("all", rows), ("detailed art", [r for r in rows if r["detail"] >= med]),
                      ("smoother art", [r for r in rows if r["detail"] < med])):
        print(f"\n== {name} ({len(sel)} cases)  LPIPS lower is better, PSNR higher is better")
        for e in erasers:
            print(f"  {e:<5} LPIPS {np.mean([r[f'lpips_{e}'] for r in sel]):.4f}   PSNR {np.mean([r[f'psnr_{e}'] for r in sel]):.2f} dB")
        wins = {e: sum(min(erasers, key=lambda k: r[f"lpips_{k}"]) == e for r in sel) for e in erasers}
        print("  best-LPIPS count:", wins)
    # visual sheets: truth | with text | lama | osor | flux
    font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 15)
    for start in range(0, len(meta), 8):
        cells = []
        for c in meta[start:start + 8]:
            ims = [Image.open(CASES / f"{c['id']:02d}_truth.png"), Image.open(CASES / f"{c['id']:02d}_win.png")]
            ims += [Image.open(OUT / f"res_{e}" / f"{c['id']:02d}.png") for e in erasers]
            cells.append((c, [im.convert("RGB") for im in ims]))
        th = 300
        rows_img = []
        for c, ims in cells:
            ims = [im.resize((int(im.width * th / im.height), th), Image.LANCZOS) for im in ims]
            rows_img.append((c, ims))
        W = max(sum(i.width for i in ims) + 20 * len(ims) for _, ims in rows_img)
        sh = Image.new("RGB", (W, len(rows_img) * (th + 24) + 26), (235, 235, 235))
        d = ImageDraw.Draw(sh)
        d.text((6, 4), "truth | with text | " + " | ".join(erasers), fill=(0, 0, 0), font=font)
        y = 26
        for c, ims in rows_img:
            r = next(x for x in rows if x["id"] == c["id"])
            d.text((6, y), f"#{c['id']} {c['page']} detail={c['detail']}  " +
                   "  ".join(f"{e}: LPIPS {r[f'lpips_{e}']:.3f}" for e in erasers), fill=(190, 0, 0), font=font)
            x = 0
            for im in ims:
                sh.paste(im, (x, y + 20)); x += im.width + 20
            y += th + 24
        sh.save(OUT / f"sheet_{start // 8}.jpg", quality=88)


if __name__ == "__main__":
    {"make": make, "run": lambda: run(os.environ.get("ERASER", "lama")), "score": score}[sys.argv[1]]()
