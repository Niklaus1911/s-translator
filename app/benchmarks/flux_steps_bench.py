"""What makes FLUX faster per region, and what it costs: steps, picture size and the reference image, on the
synthetic benchmark (scored against the true background) and on the real pages that have text over artwork.

  .venv/bin/python -I benchmarks/synth_bench.py make                       -> out/synth/cases (once; BENCH_OUT=<a job>)
  .venv/bin/python -I benchmarks/flux_steps_bench.py run [NAME,...]        -> out/synth/res_<NAME>/NN.png, times.json
  .venv/bin/python -I benchmarks/flux_steps_bench.py score                 -> the table (LPIPS, PSNR, s per case)
  .venv/bin/python -I benchmarks/flux_steps_bench.py real JOB:STEM,... ... -> out/flux_steps/s<N>/<job>/<stem>.ours.png
                                                                              (the erase stage, 4, 3 and 2 steps)
"""
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")  # PyTorch + HIP sd-server (pipeline.py)

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and modules
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import synth_bench as sb  # noqa: E402

# name: (longest side, steps[, the reference image's longest side; 0 = no reference image])
# side 0: the crop's own size, never above 768 (no upscaling)
CONFIGS = {"s768_4": (768, 4), "s768_3": (768, 3), "s768_2": (768, 2), "s640_4": (640, 4), "s640_3": (640, 3),
           "s512_4": (512, 4), "native_4": (0, 4), "ref512_4": (768, 4, 512), "ref384_4": (768, 4, 384),
           "noref_4": (768, 4, 0), "ref512_3": (768, 3, 512)}


def flux_server():
    from erase import FluxSdcpp

    class Flux(FluxSdcpp):  # the reference image at another size than the picture being erased, or left out
        ref_side = None

        def _call(self, method, path, data=None):
            if data and "ref_images" in data and self.ref_side is not None:
                if self.ref_side == 0:
                    data["ref_images"] = []
                else:
                    im = Image.open(io.BytesIO(base64.b64decode(data["ref_images"][0])))
                    s = self.ref_side / max(im.size)
                    im = im.resize((max(16, round(im.width * s / 16) * 16), max(16, round(im.height * s / 16) * 16)),
                                   Image.LANCZOS)
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    data["ref_images"] = [base64.b64encode(buf.getvalue()).decode()]
            return super()._call(method, path, data)
    return Flux()


def run(only=None):
    from erase import Lama
    meta = json.loads((sb.CASES / "cases.json").read_text())
    cases = [(c, np.asarray(Image.open(sb.CASES / f"{c['id']:02d}_win.png").convert("RGB")),
              np.asarray(Image.open(sb.CASES / f"{c['id']:02d}_mask.png")) > 127) for c in meta]
    tf = sb.OUT / "times.json"
    times = json.loads(tf.read_text()) if tf.exists() else {}
    lama = Lama(ROOT / "models/lama/anime-manga-big-lama.pt")
    od = sb.OUT / "res_lama"
    od.mkdir(parents=True, exist_ok=True)
    times["lama"] = []
    for c, win, cm in cases:
        t = time.time()
        res = lama(win, cm)
        times["lama"].append(time.time() - t)
        out = win.copy()
        out[cm] = res[cm]
        Image.fromarray(out).save(od / f"{c['id']:02d}.png")
    del lama
    flux = flux_server()
    for name, cfg in CONFIGS.items():
        if only and name not in only:
            continue
        side, steps = cfg[:2]
        flux.ref_side = cfg[2] if len(cfg) > 2 else None
        od = sb.OUT / f"res_{name}"
        od.mkdir(parents=True, exist_ok=True)
        ts = []
        for c, win, cm in cases:
            flux.side, flux.steps = (side or min(768, max(cm.shape))), steps
            t = time.time()
            res = flux(win, cm).astype(np.float32)
            ts.append(time.time() - t)
            Image.fromarray(sb.postprocess(win, cm, res)).save(od / f"{c['id']:02d}.png")
        times[name] = ts
        print(f"{name}: {np.mean(ts[1:]):.2f} s/case (first {ts[0]:.1f} s)", flush=True)
        tf.write_text(json.dumps(times, indent=1))
    flux.close()


def score():
    import lpips
    import torch
    net = lpips.LPIPS(net="alex", verbose=False).cuda()
    meta = json.loads((sb.CASES / "cases.json").read_text())
    times = json.loads((sb.OUT / "times.json").read_text())
    names = [n for n in ["lama", *CONFIGS] if (sb.OUT / f"res_{n}").exists() and n in times]
    rows = []
    for c in meta:
        truth = np.asarray(Image.open(sb.CASES / f"{c['id']:02d}_truth.png").convert("RGB")).astype(np.float32)
        cm = np.asarray(Image.open(sb.CASES / f"{c['id']:02d}_mask.png")) > 127
        ys, xs = np.nonzero(cm)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        row = {"id": c["id"], "detail": c["detail"], "page": c["page"], "size": list(cm.shape[::-1])}
        for e in names:
            res = np.asarray(Image.open(sb.OUT / f"res_{e}" / f"{c['id']:02d}.png").convert("RGB")).astype(np.float32)
            mse = ((res[cm] - truth[cm]) ** 2).mean()
            row[f"psnr_{e}"] = float(10 * np.log10(255 ** 2 / max(float(mse), 1e-6)))
            t = lambda a: torch.from_numpy(a[y0:y1, x0:x1].transpose(2, 0, 1)[None] / 127.5 - 1).float().cuda()
            with torch.no_grad():
                row[f"lpips_{e}"] = float(net(t(res), t(truth)))
        rows.append(row)
    (sb.OUT / "flux_steps_scores.json").write_text(json.dumps(rows, indent=1))
    med = np.median([r["detail"] for r in rows])
    base = "s768_4" if "s768_4" in names else names[0]
    print(f"{len(rows)} cases, LPIPS lower is better; worse/better: cases more than 0.02 from {base}")
    print(f"{'':<10} {'all':>7} {'detailed':>9} {'smoother':>9} {'PSNR':>6} {'s/case':>7} {'worse':>6} {'better':>7}")
    for e in names:
        f = lambda sel: np.mean([r[f"lpips_{e}"] for r in sel])
        d = [r[f"lpips_{e}"] - r[f"lpips_{base}"] for r in rows]
        print(f"{e:<10} {f(rows):7.4f} {f([r for r in rows if r['detail'] >= med]):9.4f} "
              f"{f([r for r in rows if r['detail'] < med]):9.4f} {np.mean([r[f'psnr_{e}'] for r in rows]):6.2f} "
              f"{np.mean(times[e][1:]):7.2f} {sum(x > 0.02 for x in d):>6} {sum(x < -0.02 for x in d):>7}")


def real(specs, steps_list=(4, 3, 2)):
    """specs: JOB:STEM,STEM (a finished job's folder and its pages with text over artwork)."""
    import erase
    lama = erase.Lama(ROOT / "models/lama/anime-manga-big-lama.pt")
    flux = erase.FluxSdcpp()
    seg, holder, calls = {}, {}, {"n": 0, "s": 0.0}

    def glyph_check(img):
        if "f" not in seg:
            from detect import load_glyphseg
            seg["f"] = load_glyphseg()
        return seg["f"](Image.fromarray(img)) > 0

    def ocr_fn():
        if "f" not in holder:
            from ocr_engines import eng_hayai
            holder["f"] = eng_hayai()
        return holder["f"]

    def timed(rgb, mask):
        t = time.time()
        try:
            return flux(rgb, mask)
        finally:
            calls["n"] += 1
            calls["s"] += time.time() - t
    # the server's start and its first call (the weights load then, ~19 s) stay out of the timing: counted in, they
    # made the first step count look 0.6 s per call slower than it is
    flux.steps = 1
    flux(np.full((96, 96, 3), 200, np.uint8), np.pad(np.ones((32, 32), bool), 32))
    for steps in steps_list:
        flux.steps = steps
        calls.update(n=0, s=0.0)
        for spec in specs:
            job, stems = spec.rsplit(":", 1)
            job = Path(job).resolve()
            erase.OUT_ROOT, erase.DET, erase.PAGES = job, job / "detect", job / "pages"
            erase.OUT = ROOT / "out/flux_steps" / f"s{steps}" / job.name
            for stem in stems.split(","):
                print(steps, erase.erase_page(stem, lama, "flux", timed, glyph_check, ocr_fn, extras=False), flush=True)
        print(f"{steps} steps: {calls['n']} FLUX calls, {calls['s']:.1f} s, "
              f"{calls['s'] / max(1, calls['n']):.2f} s each", flush=True)
    flux.close()


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        run(set(rest[0].split(",")) if rest else None)
    elif cmd == "score":
        score()
    else:
        real(rest)
