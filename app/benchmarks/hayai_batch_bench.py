"""Hayai one crop at a time (as the pipeline reads) against several crops per call: are the readings the same,
and how much time does it save? On the crops of finished jobs.

  .venv/bin/python -I benchmarks/hayai_batch_bench.py JOB [JOB ...]     -> out/hayai_batch_fp32.json and a table
  HAYAI_HALF=1: the model's own precision on the GPU (fp16) instead of the pipeline's float32, to
  out/hayai_batch_fp16.json; with both files there, the one-crop-per-call readings are compared too.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and modules
sys.path.insert(0, str(ROOT))
from ocr_engines import eng_hayai  # noqa: E402


def main(jobs):
    pages = []  # (job, stem, [crop images])
    for job in map(Path, jobs):
        for d in sorted((job / "crops").iterdir()):
            files = [b["file"] for b in json.loads((d / "boxes.json").read_text())]
            pages.append((job.name, d.name, [Image.open(d / f).convert("RGB") for f in files]))
    crops = [im for _, _, ims in pages for im in ims]
    per = [len(p[2]) for p in pages]
    print(f"{len(pages)} pages, {len(crops)} crops, {min(per)}-{max(per)} per page")
    half = bool(os.environ.get("HAYAI_HALF"))
    hay = eng_hayai(half=half)
    hay(crops[0])  # the first call builds the engine

    def timed(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        out = fn()
        torch.cuda.synchronize()
        return out, time.time() - t, torch.cuda.max_memory_allocated() / 2**30

    def by(n):  # every page's crops, n per call (0: the whole page in one call), pages never mixed
        out = []
        for _, _, ims in pages:
            step = n or len(ims)
            for i in range(0, len(ims), step):
                out += hay.batch(ims[i:i + step])
        return out
    def across(n, ims=crops):  # the pipeline's limit and beyond: n crops per call whatever their page
        return [r for i in range(0, len(ims), n) for r in hay.batch(ims[i:i + n])]
    single, t1, m1 = timed(lambda: [hay(im) for im in crops])
    again, t1b, _ = timed(lambda: [hay(im) for im in crops])
    rows = [{"per call": 1, "s": round(t1, 2), "vram_gb": round(m1, 2), "different": 0},
            {"per call": "1 (again)", "s": round(t1b, 2), "vram_gb": round(m1, 2),
             "different": sum(a != b for a, b in zip(single, again))}]
    diffs = {}
    for n in (2, 4, 8, 16, 32, 0):
        out, t, m = timed(lambda: by(n))
        bad = [(i, single[i], out[i]) for i in range(len(crops)) if single[i] != out[i]]
        rows.append({"per call": n or "page", "s": round(t, 2), "vram_gb": round(m, 2), "different": len(bad)})
        diffs[str(n or "page")] = bad
    for n in (32, 64):  # no test page has 32 crops: full calls of the pipeline's BATCH, across pages
        out, t, m = timed(lambda: across(n))
        bad = [(i, single[i], out[i]) for i in range(len(crops)) if single[i] != out[i]]
        rows.append({"per call": f"{n}, any page", "s": round(t, 2), "vram_gb": round(m, 2), "different": len(bad)})
        diffs[f"{n} any page"] = bad
    big = sorted(range(len(crops)), key=lambda i: -crops[i].width * crops[i].height)[:32]
    out, t, m = timed(lambda: across(32, [crops[i] for i in big]))
    bad = [(i, single[i], o) for i, o in zip(big, out) if single[i] != o]
    print(f"the 32 largest crops in one call: {m:.2f} GB, {len(bad)} readings differ, {t:.2f} s "
          f"(crops up to {crops[big[0]].width}x{crops[big[0]].height} px)")
    diffs["32 largest"] = bad
    print(f"{'crops per call':>15} {'seconds':>8} {'ms/crop':>8} {'speed-up':>9} {'VRAM GB':>8} "
          f"{'readings that differ':>21}")
    for r in rows:
        print(f"{str(r['per call']):>15} {r['s']:>8.2f} {1000 * r['s'] / len(crops):>8.1f} {t1 / r['s']:>8.2f}x "
              f"{r['vram_gb']:>8.2f} {r['different']:>21}")
    for n, bad in diffs.items():
        for i, a, b in bad:
            print(f"  {n} per call, crop {i}: {a!r} -> {b!r}")
    mine, other = ("fp16", "fp32") if half else ("fp32", "fp16")
    (ROOT / "out" / f"hayai_batch_{mine}.json").write_text(json.dumps(
        {"crops": len(crops), "rows": rows, "diffs": diffs, "single": single}, ensure_ascii=False, indent=1))
    ref = ROOT / "out" / f"hayai_batch_{other}.json"
    if ref.exists() and len(json.loads(ref.read_text()).get("single", [])) == len(crops):
        base = json.loads(ref.read_text())["single"]
        bad = [(i, base[i], single[i]) for i in range(len(crops)) if base[i] != single[i]]
        print(f"{mine} against {other}, one crop per call: {len(bad)} of {len(crops)} readings differ")
        for i, a, b in bad:
            print(f"  crop {i}: {a!r} -> {b!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
