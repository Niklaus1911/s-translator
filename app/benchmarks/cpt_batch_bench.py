"""Compare CPT-flex one-crop calls with page-sized batches.

Usage from app/:
  .venv/bin/python -I benchmarks/cpt_batch_bench.py out/job-fast [out/job-ja]

The benchmark uses existing job crop folders. It prints timing, peak VRAM,
and the number of readings that differ from the one-crop baseline. Results
are written under out/, which is git-ignored because jobs may contain private
pages.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ocr_engines import eng_cpt_flex  # noqa: E402


def pages(jobs):
    out = []
    for job in jobs:
        root = Path(job) / "crops"
        for page in sorted(root.iterdir()):
            boxes = page / "boxes.json"
            if not boxes.exists():
                continue
            entries = json.loads(boxes.read_text(encoding="utf-8"))
            routed = page / "ocr_routed.json"
            if routed.exists():
                # A finished route records which crops production sends through
                # CPT-flex. Keep mixed Latin/CJK lines read by Hayai out of this
                # engine-specific benchmark, while retaining CPT empty-result
                # fallbacks because CPT was still called for those crops.
                engines = json.loads(routed.read_text(encoding="utf-8"))
                entries = [entry for entry in entries
                           if engines.get(entry["file"], {}).get("engine") in ("cpt-flex", "hayai (cpt-flex empty)")]
            images = [Image.open(page / entry["file"]).convert("RGB") for entry in entries]
            if images:
                out.append((str(job), page.name, images))
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run(ocr, page_list, batch_size=None):
    readings = []
    if torch.cuda.is_available():
        # Release reservations from the previous row so the VRAM figures are
        # per-run measurements rather than allocator history.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    for _, _, images in page_list:
        if batch_size is None:
            readings.extend(ocr(image) for image in images)
        else:
            for i in range(0, len(images), batch_size):
                readings.extend(ocr.batch(images[i:i + batch_size]))
    sync()
    peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
    return readings, time.perf_counter() - t0, peak


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    page_list = pages(argv)
    if not page_list:
        raise SystemExit("no crop pages found")
    n = sum(len(images) for _, _, images in page_list)
    print(f"{len(page_list)} pages, {n} crops, "
          f"{min(len(images) for _, _, images in page_list)}-{max(len(images) for _, _, images in page_list)} per page")
    ocr = eng_cpt_flex()
    ocr(page_list[0][2][0])  # warm-up model and kernels
    baseline, single_s, single_peak = run(ocr, page_list)
    if len(baseline) != n:
        raise RuntimeError(f"single-crop baseline returned {len(baseline)} readings for {n} crops")
    rows = [{"mode": "single", "seconds": single_s, "peak_vram_gb": single_peak, "different": 0}]
    for size in (2, 4, 8, 16, 32):
        readings, elapsed, peak = run(ocr, page_list, size)
        if len(readings) != n:
            raise RuntimeError(f"batch size {size} returned {len(readings)} readings for {n} crops")
        different = sum(a != b for a, b in zip(baseline, readings))
        rows.append({"mode": size, "seconds": elapsed, "peak_vram_gb": peak, "different": different})
    print(f"{'mode':>8} {'seconds':>9} {'ms/crop':>9} {'speed-up':>9} {'peak VRAM':>10} {'different':>10}")
    for row in rows:
        print(f"{str(row['mode']):>8} {row['seconds']:>9.2f} {1000 * row['seconds'] / n:>9.1f} "
              f"{single_s / row['seconds']:>8.2f}x {row['peak_vram_gb']:>9.2f} GB {row['different']:>10}")
    result = {"pages": len(page_list), "crops": n, "rows": rows,
              "page_sizes": [len(images) for _, _, images in page_list]}
    out = ROOT / "out" / "cpt_batch_bench.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
