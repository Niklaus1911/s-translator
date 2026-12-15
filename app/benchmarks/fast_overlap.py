"""Time only CPU erasure with deterministic stand-ins on synthetic art (no inference).
Use two trusted app directories differing only in erase.py's overlap check. See results/fast_cpu_replay.md.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
import cv2
import numpy as np


def load(app, name):
    spec = importlib.util.spec_from_file_location(name, app.resolve() / "erase.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(w, h, n, duplicates):
    rgb = np.random.default_rng(4201).integers(65, 195, (h, w, 3), dtype=np.uint8)
    glyph = np.zeros((h, w), bool)
    regions = []
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    for i in range(n):
        x = int((i % cols + .5) * w / cols) - 12
        y = int((i // cols + .5) * h / rows) - 15
        for dx in (0, 10, 19):
            glyph[y:y + 30, x + dx:x + dx + 5] = True
        glyph[y + 6:y + 10, x:x + 24] = True
        regions.append({"box_i": [x, y, x + 24, y + 30]})
        if i < duplicates:
            regions.append({"box_i": [x - 3, y - 3, x + 27, y + 34]})
    rgb[glyph] = 0
    rgb.flags.writeable = glyph.flags.writeable = False
    return rgb, regions, glyph


def run(mod, case, n):
    calls = []

    def lama(a, m):
        assert a.dtype == np.uint8 and m.dtype == bool and a.shape[:2] == m.shape
        calls.append((a.shape, a.strides, m.strides, a.copy(), m.copy()))
        return np.bitwise_xor(a, 157)

    start, cpu = time.perf_counter(), time.process_time()
    with contextlib.redirect_stdout(sys.stderr):
        image, mask, log = mod.ours(*case, [], lama)
    cpu, wall = time.process_time() - cpu, time.perf_counter() - start
    assert len(calls) == n and all(r["method"] == "lama" for r in log)

    def sha(a):
        return hashlib.sha256(a.tobytes()).hexdigest()

    inputs = [("lama", shape, sa, sm, sha(a), sha(m)) for shape, sa, sm, a, m in calls]
    digest = hashlib.sha256(json.dumps([inputs, sha(image), sha(mask), log]).encode()).hexdigest()
    return f"{wall:.9f}", f"{cpu:.9f}", digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    modules = {"A": load(args.before, "before"), "B": load(args.after, "after")}
    for mod in modules.values():
        run(mod, sample(400, 320, 2, 0), 2)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("width,height,regions,duplicates,run,arm,elapsed_s,cpu_s,output_sha256".split(","))
    for dims in [(1600, 2400, 1, 0), (1600, 2400, 4, 0), (1600, 2400, 12, 3), (2481, 3503, 16, 4)]:
        case = sample(*dims)
        expected = None
        for i, arm in enumerate("ABBA" * 3, 1):
            wall, cpu, digest = run(modules[arm], case, dims[2])
            expected = expected or digest
            if digest != expected:
                raise ValueError(f"mask, calls, image or logs changed: {dims}, {arm}, trial {i}")
            out.writerow([*dims, i, arm, wall, cpu, digest])
            sys.stdout.flush()
