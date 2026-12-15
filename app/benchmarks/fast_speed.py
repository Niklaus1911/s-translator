"""CPU-only A/B against a trusted baseline checkout, alternating ABBA in fresh processes.
From app/: .venv/bin/python -I benchmarks/fast_speed.py /path/to/old/app [repeats]
Measures unpack() on the eight bundled pages, and the ownership kernel on a synthetic ten-box page
of the same size. No model, network or GPU; neither timing is whole-chapter throughput.
"""
import hashlib
import json
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def previous(shape, boxes):
    # The inlined loop in letter_page at 4bb41ce, before it was a function.
    import cv2
    import numpy as np
    owner = None
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        mask = np.ones(shape, np.uint8)
        mask[y0:y1, x0:x1] = 0
        d = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        if owner is None:
            owner, best = np.zeros(shape, np.int64), d
        else:
            closer = d < best
            owner[closer] = i
            best = np.where(closer, d, best)
    return owner


def run(app, chapter):
    sys.path.insert(0, app)
    import cv2
    import letter
    import pipeline
    cv2.setNumThreads(1)  # as in a lettering worker
    own = getattr(letter, 'block_owners', previous)
    rng = random.Random(919)
    boxes = []
    for _ in range(10):
        x, y = rng.randrange(2200), rng.randrange(3200)
        boxes.append([x, y, x + rng.randint(50, 250), y + rng.randint(50, 250)])
    t = time.perf_counter()
    owner = own((3503, 2481), boxes)
    ms = 1000 * (time.perf_counter() - t)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux KiB -> MiB
    h = hashlib.sha256(owner.astype('int64', copy=False))
    with tempfile.TemporaryDirectory(dir=ROOT / 'out') as tmp:
        folder = Path(tmp) / 'pages'
        t = time.perf_counter()
        pages, other = pipeline.unpack([chapter], folder)
        unpack = 1000 * (time.perf_counter() - t)
        h.update(json.dumps(pages).encode())
        assert len(pages) == 8 and other == [('ComicInfo.xml', b'<ComicInfo/>')]
        for p in pages:
            h.update((folder / p['file']).read_bytes())
    print(json.dumps([h.hexdigest(), ms, peak, unpack]))


def main(base, repeats):
    samples = ROOT.parent / 'samples'
    with tempfile.TemporaryDirectory(dir=ROOT / 'out') as tmp:
        chapter = Path(tmp) / 'chapter.cbz'
        with zipfile.ZipFile(chapter, 'w') as z:
            for folder in ('color', 'zh'):
                for p in sorted((samples / folder / 'pages').glob('pc_*.jpg')):
                    z.write(p, p.name)
            z.writestr('ComicInfo.xml', b'<ComicInfo/>')
        rows = [[], []]
        hashes = set()
        for i in [0, 1, 1, 0] * repeats:
            cmd = [sys.executable, '-I', __file__, '--run', str((base, ROOT)[i]), str(chapter)]
            digest, *sample = json.loads(subprocess.check_output(cmd))
            hashes.add(digest)
            rows[i].append(sample)
            print(('base', 'head')[i], *(round(v, 2) for v in sample), flush=True)
        assert len(hashes) == 1, 'owner or unpacked pages changed'
        print('identical:', hashes.pop())
        print('medians: owner ms, process peak MiB through ownership, unpack ms')
        for label, series in zip(('base', 'head'), rows):
            print(label, *(round(statistics.median(col), 2) for col in zip(*series)))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--run']:
        run(*sys.argv[2:])
    elif len(sys.argv) in (2, 3):
        main(Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) == 3 else 1)
    else:
        sys.exit(__doc__)
