"""Stress-test grouping with real detector masks and deliberately split dialogue, not OCR accuracy.

From app/ in bash after setup, use a fresh output directory for the eight Pepper&Carrot pages (David Revoy,
CC BY 4.0; see samples/{zh,color}/LICENSE.txt). Only detect.py needs the models.

  export BENCH_OUT=out/group-check
  .venv/bin/python -I detect.py ../samples/{zh,color}/pages/*.jpg
  PAGES_DIR=../samples/zh/pages .venv/bin/python -I make_crops.py pc_e06p0{1,2,3,4}
  PAGES_DIR=../samples/color/pages .venv/bin/python -I make_crops.py pc_e31p02 pc_e37p0{1,2,3}
  git show 4bb41ce:app/group.py > out/group-before.py
  .venv/bin/python -I benchmarks/group_split.py --before out/group-before.py "$BENCH_OUT"

Optional: include four demos. Keep the downloaded pages and outputs out of git; use the same BENCH_OUT.
  .venv/bin/python -I benchmarks/fetch_demo.py
  .venv/bin/python -I detect.py ../samples/demo/full/{ja_color_vertical.png,ja_bw_starry.png,ko_manhwa.jpg,zh_color.jpg}
  .venv/bin/python -I make_crops.py ja_color_vertical ja_bw_starry ko_manhwa zh_color
  .venv/bin/python -I benchmarks/group_split.py --before out/group-before.py "$BENCH_OUT"

Unset BENCH_OUT afterwards. Detector revisions can renumber the crops: check the IDs against sample_script.json before comparing counts.
"""
import argparse
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402


def split(glyph, box, vertical):
    """Tight rows (columns for Japanese), ignoring stray dots. Only use similarly sized lines."""
    x, y, r, b = [max(0, round(v)) for v in box]
    mask = glyph[y:b, x:r]
    if vertical:
        mask = mask.T
    edges = np.diff(np.r_[0, mask.any(1), 0])
    rows = [(int(i), int(j)) for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if j - i >= 4]
    heights = [j - i for i, j in rows]
    if len(rows) < 2 or min(heights) < 0.6 * max(heights):
        return []
    boxes = []
    for i, j in rows:
        xs = np.flatnonzero(mask[i:j].any(0))
        left, right = int(xs[0]), int(xs[-1]) + 1
        boxes.append([x + i, y + left, x + j, y + right] if vertical else [x + left, y + i, x + right, y + j])
    return boxes[::-1] if vertical else boxes


def envelope(boxes):
    x, y, r, b = zip(*boxes)
    return [min(x), min(y), max(r), max(b)]


def bench(job, old, counts):
    script = json.loads((ROOT / "sample_script.json").read_text())
    pages = [stem for stem in script if stem.startswith("pc_e") and "@" not in stem]
    for stem in sorted(pages + ["ja_color_vertical", "ja_bw_starry", "ko_manhwa", "zh_color"]):
        src = job / "crops" / stem / "boxes.json"
        if not src.is_file():
            continue
        rows = json.loads(src.read_text())
        vertical = stem in ("ja_color_vertical", "ja_bw_starry")
        if stem in script:
            candidates = {b["files"][0] for b in script[stem]["blocks"] if len(b["files"]) == 1}
        else:  # every crop on ja_bw_starry and zh_color is a single block
            candidates = {b["file"] for b in rows}
        if stem == "ja_color_vertical":
            candidates.discard("21.png")  # horizontal footer
        with Image.open(job / "detect" / f"{stem}.glyphs.png") as im:
            glyph = np.asarray(im) > 0
        parts = {b["file"]: split(glyph, b["box"], vertical) for b in rows if b["file"] in candidates}
        with tempfile.TemporaryDirectory() as tmp, patch.object(group, "CROPS", Path(tmp)), \
                patch.object(group, "DET", job / "detect"):
            old.DET, old.CROPS = group.DET, group.CROPS
            d = group.CROPS / stem
            d.mkdir()

            def compare(crops):
                # Native includes every detector box; no OCR or manual skip lists. Never overwrite the job.
                (d / "boxes.json").write_text(json.dumps(crops))
                return [[g["files"] for g in m.group_blocks(stem)] for m in (old, group)]

            a, b = compare(rows)
            counts.update(pages=1, crops=len(rows), groups=len(a), changed=int(a != b))
            if a != b:
                print(stem, "native groups changed:", a, "->", b)
            for mode in ("full", "first", "last"):
                pieces, expected = [], {}
                for row in rows:
                    name = row["file"]
                    lines = parts.get(name)
                    if not lines or (mode != "full" and len(lines) < 3):
                        pieces.append(row)  # real neighbours remain in place
                        continue
                    if mode != "full":
                        k = 1 if mode == "first" else len(lines) - 1
                        lines = [envelope(lines[:k]), envelope(lines[k:])]
                    names = [f"{name}:{i}" for i in range(len(lines))]
                    expected[name] = names
                    pieces.extend({"file": f, "box": box} for f, box in zip(names, lines))
                if not expected:
                    continue
                a, b = compare(pieces[::-1])  # wrong order on purpose
                kind = "full" if mode == "full" else "partial"
                for name, files in expected.items():
                    counts[kind] += 1
                    counts[kind + "_before"] += int(files in a)
                    counts[kind + "_after"] += int(files in b)
                    counts[kind + "_boxes"] += len(files)
                    if files not in b:
                        print(stem, name, mode, "not recovered; matched before?", files in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="directory with detect/ and crops/")
    parser.add_argument("--before", type=Path, required=True, help="base revision's group.py")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("group_before", args.before)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    counts = Counter()
    bench(args.job, old, counts)
    if not counts["full"]:
        raise SystemExit("No splittable sample boxes. Use the job with detect/ and crops/.")
    print("Native: {pages} pages, {crops} crops, {groups} base groups, {changed} pages with changed "
          "membership or reading order".format_map(counts))
    for k in ("full", "partial"):
        n = counts[k]
        print(f"{k}: {counts[k + '_boxes']} pieces, exact groups in order "
              f"{counts[k + '_before']}/{n} -> {counts[k + '_after']}/{n}")


if __name__ == "__main__":
    main()
