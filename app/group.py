"""Group detected text boxes (the OCR crops) into text blocks: one block = one utterance to translate and letter.

Rules:
  * close aligned lines in the same balloon (a Koharu bubble mask, or else an ogkalu bubble box) form one block;
  * boxes outside any balloon merge only if they overlap, or are close (gap < 0.6 x char size) AND aligned
    (side by side columns or stacked lines) AND have a similar character size (titles stay apart from body);
  * a box in a balloon never merges with a box outside it, or with a box in another balloon, or with a box in
    the other lobe of a double balloon (ogkalu finds each lobe; a box spanning two lobes is a union and dropped);
  * crops listed in out/crops/<stem>/skip.json (art, signs, sound effects) and crops the OCR found no text in
    (ocr_route.not_text_crops) are left out.
Members are ordered for reading: vertical text right-to-left, horizontal text top-to-bottom.

Usage: .venv/bin/python -I group.py [stem ...]   -> prints groups, compares with sample_script.json groups
"""
import json
import os
import sys
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
DET = OUT_ROOT / "detect"
CROPS = OUT_ROOT / "crops"


def ink_runs(proj):
    """Intervals of ink at least four pixels wide in a row or column projection."""
    runs, start = [], None
    for i, v in enumerate(list(proj) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 4:
                runs.append((start, i))
            start = None
    return runs


def char_size(glyph_box):
    """Typical source character size inside a box (column width for vertical text, line height for horizontal)."""
    if glyph_box.sum() < 20:
        return None
    h, w = glyph_box.shape
    proj = glyph_box.any(0) if h > w * 1.15 else glyph_box.any(1)
    sizes = [b - a for a, b in ink_runs(proj)]
    if not sizes:
        return None
    big = max(sizes)
    return float(np.median([r for r in sizes if r >= 0.55 * big]))


def orientation(glyph_box):
    """True for vertical text. The axis with more ink runs normally crosses lines of text,
    but a detector can split a balloon into one line and a few more, with *letters* farther
    apart than the segmentation can bridge. Don't mistake those letters for entire lines."""
    def letters(along, across):
        if len(along) < 2 or not across:
            return False
        length = along[-1][1] - along[0][0]
        thick = across[-1][1] - across[0][0]
        widths = [b - a for a, b in along]
        if len(across) == 1:
            # One long strip. A row of tall, narrow columns must still count as vertical.
            return length >= 1.8 * thick and max(widths) >= 0.5 * thick
        if length < 1.15 * thick:
            return False
        # Several rows. CJK letters are roughly square, even with tight, regular spacing.
        heights = [b - a for a, b in across]
        char_gap = median(c - b for (_, b), (c, _) in zip(along, along[1:]))
        line_gaps = [c - b for (_, b), (c, _) in zip(across, across[1:])]
        # A tall stack of two-character rows can also be long and made of square runs.
        # If even the widest gap across is clearly smaller, the runs along this axis are lines.
        widest = max(line_gaps)
        if char_gap > max(1.5 * widest, widest + 2):
            return False
        if length >= 1.8 * thick and median(widths) >= 0.75 * median(heights):
            return True
        # For a shorter or irregular block, require clear whitespace between *all* rows,
        # at least twice the typical gap between neighbouring letters.
        return min(line_gaps) >= max(2 * char_gap, 0.1 * max(heights))

    h, w = glyph_box.shape
    if glyph_box.sum() >= 20:
        rx, ry = ink_runs(glyph_box.any(0)), ink_runs(glyph_box.any(1))
        if len(rx) > len(ry):
            return not letters(rx, ry)
        if len(ry) > len(rx):
            return letters(ry, rx)
    return h > w * 1.15


def read_masks(directory, stem, det):
    """Page glyphs and Koharu bubbles in detection order, shared by grouping and lettering."""
    glyph = np.asarray(Image.open(directory / f"{stem}.glyphs.png")) > 0
    with np.load(directory / f"{stem}.masks.npz") as npz:
        bubbles = [npz[x["mask_id"]].astype(bool) for x in det["koharu"] if x["cls"] == "bubble" and "mask_id" in x]
    return glyph, bubbles


def group_blocks(stem, *, masks=None):
    """The letterer already has this page's (glyph, balloon masks). Reuse them within that call only."""
    det = json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))
    boxes = json.loads((CROPS / stem / "boxes.json").read_text(encoding="utf-8"))
    from ocr_route import not_text_crops
    skip = not_text_crops(CROPS / stem)
    boxes = [b for b in boxes if b["file"] not in skip]
    glyph, kbub = read_masks(DET, stem, det) if masks is None else masks
    obub = [x["box"] for x in det["ogkalu"] if x["cls"] == "bubble"]

    height, width = glyph.shape
    info = []
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b["box"]]
        # A straddling detection can round its centre to width or height. Use the actual, visible
        # crop for mask lookups and alignment. A box entirely off the page has no readable pixels.
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        zone = None
        for k, m in enumerate(kbub):
            if m[cy, cx]:
                zone = ("k", k)
                break
        if zone is None:
            inside = [k for k, q in enumerate(obub) if q[0] <= cx <= q[2] and q[1] <= cy <= q[3]]
            if inside:
                k = min(inside, key=lambda k: (obub[k][2] - obub[k][0]) * (obub[k][3] - obub[k][1]))
                zone = ("o", k)
        # lobe: the smallest ogkalu balloon around the box. The Koharu mask often joins a double balloon (two
        # connected lobes, one sentence each) into one shape; ogkalu still finds each lobe as its own balloon
        inside = [k for k, q in enumerate(obub) if q[0] <= cx <= q[2] and q[1] <= cy <= q[3]]
        lobe = min(inside, key=lambda k: (obub[k][2] - obub[k][0]) * (obub[k][3] - obub[k][1])) if inside else None
        cs = char_size(glyph[y0:y1, x0:x1]) or 0.6 * min(x1 - x0, y1 - y0)
        info.append({"file": b["file"], "box": [x0, y0, x1, y1], "zone": zone, "lobe": lobe, "char": cs,
                     "cx": cx, "cy": cy, "vertical": orientation(glyph[y0:y1, x0:x1])})

    def overlap_area(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    def area(a):
        return (a[2] - a[0]) * (a[3] - a[1])

    def same_balloon(qa, qb):
        """Two ogkalu boxes describe one balloon: one lies inside the other and they are of similar size (a
        duplicate detection). A small box inside a much bigger one is a different balloon: the big box is a
        detection spanning several balloons."""
        small = min(area(qa), area(qb))
        return overlap_area(qa, qb) >= 0.85 * small and small >= 0.5 * max(area(qa), area(qb))

    def inside(c, q):
        return q[0] <= c[0] <= q[2] and q[1] <= c[1] <= q[3]

    def apart(a, b):
        """The two boxes sit in different balloons or in different lobes of a double balloon, by ogkalu's
        balloon boxes: different boxes that are not duplicates of one balloon, and not both boxes holding both
        centres."""
        if a["lobe"] is None or b["lobe"] is None or a["lobe"] == b["lobe"]:
            return False
        qa, qb = obub[a["lobe"]], obub[b["lobe"]]
        if same_balloon(qa, qb):
            return False
        ca, cb = (a["cx"], a["cy"]), (b["cx"], b["cy"])
        return not (inside(ca, qb) and inside(cb, qa))

    def different_places(p, q):
        """Text in two different balloons (Koharu masks, or ogkalu boxes that are not duplicates) or lobes."""
        if p["zone"] is not None and q["zone"] is not None and p["zone"] != q["zone"]:
            if not (p["zone"][0] == q["zone"][0] == "o" and same_balloon(obub[p["zone"][1]], obub[q["zone"][1]])):
                return True
        return apart(p, q)

    # a detector box spanning the texts of two balloons or lobes is a union of them, not a block of its own: drop
    # it, but only if its parts hold all of its text (a line that only the big box caught must not vanish)
    union_boxes = set()
    for i, a in enumerate(info):
        parts = [b for j, b in enumerate(info) if j != i and area(b["box"]) < 0.95 * area(a["box"])
                 and overlap_area(a["box"], b["box"]) >= 0.85 * area(b["box"])]
        if not any(different_places(p, q) for p in parts for q in parts):
            continue
        x0, y0, x1, y1 = a["box"]
        g = glyph[y0:y1, x0:x1]
        cover = np.zeros_like(g)
        for q in parts:
            cover[max(0, q["box"][1] - y0):max(0, q["box"][3] - y0), max(0, q["box"][0] - x0):max(0, q["box"][2] - x0)] = True
        if (g & ~cover).sum() <= 0.05 * max(1, g.sum()):
            union_boxes.add(i)
    info = [it for i, it in enumerate(info) if i not in union_boxes]

    parent = list(range(len(info)))
    in_lobes = [[it] if it["lobe"] is not None else [] for it in info]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        i, j = find(i), find(j)
        if i == j:
            return
        # Check the whole groups: a line with no lobe could otherwise bridge two separate
        # utterances. As for a direct pair, substantial overlap can still be a duplicate box.
        for p in in_lobes[i]:
            for q in in_lobes[j]:
                a, b = p["box"], q["box"]
                if apart(p, q) and overlap_area(a, b) <= 0.25 * min(area(a), area(b)):
                    return
        parent[i] = j
        in_lobes[j].extend(in_lobes[i])
        in_lobes[i].clear()

    for i in range(len(info)):
        for j in range(i + 1, len(info)):
            a, b = info[i], info[j]
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a["box"], b["box"]
            gx = max(0, max(ax0, bx0) - min(ax1, bx1))
            gy = max(0, max(ay0, by0) - min(ay1, by1))
            ox = min(ax1, bx1) - max(ax0, bx0)  # overlap lengths (negative = gap)
            oy = min(ay1, by1) - max(ay0, by0)
            c = min(a["char"], b["char"])
            ov = max(0, ox) * max(0, oy)
            amin = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
            if a["zone"] is not None or b["zone"] is not None:
                # same balloon: one utterance split by the detector is adjacent; parts of a double balloon
                # (two lines of dialogue in connected lobes) are further apart
                if a["zone"] == b["zone"]:
                    if a["vertical"] and b["vertical"]:  # columns of one utterance sit side by side
                        aligned = oy >= 0.5 * min(ay1 - ay0, by1 - by0)
                    elif not a["vertical"] and not b["vertical"]:  # lines of one utterance are stacked
                        aligned = ox >= 0.5 * min(ax1 - ax0, bx1 - bx0)
                    else:
                        aligned = False
                    if ov > 0.25 * amin or (aligned and max(gx, gy) < 1.2 * c):
                        union(i, j)
                continue
            similar = min(a["char"], b["char"]) >= 0.7 * max(a["char"], b["char"])
            if ov > 0.25 * amin:
                union(i, j)  # real overlap (a box inside a bigger one always joins it)
                continue
            if not similar:
                continue
            # continuation follows the writing direction: vertical text continues sideways (the next column),
            # horizontal text downwards (the next line). A block stacked under vertical text is a new tier.
            vert = a["vertical"] and b["vertical"]
            horiz = not a["vertical"] and not b["vertical"]
            side = gx < 0.6 * c and oy >= 0.3 * min(ay1 - ay0, by1 - by0)
            stack = gy < 0.6 * c and ox >= 0.3 * min(ax1 - ax0, bx1 - bx0)
            if (vert and side and gy == 0) or (horiz and stack and gx == 0):
                union(i, j)

    groups = {}
    for i, it in enumerate(info):
        groups.setdefault(find(i), []).append(it)
    out = []
    for members in groups.values():
        vert = sum(m["vertical"] for m in members) * 2 >= len(members)
        members.sort(key=(lambda m: (-m["box"][2], m["box"][1])) if vert else (lambda m: (m["box"][1], m["box"][0])))
        xs0, ys0, xs1, ys1 = zip(*[m["box"] for m in members])
        out.append({"files": [m["file"] for m in members], "box": [min(xs0), min(ys0), max(xs1), max(ys1)],
                    "zone": members[0]["zone"], "vertical": vert})
    # page reading order (manga: rows top to bottom, right to left inside a row)
    out.sort(key=lambda g: (round(g["box"][1] / 150), -g["box"][2]))
    # Two lobes of one connected balloon can land in the same page row at a smaller
    # resolution. A wider lower line mustn't jump ahead of the line directly above it.
    # Only cross adjacent blocks of that mask; keep the page order for other balloons.
    for i, g in enumerate(out):
        if g["zone"] is None or g["zone"][0] != "k":
            continue
        left, _, right, bottom = g["box"]
        j = i
        while j and out[j - 1]["zone"] == g["zone"]:
            x, y, r, _ = out[j - 1]["box"]
            if bottom > y or min(r, right) - max(x, left) < 0.5 * min(r - x, right - left):
                break
            out[j - 1], out[j] = g, out[j - 1]
            j -= 1
    return out


def main(stems):
    script = json.loads((ROOT / "sample_script.json").read_text(encoding="utf-8"))
    total_bad = 0
    for stem in stems or [k for k in script if not k.startswith("_") and "@" not in k]:
        groups = group_blocks(stem)
        auto = {frozenset(g["files"]) for g in groups}
        hand = {frozenset(b["files"]) for b in script[stem]["blocks"]} if stem in script else set()
        missing = [sorted(h) for h in hand - auto]
        extra = [sorted(a) for a in auto - hand]
        total_bad += len(missing)
        print(f"{stem:<22} {len(groups):>2} blocks  hand {len(hand):>2}  "
              + ("matches hand grouping" if not missing else f"DIFF hand-only {missing} auto-only {extra}"))
    print("pages with differences:", total_bad)


if __name__ == "__main__":
    main(sys.argv[1:])
