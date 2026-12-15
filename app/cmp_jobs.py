"""Compare two stage-output folders (the stage scripts' layout: detect/ crops/ erase/ letter/) file by file.
Usage: cmp_jobs.py A B stem [stem ...] [--a-letter DIR]   (B's lettered pages may be in B/final/<stem>.png;
--a-letter: A's lettering is in DIR instead of A/letter)"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
args = sys.argv[1:]
AL = None
if "--a-letter" in args:
    i = args.index("--a-letter"); AL = Path(args[i + 1]); del args[i:i + 2]
A, B, stems = Path(args[0]), Path(args[1]), args[2:]
AL = AL or A / "letter"
bad = 0
def img(p): return np.asarray(Image.open(p))
def same(kind, pa, pb):
    global bad
    if not pa.exists() or not pb.exists():
        print(f"  MISSING {kind}: {pa if not pa.exists() else pb}"); bad += 1; return
    if pa.suffix == ".json":
        ok = json.loads(pa.read_text(encoding="utf-8")) == json.loads(pb.read_text(encoding="utf-8"))
        msg = ""
    elif pa.suffix == ".npz":
        x, y = np.load(pa), np.load(pb)
        ok = sorted(x.files) == sorted(y.files) and all((x[k] == y[k]).all() for k in x.files)
        msg = ""
    else:
        x, y = img(pa), img(pb)
        ok = x.shape == y.shape and (x == y).all()
        msg = "" if ok or x.shape != y.shape else f" ({(np.abs(x.astype(int) - y.astype(int)).reshape(x.shape[0], x.shape[1], -1).max(-1) > 0).sum()} px, max {np.abs(x.astype(int) - y.astype(int)).max()})"
    if not ok:
        print(f"  DIFF {kind}{msg}"); bad += 1
for s in stems:
    print(s)
    same("detect json", A / f"detect/{s}.json", B / f"detect/{s}.json")
    same("glyphs", A / f"detect/{s}.glyphs.png", B / f"detect/{s}.glyphs.png")
    same("masks", A / f"detect/{s}.masks.npz", B / f"detect/{s}.masks.npz")
    same("boxes", A / f"crops/{s}/boxes.json", B / f"crops/{s}/boxes.json")
    same("ocr", A / f"crops/{s}/ocr_routed.json", B / f"crops/{s}/ocr_routed.json")
    same("erased page", A / f"erase/{s}.ours.png", B / f"erase/{s}.ours.png")
    same("erase log", A / f"erase/{s}.regions.json", B / f"erase/{s}.regions.json")
    lb = B / f"final/{s}.png" if (B / "final").exists() else B / f"letter/{s}.png"
    if AL.exists() or (A / "final").exists():
        la = A / f"final/{s}.png" if (A / "final" / f"{s}.png").exists() else AL / f"{s}.png"
        same("lettered page", la, lb)
        lay = AL / f"{s}.layout.json"
        same("layout", lay if lay.exists() else A / f"letter/{s}.layout.json", B / f"letter/{s}.layout.json")
print("all identical" if not bad else f"{bad} differences")
