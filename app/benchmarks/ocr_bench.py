"""OCR bake-off on hand-checked crops.

Usage: .venv/bin/python -I benchmarks/ocr_bench.py <engine> [<engine> ...]
Writes benchmarks/results/ocr_<engine>.json and prints a per-crop table plus CER.
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent  # the truth files and results/
ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
sys.path.insert(0, str(ROOT))
from ocr_engines import ENGINES  # noqa: E402

CROPS = ROOT.parent / "samples" / "demo" / "ocr-crops"
RESULTS = HERE / "results"


def norm(s: str) -> str:
    """Compare text, not typography: NFKC, no whitespace, unify ellipses/tildes."""
    s = unicodedata.normalize("NFKC", s)
    for a in ("...", "‥", "︙", "︰", "⋯", ":"):  # vertical ellipsis often read as ':' or '...'
        s = s.replace(a, "…")
    for a in ("~", "～", "∼", "〰"):
        s = s.replace(a, "〜")
    s = s.replace("〝", "\"").replace("〟", "\"").replace("“", "\"").replace("”", "\"")
    s = re.sub(r"ー+", "ー", s)  # length of a stretched long-vowel mark is stylistic, not meaning
    s = re.sub(r"[—―─－‐-]+", "—", s)  # dashes: any kind, any length
    s = re.sub(r"[.・･·‧]{2,}", "…", s)  # dot runs are an ellipsis
    s = re.sub(r"…+", "…", s)
    return "".join(s.split())


# ---------------------------------------------------------------- runner
def run(name: str):
    truth = {k: v for k, v in json.loads((HERE / "ocr_truth.json").read_text()).items() if not k.startswith("_")}
    t0 = time.time()
    ocr = ENGINES[name]()
    load_s = time.time() - t0
    rows, errs, chars = [], 0, 0
    t1 = time.time()
    for fname, gt in truth.items():
        im = Image.open(CROPS / fname).convert("RGB")
        out = ocr(im)
        d = Levenshtein.distance(norm(out), norm(gt))
        errs += d
        chars += len(norm(gt))
        rows.append({"file": fname, "truth": gt, "out": out, "edits": d})
    run_s = time.time() - t1
    exact = sum(r["edits"] == 0 for r in rows)
    summary = {"engine": name, "cer": errs / chars, "exact": exact, "n": len(rows),
               "load_s": round(load_s, 1), "sec_per_crop": round(run_s / len(rows), 3)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"ocr_{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(f"\n== {name}: CER {summary['cer']:.2%}  exact {exact}/{len(rows)}  "
          f"{summary['sec_per_crop']}s/crop (load {summary['load_s']}s)")
    for r in rows:
        mark = "OK " if r["edits"] == 0 else f"x{r['edits']:<2}"
        print(f"  {mark} {r['file']:<17} {r['out']}" + ("" if r["edits"] == 0 else f"   [truth: {r['truth']}]"))
    return summary


PAGE_CROPS = ROOT / "out" / "crops"
JA_ONLY = {"manga-ocr", "cpt-flex", "nar-small", "charspot"}


def run_pages(name: str):
    """Same scoring on crops cut from full pages (page_truth.json); JA-only engines skip KO/ZH pages."""
    pages = {k: v for k, v in json.loads((HERE / "page_truth.json").read_text()).items() if not k.startswith("_")}
    ocr = ENGINES[name]()
    rows = []
    t1 = time.time()
    for stem, spec in pages.items():
        if name in JA_ONLY and spec["lang"] != "ja":
            continue
        for fname, gt in spec["crops"].items():
            out = ocr(Image.open(PAGE_CROPS / stem / fname).convert("RGB"))
            rows.append({"file": f"{stem}/{fname}", "lang": spec["lang"], "truth": gt, "out": out,
                         "edits": Levenshtein.distance(norm(out), norm(gt))})
    n = len(rows)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"pages_{name}.json").write_text(json.dumps({"engine": name, "rows": rows,
                                                            "sec_per_crop": round((time.time() - t1) / n, 3)},
                                                           ensure_ascii=False, indent=1))
    print(f"\n== {name} ({(time.time() - t1) / n:.2f}s/crop)")
    for lang in ("ja", "zh", "ko"):
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        chars = sum(len(norm(r["truth"])) for r in rs)
        print(f"  {lang}: CER {sum(r['edits'] for r in rs) / chars:.2%}  exact {sum(r['edits'] == 0 for r in rs)}/{len(rs)}")
    for r in rows:
        if r["edits"]:
            print(f"   x{r['edits']:<2} {r['file']:<28} {r['out']!r}   [truth: {r['truth']}]")


if __name__ == "__main__":
    if sys.argv[1] == "--pages":
        for n in sys.argv[2:]:
            run_pages(n)
    else:
        for n in sys.argv[1:]:
            run(n)
