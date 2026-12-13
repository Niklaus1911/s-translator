import json, sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # noqa: imports ko_ocr_test
from ko_ocr_test import GT, HERE


def norm(t, spaces=False):
    t = t.replace("…", "...").replace("！", "!").replace("？", "?").replace("，", ",").replace("。", ".")
    return re.sub(r"\s+", " " if spaces else "", t).strip()


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def hard_fail(t):
    hangul = sum(0xAC00 <= ord(c) <= 0xD7A3 for c in t)
    letters = sum(c.isalpha() for c in t)
    return "\\(" in t or "\\frac" in t or letters == 0 or hangul < 0.6 * letters


res = json.loads((HERE / "results.json").read_text())
print(f"{'engine':<12} {'CER':>6} {'exact':>7} {'hard fails':>10} {'spaces kept':>11}")
for name, r in res.items():
    tot = err = exact = hard = sp = nsp = 0
    for k, gt in GT.items():
        t = r.get(k, "")
        e = lev(norm(gt), norm(t)); tot += len(norm(gt)); err += e; exact += e == 0; hard += hard_fail(t)
        if " " in gt:
            nsp += 1; sp += norm(t, True).count(" ") >= norm(gt, True).count(" ") - 1
    print(f"{name:<12} {100*err/tot:5.1f}% {exact:>4}/{len(GT)} {hard:>8} {sp:>8}/{nsp}")
if "-v" in sys.argv:
    for k, gt in GT.items():
        print(k, "|", gt)
        for name, r in res.items():
            print(f"   {name:<12} {r.get(k)!r}")
