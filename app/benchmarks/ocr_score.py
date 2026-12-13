"""Re-score every saved OCR result (test crops + page crops) with the current normaliser,
per language, and search medoid ensembles. Usage: .venv/bin/python -I benchmarks/ocr_score.py
Medoid = per crop, keep the reading with the smallest summed edit distance to the others.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir from sys.path
from ocr_bench import RESULTS, norm  # noqa: E402

rows = {}  # engine -> {crop_id: (lang, truth, out)}
for p in RESULTS.glob("ocr_*.json"):
    e = p.stem.removeprefix("ocr_")
    for r in json.loads(p.read_text())["rows"]:
        rows.setdefault(e, {})["test/" + r["file"]] = ("ja", r["truth"], r["out"])
for p in RESULTS.glob("pages_*.json"):
    e = p.stem.removeprefix("pages_")
    for r in json.loads(p.read_text())["rows"]:
        rows.setdefault(e, {})["page/" + r["file"]] = (r["lang"], r["truth"], r["out"])


def score(pred, ids, truth):
    edits = sum(Levenshtein.distance(norm(pred[i]), norm(truth[i])) for i in ids)
    chars = sum(len(norm(truth[i])) for i in ids)
    return edits / chars, sum(norm(pred[i]) == norm(truth[i]) for i in ids)


for lang in ("ja", "zh", "ko"):
    engines = [e for e in rows if any(v[0] == lang for v in rows[e].values())]
    ids = sorted(set.intersection(*[{i for i, v in rows[e].items() if v[0] == lang} for e in engines]))
    truth = {i: rows[engines[0]][i][1] for i in ids}
    outs = {e: {i: rows[e][i][2] for i in ids} for e in engines}
    print(f"\n=== {lang}: {len(ids)} crops")
    for e in sorted(engines, key=lambda e: score(outs[e], ids, truth)):
        cer, ex = score(outs[e], ids, truth)
        print(f"  {e:<17} CER {cer:6.2%}  exact {ex}/{len(ids)}")
    if len(engines) >= 3:
        best = []
        for k in (3, 5):
            for combo in combinations(sorted(engines), k):
                pred = {}
                for i in ids:
                    c = [norm(outs[e][i]) for e in combo]
                    pred[i] = min(c, key=lambda x: sum(Levenshtein.distance(x, o) for o in c))
                cer, ex = score(pred, ids, truth)
                best.append((cer, -ex, combo))
        best.sort()
        for cer, nex, combo in best[:4]:
            print(f"  vote {' + '.join(combo):<48} CER {cer:6.2%}  exact {-nex}/{len(ids)}")
