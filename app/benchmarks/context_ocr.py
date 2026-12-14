"""The chapter context with real OCR, and in Korean and Chinese (FINDINGS, "Context, a second look"): three whole
Pepper&Carrot episodes (www.peppercarrot.com, by David Revoy and the translators, CC BY 4.0) read by pipeline.py,
then translated again from their own crops (translation only, no GPU) by any translate.py, and judged blind
against the official English. Everything goes to out/ocr_ctx/ (git-ignored).

  .venv/bin/python -I benchmarks/context_ocr.py fetch
      the hi-res pages (credits pages left out) into out/ocr_ctx/pages_<episode>, and the en SVGs the judge needs
      (benchmarks/context_bench.py's folder). Then read them, a GPU job (ask first; sys_log.sh beside it):
      .venv/bin/python -I pipeline.py out/ocr_ctx/pages_ep35_ja --job out/ocr_ctx/job_ep35_ja (and so on)
  .venv/bin/python -I benchmarks/context_ocr.py run TRANSLATE_PY NAME
      every job's pages translated again in order, as the pipeline's lane does (a page that failed is no context
      for later ones) -> out/ocr_ctx/runs/<job>_NAME.json; GLOSSARY_DIR=DIR gives a job DIR/<job>.json as its
      names glossary
  .venv/bin/python -I benchmarks/context_ocr.py page TRANSLATE_PY JOB STEM N
      one page translated N times with the context the job's earlier pages give: the balloons left out each time
  .venv/bin/python -I benchmarks/context_ocr.py pair N OLD NEW
      out/ocr_ctx/judge/pairN.md, runs OLD and NEW as X and Y in a random order per episode, each page with its
      official English; the key in out/ocr_ctx/keys/. The judge follows benchmarks/context_judge_ocr.md.
"""
import contextlib
import importlib.util
import io
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # app/
OUT = ROOT / "out" / "ocr_ctx"
SITE = "https://www.peppercarrot.com/0_sources/"
JOBS = {"ep35_ja": ("ep35_The-Reflection", "ja", 12, "Japanese"), "ep31_kr": ("ep31_The-Fight", "kr", 7, "Korean"),
        "ep34_cn": ("ep34_The-Knighting-of-Shichimi", "cn", 10, "Chinese")}  # episode, language, last page


def load(module, job):
    os.environ["BENCH_OUT"] = str(job)  # (translate.py reads its folders at import)
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("translate_under_test", module)
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from context_bench import offline_guard
    tr.ROOT, tr.BACKEND["name"] = ROOT, offline_guard(tr)  # BACKEND=hymt: Hy-MT2 (MT_URL), and no API request
    if os.environ.get("SEED"):
        tr.PARAMS["seed"] = int(os.environ["SEED"])
    return tr


def failed(entry):  # as the pipeline: a page with a balloon left untranslated fails
    return any(str(b.get("skip", "")).startswith("translation failed") for b in entry["skipped"])


def fetch():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from context_bench import get
    for job, (ep, lang, last, _) in JOBS.items():
        d = OUT / f"pages_{job[:4]}_{job[5:]}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(last + 1):
            f = d / f"p{i:02d}.jpg"
            if not f.exists():
                f.write_bytes(get(f"{SITE}{ep}/hi-res/{lang}_Pepper-and-Carrot_by-David-Revoy_E{ep[2:4]}P{i:02d}.jpg"))
        svg = ROOT / "out" / "context_bench" / "svg" / ep / "en"
        svg.mkdir(parents=True, exist_ok=True)
        for i in range(last + 1):
            f = svg / f"E{ep[2:4]}P{i:02d}.svg"
            if not f.exists():
                f.write_bytes(get(f"{SITE}{ep}/lang/en/{f.name}"))
        print(job, last + 1, "pages")


def run(module, name):
    """Each job in a process of its own: the stage modules read their folders when first imported."""
    import subprocess
    for job in JOBS:
        subprocess.run([sys.executable, "-I", __file__, "run1", str(module), job, name], check=True)


def run1(module, job, name):
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    jd = OUT / f"job_{job}"
    tr = load(module, jd)
    stems = [p["stem"] for p in json.loads((jd / "job.json").read_text())["pages"]]
    script, previous, names = {}, [], {}
    g = Path(os.environ.get("GLOSSARY_DIR") or "/nonexistent") / f"{job}.json"
    glossary = json.loads(g.read_text()) if g.exists() else {}
    with contextlib.redirect_stdout(io.StringIO()):
        for stem in stems:
            ok = [e for e in script.values() if not failed(e)]
            ctx = tr.earlier(ok) if hasattr(tr, "earlier") else previous
            script[stem] = tr.translate_page(stem, glossary, "", ctx, names)
            if not failed(script[stem]):
                tr.remember(names, script[stem])
                previous = [b["text"] for b in script[stem]["blocks"]][-12:]
    if tr.BACKEND["name"] == "hymt" and tr.USAGE["requests"]:  # (an offline run must not use the paid API)
        raise SystemExit(f"an offline run made {tr.USAGE['requests']} API requests")
    (OUT / "runs" / f"{job}_{name}.json").write_text(json.dumps({"script": script, "usage": tr.USAGE},
                                                                ensure_ascii=False, indent=1))
    print(f"runs/{job}_{name}.json: {sum(map(failed, script.values()))} of {len(script)} pages failed")


def page(module, job, stem, n):
    jd = Path(job).resolve()
    tr = load(module, jd)
    script = json.loads((jd / "translation.json").read_text())
    stems = [p["stem"] for p in json.loads((jd / "job.json").read_text())["pages"]]
    before = [script[s] for s in stems[:stems.index(stem)] if s in script and not failed(script[s])]
    ctx = tr.earlier(before) if hasattr(tr, "earlier") else ([b["text"] for b in before[-1]["blocks"]][-12:]
                                                            if before else [])
    left = []
    for _ in range(n):
        with contextlib.redirect_stdout(io.StringIO()):
            e = tr.translate_page(stem, {}, "", ctx, {})
        left.append(sum(1 for b in e["skipped"] if str(b.get("skip", "")).startswith("translation failed")))
    print(f"{Path(module).name}: balloons left out per try {left}, {tr.USAGE['requests']} requests")


def pair(n, old, new):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from context_bench import svg_blocks
    rnd = random.Random(f"ocr{n}")
    key, out, diff = {"old": old, "new": new}, [f"# Pair {n}\n"], 0
    for job, (ep, _, _, lang) in JOBS.items():
        X, Y = (json.loads((OUT / "runs" / f"{job}_{a}.json").read_text())["script"] for a in (old, new))
        x_new = rnd.random() < 0.5
        key[job] = {"X": "new" if x_new else "old", "Y": "old" if x_new else "new"}
        if x_new:
            X, Y = Y, X
        out.append(f"\n## {job} ({lang})\n")
        for stem in X:
            f = ROOT / "out" / "context_bench" / "svg" / ep / "en" / f"E{ep[2:4]}P{stem[1:]}.svg"
            ref = " / ".join(" ".join(b["lines"]) for b in sorted(svg_blocks(f), key=lambda b: (b["y"], b["x"]))) \
                if f.exists() else ""
            out.append(f"\n### {job} page {stem}\nREF (the whole page, official English): {ref}\n")
            bx = {tuple(b["files"]): b for b in X[stem]["blocks"]}
            by = {tuple(b["files"]): b for b in Y[stem]["blocks"]}
            for i, k in enumerate(dict.fromkeys([*bx, *by])):
                tx, ty = (bx[k]["text"] if k in bx else "(none)"), (by[k]["text"] if k in by else "(none)")
                tag = f"{job}.{stem}.{i + 1}"
                src = (bx.get(k) or by.get(k))["src"]
                if tx == ty:
                    out.append(f"- `{tag}` SRC: {src}\n  X=Y: {tx}\n")
                else:
                    diff += 1
                    out.append(f"- `{tag}` **DIFF** SRC: {src}\n  X: {tx}\n  Y: {ty}\n")
    for d in ("judge", "keys"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (OUT / "judge" / f"pair{n}.md").write_text("".join(out))
    (OUT / "keys" / f"pair{n}.json").write_text(json.dumps(key, indent=1))
    print(f"judge/pair{n}.md: {diff} balloons differ; give the judge benchmarks/context_judge_ocr.md and only this file")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "fetch":
        fetch()
    elif cmd == "run" and len(args) == 2:
        run(Path(args[0]).resolve(), args[1])
    elif cmd == "run1" and len(args) == 3:
        run1(Path(args[0]).resolve(), *args[1:])
    elif cmd == "page" and len(args) == 4:
        page(Path(args[0]).resolve(), args[1], args[2], int(args[3]))
    elif cmd == "pair" and len(args) == 3:
        pair(*args)
    else:
        sys.exit(__doc__)
