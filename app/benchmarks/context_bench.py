"""Context within a chapter, translation only (no GPU): whole Pepper&Carrot episodes in Japanese, translated page
by page as the pipeline does, and judged blind against the official English (FINDINGS, "Context from earlier
pages"). The text comes from the episodes' SVG sources (www.peppercarrot.com/0_sources/, by David Revoy and the
translators, CC BY 4.0), not from OCR: only the translation's context differs between two runs. Everything goes
to out/context_bench/ (git-ignored).

  .venv/bin/python -I benchmarks/context_bench.py fetch
      downloads the ja and en SVGs of the 11 episodes and writes chapters_ja.json: each page's balloons in
      reading order (top to bottom, then left to right), each with its official English (same SVG element id)
  .venv/bin/python -I benchmarks/context_bench.py run TRANSLATE_PY NAME
      translates every episode with that translate.py (another revision: git show REV:app/translate.py > FILE)
      -> runs/NAME.json; a translate.py without earlier() gets the previous page's English, 12 lines, as before;
      ABOUT=TEXT gives every page that series line (the pipeline's --about); SERIES=1 runs the episodes one after
      another, in order, each starting with the names the ones before it used (what a series' memory would do);
      SERIES=glossary hands those names on as the glossary instead (sent whole, as a names glossary is);
      BACKEND=hymt translates with Hy-MT2 (the offline translator; a llama-server at MT_URL, SEED=N its seed)
      and makes no API request
  .venv/bin/python -I benchmarks/context_bench.py pair OLD NEW N
      judge/pairN.md: the two runs as X and Y, in a random order per episode; the key goes to keys/pairN.json
  .venv/bin/python -I benchmarks/context_bench.py unblind N...
      judge/verdict_pairN.json (written by a judge following benchmarks/context_judge.md) -> errors by arm
"""
import json
import os
import random
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # app/
OUT = ROOT / "out" / "context_bench"
SITE = "https://www.peppercarrot.com/0_sources/"
EPISODES = ["ep06_The-Potion-Contest", "ep11_The-Witches-of-Chaosah", "ep21_The-Magic-Contest", "ep28_The-Festivities",
            "ep31_The-Fight", "ep33_Spell-of-War", "ep34_The-Knighting-of-Shichimi", "ep35_The-Reflection",
            "ep36_The-Surprise-Attack", "ep38_The-Healer", "ep39_The-Tavern"]
NS = "{http://www.w3.org/2000/svg}"
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def matrix(tr):
    m = [1, 0, 0, 1, 0, 0]
    for kind, args in re.findall(r"(\w+)\s*\(([^)]*)\)", tr or ""):
        a = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        n = {"translate": lambda: [1, 0, 0, 1, a[0], a[1] if len(a) > 1 else 0], "matrix": lambda: a,
             "scale": lambda: [a[0], 0, 0, a[1] if len(a) > 1 else a[0], 0, 0]}.get(kind)
        if n:
            m = mul(m, n())
    return m


def mul(m, n):
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return [a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f]


def number(v):
    try:
        return float(str(v).split()[0])
    except (TypeError, ValueError):
        return 0.0


def svg_blocks(path):
    """The text elements of a page: id, lines, and where the text starts on the page (transforms applied)."""
    out = []

    def walk(el, m):
        m = mul(m, matrix(el.get("transform")))
        tag = el.tag.replace(NS, "")
        if tag == "text":
            spans = el.findall(NS + "tspan")
            lines = [''.join(t.itertext()).strip() for t in spans] or [''.join(el.itertext()).strip()]
            x, y = (number(el.get("x") or (spans[0].get("x") if spans else 0)),
                    number(el.get("y") or (spans[0].get("y") if spans else 0)))
        elif tag == "flowRoot":
            lines = [''.join(p.itertext()).strip() for p in el.iter(NS + "flowPara")]
            r = el.find(f"{NS}flowRegion/{NS}rect")
            if r is not None:
                m = mul(m, matrix(r.get("transform")))
            x, y = (number(r.get("x")), number(r.get("y"))) if r is not None else (0.0, 0.0)
        else:
            for ch in el:
                walk(ch, m)
            return
        lines = [x for x in lines if x]
        if lines:
            out.append({"id": el.get("id"), "lines": lines, "x": m[0] * x + m[2] * y + m[4],
                        "y": m[1] * x + m[3] * y + m[5]})
    walk(ET.parse(path).getroot(), [1, 0, 0, 1, 0, 0])
    return out


def fetch():
    chapters = {}
    for ep in EPISODES:
        for lang in ("ja", "en"):
            d = OUT / "svg" / ep / lang
            d.mkdir(parents=True, exist_ok=True)
            listing = get(f"{SITE}{ep}/lang/{lang}/").decode(errors="replace")
            for name in sorted(set(re.findall(r'href="(E\d+P\d+\.svg)"', listing))):
                if not (d / name).exists():
                    (d / name).write_bytes(get(f"{SITE}{ep}/lang/{lang}/{name}"))
        pages = []
        for f in sorted((OUT / "svg" / ep / "ja").glob("*.svg"), key=lambda p: int(re.search(r"P(\d+)", p.name)[1])):
            en = OUT / "svg" / ep / "en" / f.name
            ref = {b["id"]: " ".join(b["lines"]) for b in svg_blocks(en)} if en.exists() else {}
            bl = [b for b in svg_blocks(f) if CJK.search(" ".join(b["lines"]))]
            if any("パトロン" in " ".join(b["lines"]) for b in bl):
                continue  # the credits page
            seen = Counter("".join(b["lines"]) for b in bl)
            bl = sorted((b for b in bl if seen["".join(b["lines"])] < 3), key=lambda b: (b["y"], b["x"]))  # no claps
            rows = []
            for b in bl:  # text starting at about the same height is one row, read left to right
                if rows and b["y"] - rows[-1][0]["y"] <= 80:
                    rows[-1].append(b)
                else:
                    rows.append([b])
            bl = [b for row in rows for b in sorted(row, key=lambda b: b["x"])]
            if bl:
                pages.append({"stem": ep[:4] + f.stem[3:].lower(),
                              "blocks": [{"id": b["id"], "src": "".join(b["lines"]), "ref": ref.get(b["id"], "")}
                                         for b in bl]})
        chapters[ep] = pages
        print(f"{ep:<36} {len(pages):>3} pages {sum(len(p['blocks']) for p in pages):>4} balloons")
    (OUT / "chapters_ja.json").write_text(json.dumps(chapters, ensure_ascii=False, indent=1))


def offline_guard(tr):
    """BACKEND: hymt (Hy-MT2; the translator's DeepSeek request then refuses, so nothing reaches the paid API even from
    another revision's code) or deepseek; anything else stops the run."""
    name = os.environ.get("BACKEND", "deepseek")
    if name not in ("hymt", "deepseek"):
        raise SystemExit(f"BACKEND={name}: hymt or deepseek")
    if name == "hymt":
        def no_api(*a, **k):
            raise SystemExit("an offline run asked the API")
        tr.ds_chat = no_api
    return name


def run(module, name):
    import importlib.util
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("translate_under_test", module)
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    tr.ROOT = ROOT  # the repo's .env, wherever the file is
    tr.BACKEND["name"] = offline_guard(tr)
    offline = tr.BACKEND["name"] == "hymt"
    if os.environ.get("SEED"):
        tr.PARAMS["seed"] = int(os.environ["SEED"])
    chapters = json.loads((OUT / "chapters_ja.json").read_text())
    about = os.environ.get("ABOUT", "")
    series = {} if os.environ.get("SERIES") else None  # the names of the episodes before, with SERIES=1

    def chapter(ep):  # as pipeline.py's translation lane
        as_glossary = os.environ.get("SERIES") == "glossary"
        glossary = dict(series or {}) if as_glossary else {}
        done, previous, names, pages = [], [], {} if as_glossary else dict(series or {}), []
        for p in chapters[ep]:
            blocks = [{"src": b["src"]} for b in p["blocks"]]
            todo = {str(i + 1): i for i in range(len(blocks))}
            t = time.time()
            ctx = tr.earlier(done) if hasattr(tr, "earlier") else previous
            if offline:  # (Hy-MT2 lists no names; how the page was asked is kept)
                (eng, mode), found = tr.hy_translate(p["stem"], blocks, todo, glossary, about, ctx), {}
            else:
                (eng, found), mode = tr.ds_translate(p["stem"], blocks, todo, glossary, about, ctx, names), "page"
            dt = time.time() - t
            for k, i in todo.items():
                blocks[i]["text"] = eng.get(k, "")
            entry = {"blocks": [b for b in blocks if b["text"]], "names": found}
            done.append(entry)
            previous = [b["text"] for b in entry["blocks"]][-12:]
            tr.remember(names, entry)
            pages.append({"stem": p["stem"], "seconds": round(dt, 2), "names": found, "mode": mode,
                          "blocks": [{**b, "en": blocks[i]["text"]} for i, b in enumerate(p["blocks"])]})
        if series is not None:
            for k, v in names.items():
                series.setdefault(k, v)
        return ep, {"pages": pages, "names": names}
    t0 = time.time()
    with ThreadPoolExecutor(1 if series is not None else 4) as ex:  # four episodes at a time, or in order
        res = dict(ex.map(chapter, chapters))
    if offline and tr.USAGE["requests"]:  # (.env may point at a paid provider: an offline run must not use it)
        raise SystemExit(f"an offline run made {tr.USAGE['requests']} API requests")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / f"{name}.json").write_text(json.dumps(
        {"module": str(module), "about": about, "seconds": round(time.time() - t0, 1), "usage": tr.USAGE,
         "chapters": res}, ensure_ascii=False, indent=1))
    print(f"runs/{name}.json", round(time.time() - t0, 1), "s", tr.USAGE)


def pair(old, new, n):
    runs = {a: json.loads((OUT / "runs" / f"{a}.json").read_text())["chapters"] for a in (old, new)}
    rnd = random.Random(f"pair{n}")
    key, out, diff = {"old": old, "new": new}, [f"# Pair {n}\n"], 0
    for ep in runs[old]:
        x_new = rnd.random() < 0.5
        key[ep] = {"X": "new" if x_new else "old", "Y": "old" if x_new else "new"}
        X, Y = (runs[new], runs[old]) if x_new else (runs[old], runs[new])
        out.append(f"\n## {ep}\n")
        for px, py in zip(X[ep]["pages"], Y[ep]["pages"]):
            out.append(f"\n### {ep[:4]} page {px['stem'][-3:]}\n")
            for i, (bx, by) in enumerate(zip(px["blocks"], py["blocks"])):
                tag = f"{px['stem']}.{i + 1}"
                if bx["en"] == by["en"]:
                    out.append(f"- `{tag}` SRC: {bx['src']}\n  REF: {bx['ref']}\n  X=Y: {bx['en']}\n")
                else:
                    diff += 1
                    out.append(f"- `{tag}` **DIFF** SRC: {bx['src']}\n  REF: {bx['ref']}\n  X: {bx['en']}\n"
                               f"  Y: {by['en']}\n")
    for d in ("judge", "keys"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (OUT / "judge" / f"pair{n}.md").write_text("".join(out))
    (OUT / "keys" / f"pair{n}.json").write_text(json.dumps(key, indent=1))
    print(f"judge/pair{n}.md: {diff} balloons differ; give the judge benchmarks/context_judge.md and only this file")


def unblind(ns):
    cats = ("who", "term", "meaning", "tone")
    total, prefer, earlier = Counter(), Counter(), Counter()
    for n in ns:
        v = json.loads((OUT / "judge" / f"verdict_pair{n}.json").read_text())
        key = json.loads((OUT / "keys" / f"pair{n}.json").read_text())
        eps = {ep[:4]: ep for ep in key if ep.startswith("ep")}
        c, p, e2 = Counter(), Counter(), Counter()
        for e in v["errors"]:
            ep = eps[e["id"][:4]]
            for arm in (("old", "new") if e["wrong"] == "both" else (key[ep][e["wrong"]],)):
                c[arm, e["category"]] += 1
                c[arm, "all"] += 1
                e2[arm] += bool(e.get("needs_earlier_pages"))
        for ep, x in v["chapters"].items():
            p[key[ep][x["prefer"]] if x["prefer"] in ("X", "Y") else "tie"] += 1
        print(f"pair {n} ({key['old']} vs {key['new']}):",
              {a: {k: c[a, k] for k in (*cats, "all")} for a in ("old", "new")},
              "needing an earlier page:", dict(e2), "preferred:", dict(p))
        total.update(c), prefer.update(p), earlier.update(e2)
    print("all:", {a: {k: total[a, k] for k in (*cats, "all")} for a in ("old", "new")},
          "needing an earlier page:", dict(earlier), "preferred:", dict(prefer))


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "fetch":
        fetch()
    elif cmd == "run" and len(args) == 2:
        run(Path(args[0]).resolve(), args[1])
    elif cmd == "pair" and len(args) == 3:
        pair(*args)
    elif cmd == "unblind" and args:
        unblind(args)
    else:
        sys.exit(__doc__)
