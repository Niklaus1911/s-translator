"""A larger, harder translation bench than context_bench.py (the owner, 2026-12-14: one small set of easy pages is
too little to tune on): whole chapters in Japanese, Korean and Chinese, each balloon or line with a professional
English reference, split into a dev part (to tune on) and a held-out test part (to confirm on). Text only, no OCR:
only the translator differs between two runs. Everything goes to out/eval/ (git-ignored); none of it is committed.

Sets (fetched from where they are published):
  pc_ja, pc_kr, pc_cn  Pepper&Carrot (www.peppercarrot.com, David Revoy and its translators, CC BY 4.0), all 40
                       episodes, from the SVG sources; the English (translated from the French original) by element
                       id. Dev: the 11 episodes context_bench.py tuned on; test: the other 29.
  mantra_ja, mantra_zh OpenMantra (Hinami et al., AAAI 2021, github.com/mantra-inc/open-mantra-dataset, CC BY-NC
                       4.0): five Japanese manga series (fantasy, romance, battle, mystery, slice of life), each
                       bubble translated by professional translators into English and Chinese; the Japanese, and
                       the Chinese as a source of its own. Dev: tojime_no_siora; test: the other four.
  bsd_ja               Business Scene Dialogue (Rikters et al., WAT 2019, github.com/tsuruoka-lab/BSD, CC BY-NC-SA
                       4.0): conversations written in Japanese (left-out subjects and objects, politeness levels),
                       five lines a "page", no speaker names. Dev: its dev split; test: its test split.

  .venv/bin/python -I benchmarks/eval_bench.py fetch
  .venv/bin/python -I benchmarks/eval_bench.py fetch_to CODE
      other languages than English (fr, de, es, ru, ja): Pepper&Carrot's dev episodes with its own CODE edition as
      the reference (fr is the original), as the sets pc_ja_CODE, pc_kr_CODE, pc_cn_CODE; run them with TO=CODE
  .venv/bin/python -I benchmarks/eval_bench.py run TRANSLATE_PY NAME [dev|test] [SET,...]
      every chapter translated as pipeline.py's translation lane does (the context of its earlier pages, the
      chapter's names for DeepSeek), four chapters at a time -> out/eval/runs/NAME.json. BACKEND=hymt: Hy-MT2 at
      MT_URL (HY='{...}' its settings, SEED its seed), and no API request; else DeepSeek. CHAPTERS=N: N
      chapters of each set (the same ones every run), PAGES=N: a chapter's first N pages. TO=CODE: translate into
      that language (languages.py) instead of English; only the sets with references in it are run (ANY_REF=1:
      any set, for a run that is only looked at, not scored).
  .venv/bin/python -I benchmarks/eval_bench.py chrf NAME...
      chrF (character 6-grams, beta 2) against the references, per set: a screen, not a verdict
  .venv/bin/python -I benchmarks/eval_bench.py pair OLD NEW N [CHAPTERS]
      out/eval/judge/pairN.md: CHAPTERS chapters (default 2) of each set in both runs, as X and Y in a random
      order per chapter; the key in out/eval/keys/. The judge follows benchmarks/eval_judge.md.
  .venv/bin/python -I benchmarks/eval_bench.py unblind N...
"""
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # app/
OUT = ROOT / "out" / "eval"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_bench as cb  # noqa: E402  (Pepper&Carrot's SVG reading and its cache)

PC_LANGS = {"pc_ja": "ja", "pc_kr": "kr", "pc_cn": "cn"}
MANTRA = "https://raw.githubusercontent.com/mantra-inc/open-mantra-dataset/main/annotation.json"
BSD = "https://raw.githubusercontent.com/tsuruoka-lab/BSD/master/{}.json"
LANG_NAME = {"ja": "Japanese", "kr": "Korean", "cn": "Chinese", "zh": "Chinese"}
PC_TO = {"fr": "fr", "de": "de", "es": "es", "ru": "ru", "ja": "ja"}  # our code: Pepper&Carrot's edition


def get(url):
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "s-translator-bench"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if k == 3:
                raise
            time.sleep(2 * (k + 1))


def episodes():
    listing = get(cb.SITE).decode(errors="replace")
    return sorted(set(re.findall(r'href="(ep\d\d_[^"/]+)', listing)))


def pc_chapter(ep, lang, to="en"):
    """One episode in one language: its pages, each balloon (text in CJK) with the English (or the `to` edition's
    text) of the same SVG element, in reading order as context_bench.fetch orders them; the credits page left out.
    None if the episode has no such translation."""
    for lg in dict.fromkeys((lang, "en", to)):
        d = cb.OUT / "svg" / ep / lg
        manifest = d / "listing.json"  # (written once every file of the listing is there: a cut fetch isn't "done")
        try:
            names = json.loads(manifest.read_text())
        except (OSError, ValueError):
            try:
                listing = get(f"{cb.SITE}{ep}/lang/{lg}/").decode(errors="replace")
            except OSError as e:
                print(f"{ep} {lg}: no listing ({type(e).__name__}): left out", flush=True)
                return None
            names = sorted(set(re.findall(r'href="(E\d+P\d+\.svg)"', listing)))
            if not names:
                return None
            d.mkdir(parents=True, exist_ok=True)
            for n in names:
                if not (d / n).exists():
                    (d / n).write_bytes(get(f"{cb.SITE}{ep}/lang/{lg}/{n}"))
            manifest.write_text(json.dumps(names))
        if any(not (d / n).exists() for n in names):
            manifest.unlink(missing_ok=True)
            return pc_chapter(ep, lang, to)  # (a file gone since: fetched again)
    pages, n_src, n_ref = [], 0, 0
    src_dir, en_dir, to_dir = cb.OUT / "svg" / ep / lang, cb.OUT / "svg" / ep / "en", cb.OUT / "svg" / ep / to
    for f in sorted(src_dir.glob("*.svg"), key=lambda p: int(re.search(r"P(\d+)", p.name)[1])):
        en = en_dir / f.name
        en_blocks = cb.svg_blocks(en) if en.exists() else []
        en_text = " ".join(" ".join(b["lines"]) for b in en_blocks)
        if re.search(r"patron|Patreon|Liberapay|support Pepper", en_text, re.I):
            continue  # the credits page
        to_blocks = en_blocks if to == "en" else cb.svg_blocks(to_dir / f.name) if (to_dir / f.name).exists() else []
        ref = {b["id"]: " ".join(b["lines"]) for b in to_blocks}
        bl = [b for b in cb.svg_blocks(f) if cb.CJK.search(" ".join(b["lines"]))]
        seen = Counter("".join(b["lines"]) for b in bl)
        bl = sorted((b for b in bl if seen["".join(b["lines"])] < 3), key=lambda b: (b["y"], b["x"]))
        rows = []
        for b in bl:  # text starting at about the same height is one row, read left to right
            if rows and b["y"] - rows[-1][0]["y"] <= 80:
                rows[-1].append(b)
            else:
                rows.append([b])
        sep = " " if lang == "kr" else ""
        blocks = [{"src": sep.join(b["lines"]), "ref": ref.get(b["id"], "")} for row in rows
                  for b in sorted(row, key=lambda b: b["x"])]
        n_src += len(blocks)
        blocks = [b for b in blocks if b["ref"]]  # (a balloon the English edition has no element for: no reference)
        n_ref += len(blocks)
        if blocks:
            pages.append({"stem": ep[:4] + f.stem[3:].lower(), "blocks": blocks})
    if n_ref < 5 or n_ref < 0.6 * n_src:  # (the editions' element ids differ: a title and little else would be left)
        print(f"{ep} {lang}: {n_ref} of {n_src} lines have an English element of the same id: left out", flush=True)
        return None
    return pages


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sets").mkdir(exist_ok=True)
    eps = episodes()
    dev_eps = set(cb.EPISODES)
    for name, lang in PC_LANGS.items():
        chapters = {}
        with ThreadPoolExecutor(4) as ex:
            for ep, pages in zip(eps, ex.map(lambda e: pc_chapter(e, lang), eps)):
                if pages:
                    chapters[ep] = {"split": "dev" if ep in dev_eps else "test", "pages": pages}
        save(name, lang, chapters)
    books = json.loads(get(MANTRA))
    for name, lang, field in (("mantra_ja", "ja", "text_ja"), ("mantra_zh", "zh", "text_zh")):
        chapters = {}
        for book in books:
            pages = [{"stem": f"{book['book_title'][:6]}p{pg['page_index']:03d}",
                      "blocks": [{"src": t[field].strip(), "ref": t["text_en"].strip()} for t in pg["text"]
                                 if t.get(field, "").strip() and t.get("text_en", "").strip()]}
                     for pg in book["pages"]]
            chapters[book["book_title"]] = {"split": "dev" if book["book_title"] == "tojime_no_siora" else "test",
                                            "pages": [p for p in pages if p["blocks"]]}
        save(name, lang, chapters)
    chapters = {}
    for split in ("dev", "test"):
        for dlg in json.loads(get(BSD.format(split))):
            if dlg.get("original_language") != "ja":
                continue  # (written in English and translated: its Japanese is a translation)
            lines = [{"src": c["ja_sentence"].strip(), "ref": c["en_sentence"].strip()} for c in dlg["conversation"]
                     if c.get("ja_sentence", "").strip() and c.get("en_sentence", "").strip()]
            pages = [{"stem": f"{dlg['id'][-6:]}p{i // 5 + 1:02d}", "blocks": lines[i:i + 5]}
                     for i in range(0, len(lines), 5)]
            chapters[dlg["id"]] = {"split": split, "pages": pages}
    save("bsd_ja", "ja", chapters)


def fetch_to(code):
    """Sets for measuring another language than English: Pepper&Carrot's dev episodes with its CODE edition as the
    reference (the French is the original), from each source edition but CODE's own."""
    pc = PC_TO[code]
    (OUT / "sets").mkdir(parents=True, exist_ok=True)
    for name, lang in PC_LANGS.items():
        if lang == pc:
            continue
        with ThreadPoolExecutor(4) as ex:
            got = list(zip(cb.EPISODES, ex.map(lambda e: pc_chapter(e, lang, pc), cb.EPISODES)))
        save(f"{name}_{code}", lang, {ep: {"split": "dev", "pages": pages} for ep, pages in got if pages},
             base=name, to=code)


def save(name, lang, chapters, **extra):
    (OUT / "sets" / f"{name}.json").write_text(json.dumps({"lang": lang, "chapters": chapters, **extra},
                                                           ensure_ascii=False, indent=1))
    n = Counter(c["split"] for c in chapters.values())
    lines = Counter(c["split"] for c in chapters.values() for p in c["pages"] for b in p["blocks"])
    print(f"{name:<10} {len(chapters):>3} chapters (dev {n['dev']}, test {n['test']}), "
          f"{lines['dev']} + {lines['test']} lines")


def load_sets(names=None):
    out = {}
    for f in sorted((OUT / "sets").glob("*.json")):
        if names is None or f.stem in names:
            out[f.stem] = json.loads(f.read_text())
    return out


def run(module, name, split="dev", only=None):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("translate_under_test", module)
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    tr.ROOT = ROOT
    tr.BACKEND["name"] = cb.offline_guard(tr)  # (hymt: no API request; a typo stops the run)
    offline = tr.BACKEND["name"] == "hymt"
    if os.environ.get("SEED"):
        tr.PARAMS["seed"] = int(os.environ["SEED"])
    if os.environ.get("HY"):
        tr.HY.update(json.loads(os.environ["HY"]))
    if os.environ.get("TO"):
        tr.TARGET["code"] = os.environ["TO"]
    to = os.environ.get("TO") or "en"
    sets = load_sets(only)
    wrong = [n for n, d in sets.items() if d.get("to", "en") != to]
    if os.environ.get("ANY_REF") == "1":  # (a run only to look at the output, not to score: any set will do)
        wrong = []
    if only is not None and wrong:  # (scored against a reference in another language: meaningless)
        raise SystemExit(f"sets {wrong} have references in another language than {to} (ANY_REF=1: run them anyway)")
    sets = {n: d for n, d in sets.items() if n not in wrong}
    work = []
    for s, d in sets.items():
        ids = sorted(cid for cid, c in d["chapters"].items() if c["split"] == split)
        if os.environ.get("CHAPTERS"):  # (a sample, the same every run)
            ids = sorted(random.Random(f"{d.get('base', s)}-{split}").sample(ids, min(int(os.environ["CHAPTERS"]),
                                                                                      len(ids))))
        cap = int(os.environ.get("PAGES") or 10 ** 6)
        work += [(s, cid, {**d["chapters"][cid], "pages": d["chapters"][cid]["pages"][:cap]}) for cid in ids]

    def chapter(item):  # as pipeline.py's translation lane
        s, cid, c = item
        done, names, pages = [], {}, []
        for p in c["pages"]:
            blocks = [{"src": b["src"], "files": [f"{i}.png"]} for i, b in enumerate(p["blocks"])]
            todo = {str(i + 1): i for i in range(len(blocks))}
            t = time.time()
            ctx = tr.earlier(done)
            try:
                if offline:
                    (eng, mode), found = tr.hy_translate(p["stem"], blocks, todo, {}, "", ctx), {}
                else:
                    (eng, found), mode = tr.ds_translate(p["stem"], blocks, todo, {}, "", ctx, names), "page"
            except RuntimeError as e:
                print(f"{s} {p['stem']}: {e}", flush=True)
                eng, found, mode = {}, {}, "failed"
            for k, i in todo.items():
                if eng.get(k):
                    blocks[i]["text"] = eng[k]
            # as translate_page goes on: English left with source characters is asked again, then stripped
            for k, v in tr.fix_cjk(p["stem"], blocks, {}, "", ctx, {**names, **found}).items():
                found.setdefault(k, v)
            dt = time.time() - t
            for b in blocks:
                b["text"] = b.get("text", "") if "skip" not in b else ""
            entry = {"blocks": [b for b in blocks if b["text"]], "names": found}
            if all(b["text"] for b in blocks):
                done.append(entry)
                tr.remember(names, entry)
            pages.append({"stem": p["stem"], "seconds": round(dt, 2), "mode": mode,
                          "blocks": [{**b, "en": blocks[i]["text"]} for i, b in enumerate(p["blocks"])]})
        return s, cid, pages
    t0 = time.time()
    res = {}
    with ThreadPoolExecutor(4) as ex:
        for s, cid, pages in ex.map(chapter, work):
            res.setdefault(s, {})[cid] = {"pages": pages}
    if offline and tr.USAGE["requests"]:  # (.env may point at a paid provider: an offline run must not use it)
        raise SystemExit(f"an offline run made {tr.USAGE['requests']} API requests")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    n_pages = sum(len(c["pages"]) for d in res.values() for c in d.values())
    (OUT / "runs" / f"{name}.json").write_text(json.dumps(
        {"module": str(module), "split": split, "backend": tr.BACKEND["name"], "hy": getattr(tr, "HY", None),
         "to": to, "refs": {n: d.get("to", "en") for n, d in sets.items()},
         "seconds": round(time.time() - t0, 1), "pages": n_pages, "usage": tr.USAGE, "sets": res},
        ensure_ascii=False, indent=1))
    print(f"runs/{name}.json: {n_pages} pages in {time.time() - t0:.0f} s, {tr.USAGE['requests']} API requests")


def chrf_counts(hyp, ref, n_max=6):
    hyp, ref = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    out = []
    for n in range(1, n_max + 1):
        h = Counter(hyp[i:i + n] for i in range(len(hyp) - n + 1))
        r = Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
        out.append((sum((h & r).values()), sum(h.values()), sum(r.values())))
    return out


def chrf(names, beta=2.0):
    for name in names:
        d = json.loads((OUT / "runs" / f"{name}.json").read_text())
        row = []
        for s, chapters in d["sets"].items():
            ref = d.get("refs", {}).get(s)
            if ref is None:  # (an older run, without "refs": its set's; a set from before languages is English)
                sd = load_sets([s]).get(s)
                ref = sd.get("to", "en") if sd is not None else None
            if ref != d.get("to", "en"):  # (an ANY_REF run, or a set no longer there: not scored)
                row.append(f"{s} not scored (references in {ref or 'a language not known'})")
                continue
            tot = [[0, 0, 0] for _ in range(6)]
            for c in chapters.values():
                for p in c["pages"]:
                    for b in p["blocks"]:
                        for k, (m, h, r) in enumerate(chrf_counts(b["en"].lower(), b["ref"].lower())):
                            tot[k][0] += m
                            tot[k][1] += h
                            tot[k][2] += r
            ps = [m / h if h else 0 for m, h, _ in tot]
            rs = [m / r if r else 0 for m, _, r in tot]
            p, r = sum(ps) / 6, sum(rs) / 6
            f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0
            row.append(f"{s} {100 * f:.1f}")
        print(f"{name}: " + ", ".join(row) + f"  ({d['pages']} pages, {d['seconds']:.0f} s)")


def pair(old, new, n, per_set=2):
    runs = {a: json.loads((OUT / "runs" / f"{a}.json").read_text())["sets"] for a in (old, new)}
    rnd = random.Random(f"eval-pair{n}")
    key, out, diff = {"old": old, "new": new}, [f"# Pair {n}\n"], 0
    for s in sorted(runs[old]):
        names = sorted(set(runs[old][s]) & set(runs[new].get(s, {})))
        lang = LANG_NAME.get(json.loads((OUT / "sets" / f"{s}.json").read_text())["lang"], "")
        for cid in rnd.sample(names, min(int(per_set), len(names))):
            tag = f"{s}/{cid}"
            x_new = rnd.random() < 0.5
            key[tag] = {"X": "new" if x_new else "old", "Y": "old" if x_new else "new"}
            X, Y = (runs[new], runs[old]) if x_new else (runs[old], runs[new])
            out.append(f"\n## {tag} ({lang})\n")
            same = [(p["stem"], [(b["src"], b["ref"]) for b in p["blocks"]]) for p in X[s][cid]["pages"]] == \
                [(p["stem"], [(b["src"], b["ref"]) for b in p["blocks"]]) for p in Y[s][cid]["pages"]]
            if not same:  # (runs of different sets: a refetch changed the chapter)
                raise SystemExit(f"{tag}: the two runs don't have the same pages and lines")
            for px, py in zip(X[s][cid]["pages"], Y[s][cid]["pages"]):
                out.append(f"\n### page {px['stem']}\n")
                for i, (bx, by) in enumerate(zip(px["blocks"], py["blocks"])):
                    bid = f"{tag}/{px['stem']}.{i + 1}"
                    if bx["en"] == by["en"]:
                        out.append(f"- `{bid}` SRC: {bx['src']}\n  REF: {bx['ref']}\n  X=Y: {bx['en']}\n")
                    else:
                        diff += 1
                        out.append(f"- `{bid}` **DIFF** SRC: {bx['src']}\n  REF: {bx['ref']}\n  X: {bx['en']}\n"
                                   f"  Y: {by['en']}\n")
    for d in ("judge", "keys"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (OUT / "judge" / f"pair{n}.md").write_text("".join(out))
    (OUT / "keys" / f"pair{n}.json").write_text(json.dumps(key, indent=1))
    print(f"out/eval/judge/pair{n}.md: {diff} lines differ; give the judge benchmarks/eval_judge.md and only this file")


def unblind(ns):
    cats = ("who", "term", "meaning", "tone")
    total, prefer = Counter(), Counter()
    for n in ns:
        v = json.loads((OUT / "judge" / f"verdict_pair{n}.json").read_text())
        key = json.loads((OUT / "keys" / f"pair{n}.json").read_text())
        c, p, by_set = Counter(), Counter(), Counter()
        for e in v["errors"]:
            tag = "/".join(e["id"].split("/")[:2])
            for arm in (("old", "new") if e["wrong"] == "both" else (key[tag][e["wrong"]],)):
                c[arm, e["category"]] += 1
                c[arm, "all"] += 1
                by_set[tag.split("/")[0], arm] += 1
        for tag, x in v["chapters"].items():
            p[key[tag][x["prefer"]] if x["prefer"] in ("X", "Y") else "tie"] += 1
        print(f"pair {n} ({key['old']} vs {key['new']}):",
              {a: {k: c[a, k] for k in (*cats, "all")} for a in ("old", "new")}, "preferred:", dict(p))
        print("   by set:", {s: (by_set[s, "old"], by_set[s, "new"]) for s in sorted({s for s, _ in by_set})})
        total.update(c), prefer.update(p)
    print("all:", {a: {k: total[a, k] for k in (*cats, "all")} for a in ("old", "new")}, "preferred:", dict(prefer))


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "fetch":
        fetch()
    elif cmd == "fetch_to" and len(args) == 1 and args[0] in PC_TO:
        fetch_to(args[0])
    elif cmd == "run" and 2 <= len(args) <= 4:
        run(Path(args[0]).resolve(), args[1], args[2] if len(args) > 2 else "dev",
            args[3].split(",") if len(args) > 3 else None)
    elif cmd == "chrf" and args:
        chrf(args)
    elif cmd == "pair" and len(args) in (3, 4):
        pair(*args)
    elif cmd == "unblind" and args:
        unblind(args)
    else:
        sys.exit(__doc__)
