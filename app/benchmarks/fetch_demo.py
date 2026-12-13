"""Download the demo pages the benchmarks and stage scripts use into samples/demo, from where they were found:
the READMEs of comic-translate and manga-image-translator, and the test files of Koharu and manga-ocr (at fixed
commits). They are other people's manga pages, published there to show those tools, and not ours to put in git:
samples/demo/sources.json lists each file's source, size and SHA-256, and every file is checked before it takes its
place. Two pages of the original set had no source left to fetch them from (ja_aisazu_003, mt_example_original):
FINDINGS still counts them, so a few of its figures cover 9 pages where a fresh clone has 7.

  .venv/bin/python -I benchmarks/fetch_demo.py           fetch what is missing (about 20 MB)
  .venv/bin/python -I benchmarks/fetch_demo.py --check   only say what is missing (exit 1 if anything is)

The app and its tests don't need these: the tests run on the Pepper&Carrot pages in samples/color and samples/zh.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # app/
sys.path.insert(0, str(ROOT))
from fetch_models import Fail, download  # noqa: E402

DEMO = ROOT.parent / "samples" / "demo"
MANIFEST = DEMO / "sources.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="only check, download nothing")
    args = ap.parse_args()
    items = json.loads(MANIFEST.read_text())
    todo = []
    for it in items:
        dest = DEMO / it["file"]
        if not dest.exists():
            todo.append((it, "missing"))
        elif dest.stat().st_size != it["size"] or hashlib.sha256(dest.read_bytes()).hexdigest() != it["sha256"]:
            todo.append((it, "different"))
    if not todo:
        print(f"demo pages: all {len(items)} files there")
        return 0
    if args.check:
        for it, why in todo:
            print(f"  {why:9} samples/demo/{it['file']}")
        print(f"demo pages: {len(todo)} of {len(items)} files to fetch (benchmarks/fetch_demo.py)")
        return 1
    for it, why in todo:
        dest = DEMO / it["file"]
        if why == "different":
            print(f"  samples/demo/{it['file']} isn't the listed file: fetching it again", flush=True)
            dest.unlink()
        try:
            download(it["url"], dest, it["size"], it["sha256"], it["file"])
        except Fail as e:
            print(f"FAILED {e}", file=sys.stderr)
            return 1
    print(f"demo pages: done ({len(todo)} fetched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
