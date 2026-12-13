"""OCR every crop of the given pages with one engine; prints and saves out/crops/<stem>/ocr_<engine>.json.

Usage: .venv/bin/python -I benchmarks/ocr_pages.py <engine> <stem> [<stem> ...]
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
sys.path.insert(0, str(ROOT))
from ocr_engines import ENGINES  # noqa: E402

CROPS = ROOT / "out" / "crops"


def main(engine, stems):
    ocr = ENGINES[engine]()
    for stem in stems:
        boxes = json.loads((CROPS / stem / "boxes.json").read_text())
        res = {}
        for b in boxes:
            res[b["file"]] = ocr(Image.open(CROPS / stem / b["file"]).convert("RGB")).strip()
            print(f"{stem}/{b['file']}  {[int(v) for v in b['box']]}  {res[b['file']]!r}", flush=True)
        (CROPS / stem / f"ocr_{engine}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
