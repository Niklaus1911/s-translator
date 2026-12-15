"""A balloon the translator gave no English (translate.py marks it "no_english", its text empty): letter.py puts its
original text back, as when no English fits, and letters the rest of the page; the layout says why ("why": "no
English"), so the desktop and web apps can say so and Edit text can give it English. Synthetic page, no GPU and no
model. Run from app/:
  .venv/bin/python -I tests/keep_source_test.py
"""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import letter  # noqa: E402

fails = []
W, H = 900, 700
BOXES = [[100, 100, 400, 140], [100, 400, 400, 440]]  # two lines of text on a flat white page


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def page(tmp, stem, boxes=BOXES, tips=()):
    """The page in the job folder: its glyphs drawn in black (the original), the erased page white."""
    img = np.full((H, W, 3), 255, np.uint8)
    glyph = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        for k in range((x1 - x0) // 26):
            glyph[y0 + 4:y1 - 4, x0 + 3 + 26 * k:x0 + 21 + 26 * k] = True
    for x0, y0, x1, y1 in tips:
        glyph[y0:y1, x0:x1] = True
    orig = img.copy()
    orig[glyph] = 0
    for d in ("detect", "erase", f"crops/{stem}", "pages", "letter"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    Image.fromarray(orig).save(tmp / f"pages/{stem}.png")
    Image.fromarray(img).save(tmp / f"erase/{stem}.ours.png")
    Image.fromarray((glyph * 255).astype(np.uint8)).save(tmp / f"detect/{stem}.glyphs.png")
    np.savez(tmp / f"detect/{stem}.masks.npz")
    (tmp / f"detect/{stem}.json").write_text(json.dumps({"page": f"{stem}.png", "size": [W, H], "koharu": [
        {"cls": "text", "box": b, "score": 0.9} for b in boxes], "ogkalu": []}))
    (tmp / f"crops/{stem}/boxes.json").write_text(json.dumps([{"file": f"{i:02d}.png", "box": b}
                                                              for i, b in enumerate(boxes)]))
    (tmp / f"crops/{stem}/ocr_routed.json").write_text(json.dumps(
        {f"{i:02d}.png": {"lang": "ja", "text": "字" * 10} for i in range(len(boxes))}))
    return orig, img


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for m in (letter, group):
            m.DET, m.CROPS = tmp / "detect", tmp / "crops"
        letter.ERASE, letter.PAGES, letter.OUT = tmp / "erase", tmp / "pages", tmp / "letter"
        orig, erased = page(tmp, "p1")
        script = {"lang": "en", "skipped": [], "blocks": [
            {"files": ["00.png"], "src": "字" * 10, "text": "Hello there, my friend."},
            {"files": ["01.png"], "src": "字" * 10, "text": "", "no_english": True}]}
        with patch.object(group, "read_masks", wraps=group.read_masks) as masks:
            _, size = letter.letter_page("p1", script, measure_only=True)
            expect("the measuring pass still finds the page's size (from the balloon with English)", size is not None)
            expect("only one mask decode in the measuring pass", masks.call_count == 1)
            canvas, layout = letter.letter_page("p1", script)
            expect("one fresh decode in the final pass, not a persistent cache", masks.call_count == 2)
        out = np.asarray(canvas.convert("RGB"))
        kinds = [(e["kind"], e.get("why")) for e in layout]
        print("     layout:", kinds)
        x0, y0, x1, y1 = BOXES[1]
        expect("the balloon with no English: its original text is put back, and the layout says why",
               ("source-kept", "no English") in kinds and np.array_equal(out[y0:y1, x0:x1], orig[y0:y1, x0:x1]))
        x0, y0, x1, y1 = BOXES[0]
        lettered = [e for e in layout if e["kind"] != "source-kept"]
        expect("the other balloon is lettered in English, not given its original back",
               len(lettered) == 1 and lettered[0].get("text_box")
               and not np.array_equal(out[y0:y1, x0:x1], orig[y0:y1, x0:x1]))
        script["blocks"][1]["text"] = "Fixed by hand."  # Edit text gave it English
        _, layout = letter.letter_page("p1", script)
        expect("once it has English (Edit text), it is lettered like any other",
               [e["kind"] for e in layout].count("source-kept") == 0)
        script["blocks"][0]["text"] = ""
        script["blocks"][1]["text"] = ""
        _, size = letter.letter_page("p1", script, measure_only=True)
        canvas, layout = letter.letter_page("p1", script)
        expect("a page with no English at all: its original text everywhere, no size of its own",
               size is None and [e.get("why") for e in layout] == ["no English", "no English"]
               and np.array_equal(np.asarray(canvas.convert("RGB")), orig))
        # a group that holds both script blocks (the script grouped otherwise, e.g. before a change to group.py):
        # the one without English is a block of its own, and gets its original text back
        real = group.group_blocks
        group.group_blocks = lambda stem, **kwargs: [{"files": ["00.png", "01.png"]}]
        script["blocks"][0]["text"], script["blocks"][1]["text"] = "Hello there, my friend.", ""
        canvas, layout = letter.letter_page("p1", script)
        group.group_blocks = real
        x0, y0, x1, y1 = BOXES[1]
        expect("grouped with a balloon in English, the one without still gets its original text back",
               [e.get("why") for e in layout].count("no English") == 1
               and np.array_equal(np.asarray(canvas.convert("RGB"))[y0:y1, x0:x1], orig[y0:y1, x0:x1]))

        # reletter.py (Edit text's Letter again, in both apps): its answer is JSON alone on stdout, though the
        # letterer prints a line for the balloon without English
        (tmp / "job.json").write_text(json.dumps({"pages": [{"stem": "p1", "name": "p1.png", "ext": ".png",
                                                             "file": "p1.png"}], "options": {"format": "same"}}))
        script["blocks"][0]["text"], script["blocks"][1]["text"] = "Hello there, my friend.", ""
        (tmp / "translation.json").write_text(json.dumps({"p1": script}, ensure_ascii=False))
        with zipfile.ZipFile(tmp / "ch.en.cbz", "w") as z:
            z.write(tmp / "pages" / "p1.png", "p1.png")
        r = subprocess.run([sys.executable, "-I", str(ROOT / "reletter.py"), "page", str(tmp), "p1",
                            str(tmp / "ch.en.cbz")], input=b"", capture_output=True, cwd=ROOT, timeout=300)
        try:
            answer = json.loads(r.stdout)
        except ValueError:
            answer = None
        expect("reletter.py answers with JSON alone (the letterer's lines go to stderr)",
               r.returncode == 0 and isinstance(answer, dict) and b"no English" in r.stderr)
        expect("...and lists the balloon without English, its reason and its empty English, for Edit text",
               isinstance(answer, dict) and any(b.get("why") == "no English" and [x["machine"] for x in b["blocks"]]
                                                == [""] for b in answer["balloons"]))

        # A saved line from before the lobe split. Edit text can run without a pipeline resume.
        rows = [[25, y, 172, y + 22] for y in (30, 58, 86)]
        orig, _ = page(tmp, "p1", rows)
        det = json.loads((tmp / "detect/p1.json").read_text())
        det["koharu"].append({"cls": "bubble", "mask_id": "b", "box": [0, 0, W, H]})
        det["ogkalu"] = [{"cls": "bubble", "box": b} for b in rows[::2]]
        (tmp / "detect/p1.json").write_text(json.dumps(det))
        np.savez(tmp / "detect/p1.masks.npz", b=np.ones((H, W), np.uint8))
        assert len(group.group_blocks("p1")) == 2
        saved = {"files": ["00.png", "01.png", "02.png"], "src": "台詞", "text": "", "no_english": True}
        (tmp / "translation.json").write_text(json.dumps({"p1": {"blocks": [saved]}}))
        for command in (["balloons", str(tmp), "p1"], ["page", str(tmp), "p1", str(tmp / "ch.en.cbz")]):
            r = subprocess.run([sys.executable, "-I", str(ROOT / "reletter.py"), *command], input=b"{}",
                               capture_output=True, check=True, cwd=ROOT, timeout=30)
            expect(f"{command[0]} keeps the saved line together across lobes",
                   [b["box"] for b in json.loads(r.stdout)["balloons"]] == [[25, 30, 172, 108]])
        with zipfile.ZipFile(tmp / "ch.en.cbz") as z, z.open("p1.png") as f:
            expect("all three rows restored in the edited archive", np.array_equal(np.asarray(Image.open(f)), orig))

        # The lines are closer than the 6 px restoration margin. Each has a stroke that extends a pixel past
        # its detector box into the gap. The upper one is erased for English; the lower one must come back.
        near = [[0, 0, 300, 40], [0, 44, 300, 84]]
        orig, erased = page(tmp, "near", near, [(3, 35, 21, 41), (3, 43, 21, 49)])
        script["blocks"][0]["text"] = "Yes."
        with patch.object(group, "group_blocks", return_value=script["blocks"]):
            canvas, layout = letter.letter_page("near", script)
        out = np.asarray(canvas)
        expect("no fragment of the translated line in the kept line's margin",
               layout[0].get("text_box") and np.array_equal(out[35:41, 3:21], erased[35:41, 3:21]))
        expect("the kept line still has its own stroke tip outside the box",
               layout[1]["kind"] == "source-kept" and np.array_equal(out[43:84], orig[43:84]))
        with patch.object(group, "group_blocks", return_value=script["blocks"][::-1]):
            reverse, other = letter.letter_page("near", script)
        expect("the same English layout and pixels when the kept line comes first",
               other == layout[::-1] and np.array_equal(np.asarray(reverse), out))

        # A clipped 三 below an English balloon. Its upper stroke is detached and closer to
        # the upper *box*, but the original ink points to the bottom balloon. A side-by-side
        # fragment of the upper balloon really does attach to the translated original.
        close = [[30, 50, 195, 90], [34, 96, 74, 124]]
        _, erased = page(tmp, "clipped", close)
        orig = erased.copy()
        for x, y, r, b in [(40, 61, 190, 79), (42, 91, 64, 93), (44, 100, 62, 102),
                           (40, 111, 66, 113), (75, 76, 79, 93)]:
            orig[y:b, x:r] = 0
        Image.fromarray(orig).save(tmp / "pages/clipped.png")
        Image.fromarray(orig[:, :, 0] == 0).save(tmp / "detect/clipped.glyphs.png")
        with patch.object(group, "group_blocks", return_value=script["blocks"]):
            canvas, layout = letter.letter_page("clipped", script)
        out = np.asarray(canvas)
        expect("a clipped, detached stroke uses glyph evidence and comes back, not the nearby translated stroke",
               layout[1]["kind"] == "source-kept"
               and np.array_equal(out[90:114, 40:66], orig[90:114, 40:66])
               and np.array_equal(out[90:93, 75:79], erased[90:93, 75:79]))

        # A tiny overlapping crop at the page edge: both kept, including ink beyond their boxes.
        script["blocks"][0]["text"] = ""
        orig, _ = page(tmp, "corner", [[0, 0, 300, 40], [295, 32, 304, 43]], [(295, 38, 309, 48)])
        with patch.object(group, "group_blocks", return_value=script["blocks"]):
            canvas, layout = letter.letter_page("corner", script)
        expect("overlapping kept blocks with clipped margins restore the complete original",
               len(layout) == 2 and np.array_equal(np.asarray(canvas), orig))
    print("keep source test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
