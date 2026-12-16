"""Exercise the actual spawned-worker pipeline and Edit Text without any model or API.

Run from a configured checkout with app\\.venv\\Scripts\\python.exe -I -X utf8 app\\tests\\windows_smoke.py.
Only the detector/OCR records and translation text are fixtures. The eraser (flat fill), workers,
lettering, archive, resume and edit paths are the application's; a device or API is never required.
"""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

APP = Path(__file__).resolve().parents[1]
PAGES = ("A:第2.png", "Capitolo è/第10.png")
INFO = b"<ComicInfo/>"
SRC = "你好世界"


def bars():
    import numpy as np
    mask = np.zeros((160, 310), dtype="uint8")
    mask[52:75, 35:118:10] = 255
    return mask


class FlatPage:
    """Supply detections and OCR at the model boundary, then run real crop and erase code."""
    def __init__(self, art, job, *args):
        assert art == "lama"
        self.job, self.flux = job, None
        self.prof, self.vram, self.vram_step = {}, {}, {}

    def read(self, clock, stem, path, **kwargs):
        import numpy as np
        from PIL import Image
        import make_crops

        d = self.job / "detect"
        d.mkdir(exist_ok=True)
        Image.fromarray(bars()).save(d / f"{stem}.glyphs.png")
        np.savez(d / f"{stem}.masks.npz")
        det = {"page": path.name, "size": [310, 160], "ogkalu": [],
               "koharu": [{"cls": "text", "box": [28, 49, 146, 78], "score": 0.9}]}
        (d / f"{stem}.json").write_text(json.dumps(det))
        boxes = make_crops.crop_page(stem, sheet=False)
        assert [b["file"] for b in boxes] == ["00.png"]
        ocr = {"00.png": {"lang": "zh", "text": SRC}}
        (self.job / "crops" / stem / "ocr_routed.json").write_text(json.dumps(ocr, ensure_ascii=False),
                                                                   encoding="utf-8")

    def erase_one(self, clock, stem, **kwargs):
        import erase
        erase.erase_page(stem, None, "lama", None, None, None, extras=False)

    def drop_server(self):
        pass

    def close(self):
        pass


def run(script, *args, data=None):
    cmd = [sys.executable, "-I", "-X", "utf8", str(script), *map(str, args)]
    result = subprocess.run(cmd, input=data, encoding="utf-8", capture_output=True, cwd=APP, timeout=120)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    return result.stdout


def unpacked(path):
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == [*PAGES, "ComicInfo.xml"], z.namelist()
        assert z.read("ComicInfo.xml") == INFO
        return [z.read(file) for file in PAGES]


def check(root):
    from PIL import Image

    inputs, job, output = root / "volume 原.cbz", root / "job №1", root / "volume 原.en.cbz"
    script = root / "已翻译.json"
    lines = {"p001": "Hello!", "p002": "Bye!"}
    entries = {s: {"lang": "en", "blocks": [{"files": ["00.png"], "src": SRC, "text": text}]}
               for s, text in lines.items()}
    script.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    image = Image.fromarray(255 - bars()).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    with zipfile.ZipFile(inputs, "w") as z:
        for name in reversed(PAGES):  # exercise natural ordering of Unicode names inside a subfolder
            z.writestr(name, buf.getvalue())
        z.writestr("ComicInfo.xml", INFO)
    args = [inputs, "--job", job, "-o", output, "--workers", "2", "--private", "--script", script]
    for resume in (False, True):
        # A separate process also exercises private console redirection; resume has no test doubles.
        stdout = run(APP / "pipeline.py", *args, "--resume") if resume else run(__file__, "--fresh", *args)
        assert "volume 原" not in stdout and SRC not in stdout
        assert (job / "progress" / "_complete").read_text(encoding="utf-8") == str(output)
        timing = json.loads((job / "timing.json").read_text(encoding="utf-8"))["summary"]
        assert timing["resumed"] is resume and timing["workers"] == timing["pages"] == 2, timing
        assert not (timing["failed"] or timing["kept_untranslated"] or timing["usage"]["requests"]), timing
        assert json.loads((job / "translation.json").read_text(encoding="utf-8")) == entries
        pages = unpacked(output)
        if resume:
            assert pages == first, "resuming changed the lettered pages"
        else:
            first = pages
            assert first[0] != first[1]  # the only difference is the translated text
        for stem, data in zip(lines, pages, strict=True):
            with Image.open(job / "erase" / f"{stem}.ours.png") as clean:
                assert clean.getpixel((35, 60)) == (255, 255, 255), "bar was not erased"
            assert data == (job / "final" / f"{stem}.png").read_bytes()
            assert data != buf.getvalue()
    # Prior Windows builds stripped the drive-like prefix. Edit the legacy CBZ:
    # replace its old member (not an appended second copy), restoring the exact name.
    with zipfile.ZipFile(output, "w") as z:
        z.writestr("第2.png", first[0])
        z.writestr(PAGES[1], first[1])
        z.writestr("ComicInfo.xml", INFO)
    changes = {"set": {"00.png": {"text": "Caffè!", "src": SRC}}}
    response = run(APP / "reletter.py", "page", job, "p001", output, data=json.dumps(changes, ensure_ascii=False))
    result = json.loads(response)
    assert result["fixes"] == 1 and result["balloons"][0]["blocks"][0]["fix"] == "Caffè!"
    revised = unpacked(output)
    assert first[0] != revised[0] and first[1] == revised[1]
    assert revised[0] == (job / "final/p001.png").read_bytes()
    return inputs, job, output


def check_viewer(inputs, job, output):
    """Edit the same page through the actual Qt viewer and its QProcess helper, not another CLI invocation."""
    root = inputs.parent
    os.environ.update(HOME=str(root), USERPROFILE=str(root), DBUS_SESSION_BUS_ADDRESS="unix:path=/nonexistent",
                      QT_QPA_PLATFORM="windows" if os.name == "nt" else "offscreen")
    sys.path.insert(0, str(APP))
    import cli
    import edits
    import gui

    gui.deepseek_key = lambda: False
    gui.provider = lambda: {"host": "api.deepseek.com"}
    app = gui.QtWidgets.QApplication(["s-translator"])
    assert app.platformName() == os.environ["QT_QPA_PLATFORM"], app.platformName()
    # Put the job where the GUI normally discovers it, using the checksum of the original archive.
    jobs = root / "jobs"
    jobs.mkdir()
    job = job.rename(cli.job_dir(jobs, inputs.name, [inputs], "fast", True))
    window = gui.Main(root / "state.json", jobs)
    window.tell = lambda message: sys.exit(message)  # don't hang CI on a modal dialog
    window.show()
    window.options.set({"private": True, "offline": True})
    window.add_inputs([str(inputs)])
    chapter, = window.chapters
    assert chapter.state == gui.EXISTS and chapter.out == output
    window.select(chapter)
    window.open_viewer(0)
    viewer = window.viewer

    def wait(what, ready):
        deadline = time.monotonic() + 45
        while not ready():
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError(f"{what}: {viewer.edit.toolTip()} / {viewer.editor.status.text()}")
            time.sleep(0.02)

    before = unpacked(output)
    wait("Edit text", viewer.edit.isEnabled)
    viewer.edit.click()
    wait("load balloons", lambda: viewer.helper is None and len(viewer.balloons) == 1)
    viewer.step_balloon(1)
    (block, field), = viewer.editor.fields
    assert field.toPlainText() == block["fix"] == "Caffè!"
    field.setPlainText("Olá!")
    viewer.editor.go.click()
    wait("letter again", lambda: viewer.helper is None and "updated" in viewer.editor.status.text())
    assert edits.load(job)["p001"][block["key"]] == {"text": "Olá!", "src": SRC}
    after = unpacked(output)
    assert after[0] != before[0] and after[1] == before[1]
    assert after[0] == (job / "final/p001.png").read_bytes()
    viewer.close()
    window.close()
    print(f"ok: Qt Edit Text ({app.platformName()}), UTF-8 reletter and one-page archive update")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fresh"]:
        sys.path.insert(0, str(APP))
        import pipeline
        pipeline.GpuLane = FlatPage
        sys.exit(pipeline.main(sys.argv[2:]))
    os.environ.pop("PIPELINE_KILL_AT", None)
    os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="s-translator 漫画 ") as tmp:
        check_viewer(*check(Path(tmp).resolve()))
    print("ok: Unicode CBZ, flat erase, two spawned workers, resume, UTF-8 edits and metadata")
