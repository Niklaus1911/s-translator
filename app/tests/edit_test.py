"""Fixing a translation by hand (edits.py, reletter.py, the page viewer's Edit text), without the GPU or DeepSeek, on
a copy of a finished job of samples/color/pages (lettering needs a real job's detection, crops and erased pages; the
stand-in pipeline makes none). Checks:

- the viewer's Edit text: a click picks a balloon, Letter again letters the page with the new English (only that
  page changes in the .en.cbz), the fix is kept in edits.json, and Back to the machine translation gives the page
  back byte for byte;
- the pipeline keeps a fix when it translates again (here from the job's own translation, --script, so no
  DeepSeek): the fixed page differs, every other page is byte for byte the same, the script stays the machine's.

Run from app/ with the venv (PyQt6 from PyPI):   .venv/bin/python -I tests/edit_test.py [FINISHED_JOB]
Without FINISHED_JOB it looks for one under app/out/ without fixes: a private fast run of samples/color/pages (the
desktop app's default; the checks below expect its numbered pages, p001...) made with the reader and eraser as they
are now (pipeline.STEP_REVS: an older job would be read or erased again when the pipeline resumes it, on the GPU);
when there is none it says SKIPPED and exits 77, so a skip never reads as a pass. The copy it works on is first
lettered again by the letterer as it is now, so a change to the lettering doesn't make the job stale. About a
minute."""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
os.environ["QT_QPA_PLATFORM"] = "offscreen"
# (off the desktop's session bus: the test's windows put no progress on the taskbar's s-translator icon and
# send no notifications)
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"
sys.path.insert(0, str(APP))
import gui  # noqa: E402
from gui import QtCore, QtWidgets  # noqa: E402
import cli  # noqa: E402
import edits  # noqa: E402
import pipeline  # noqa: E402
import runtime_os  # noqa: E402

DEMO = APP.parent / "samples" / "color" / "pages"  # Pepper&Carrot, CC BY 4.0
TMP = APP / "out" / "gui" / "edit_tmp"
FIX = "Fixed by hand."  # (as long as a line usually is: a much longer one can move the chapter's text size, a
#  median over the pages, and then the pipeline letters every page anew; with 4 pages, page 1 is in that median)


def find_job():
    sha = cli.sha256_of([DEMO])
    for f in sorted((APP / "out").rglob("job.json")):
        job = f.parent
        if TMP in job.parents or (job / edits.FILE).exists():
            continue  # (a copy an earlier run of this test left; a job with fixes already in it)
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("sha256") == sha and (job / "progress" / "_complete").exists() and (job / "letter").is_dir() \
                and meta.get("options", {}).get("art") == "lama" and meta["options"].get("private") \
                and meta.get("revs") == pipeline.STEP_REVS:  # (an older reader's or eraser's job would be read or
            return job                                        # erased again when resumed: a GPU job, other pages)
    return None


def wait(app, what, pred, timeout=60, info=lambda: ""):
    end = time.time() + timeout
    while not pred():
        if time.time() > end:
            raise AssertionError(f"timed out waiting for: {what} {info()}")
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.02)


def main(argv):
    src = Path(argv[0]).resolve() if argv else find_job()
    if src is None:  # (exit 77, the usual "skipped": a skipped test must not read as a passed one)
        print("edit_test: SKIPPED, nothing was checked: no private fast job of samples/color/pages without fixes under "
              "app/out/, made by the reader and eraser as they are now (run s-translator --private or the app on it "
              "once, or give a job folder)")
        return 77
    if json.loads((src / "job.json").read_text(encoding="utf-8")).get("revs") != pipeline.STEP_REVS:
        print(f"edit_test: SKIPPED, nothing was checked: {src} was made by an older reader or eraser; resumed, it "
              "would be read or erased again on the GPU")
        return 77
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    private = json.loads((src / "job.json").read_text(encoding="utf-8"))["options"]["private"]
    job = cli.job_dir(TMP / "jobs", DEMO.name, [DEMO], "fast", private)  # (where the app looks for it)
    shutil.copytree(src, job)
    # the copy is lettered again by the letterer as it is now (from the job's own translation, --script: no GPU, no
    # DeepSeek). Every check below compares bytes: a job lettered by an older letterer failed them on each page the
    # letterer has come to set differently since
    script0 = TMP / "script0.json"
    shutil.copy(next(f for f in (job / "translation_final.json", job / "translation.json") if f.exists()), script0)
    fresh = subprocess.run(
        [str(cli.PY), *runtime_os.PY_FLAGS, str(APP / "pipeline.py"), str(DEMO), "--job", str(job), "--resume", "--retranslate",
         "--script", str(script0), "--mode", "fast", "-o", str(TMP / "fresh.en.cbz")]
        + (["--private"] if json.loads((job / "job.json").read_text(encoding="utf-8"))["options"].get("private") else []),
        cwd=APP, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert fresh.returncode == 0, fresh.stdout[-2000:] + fresh.stderr[-2000:]
    out = TMP / f"{DEMO.name}.en.cbz"
    with zipfile.ZipFile(out, "w") as z:  # an .en.cbz as the pipeline writes it, from the job's own pages
        for p in json.loads((job / "job.json").read_text(encoding="utf-8"))["pages"]:
            f = next((job / "final").glob(f"{p['stem']}.*"))
            z.write(f, Path(p["name"]).with_suffix(f.suffix).as_posix())
    before = {n: zipfile.ZipFile(out).read(n) for n in zipfile.ZipFile(out).namelist()}
    p1 = next((job / "final").glob("p001.*"))
    p1_before = p1.read_bytes()

    app = QtWidgets.QApplication([sys.argv[0]])
    told = []
    QtWidgets.QMessageBox.information = staticmethod(lambda parent, title, text, *a: told.append(text))
    win = gui.Main(TMP / "gui.json", TMP / "jobs")
    win.show()
    win.options.set({**gui.DEFAULT_OPTS, "private": json.loads((job / "job.json").read_text(encoding="utf-8"))["options"]["private"],
                     "out_dir": str(TMP)})
    other = TMP / "other"
    shutil.copytree(DEMO, other)
    (other / "note.txt").write_text("another chapter")
    private = json.loads((job / "job.json").read_text(encoding="utf-8"))["options"]["private"]
    job_b = cli.job_dir(TMP / "jobs", "other", [other], "fast", private)
    shutil.copytree(job, job_b)
    shutil.copy(out, TMP / "other.en.cbz")
    win.add_inputs([str(DEMO), str(other)])
    ch, ch_b = win.chapters
    assert ch.state == gui.EXISTS and ch.out == out, (ch.state, ch.out)
    wait(app, "the chapter's job folder", lambda: win.job_of(ch) == job)

    # the viewer on page 1, Edit text: the balloons are drawn, a click picks one
    win.select(ch)
    win.open_viewer(0)
    v = win.viewer
    wait(app, "page 1 lettered", lambda: v.key is not None and Path(v.key[-1][0]).parent.name == "final")
    assert v.edit.isEnabled(), v.edit.toolTip()
    v.edit.setChecked(True)
    wait(app, "the balloons", lambda: len(v.balloons) > 0 and v.helper is None)
    assert not any(b.isEnabled() for b in v.versions.values())  # (editing shows the lettered page only)
    b0 = v.balloons[0]
    x0, y0, x1, y1 = b0["box"]
    click = QtCore.QPointF((x0 + x1) / 2 * v.scale, (y0 + y1) / 2 * v.scale)
    v.select_at(click)
    assert v.sel == 0 and v.editor.balloon is b0 and len(v.editor.fields) == 1
    (blk, ed), = v.editor.fields
    assert ed.toPlainText() == blk["machine"] and blk["fix"] is None
    app.processEvents()  # (the panel's new fields show on the event loop's next pass)
    v.grab().save(str(APP / "out" / "gui" / "edit-1-picked.png"))
    # the outline runs around the English as it is set on the page, not around the source text's box: every
    # lettered balloon has the letterer's text box, and this balloon's letters are all inside its outline
    import numpy as np
    from PIL import Image
    assert all(b.get("text_box") for b in v.balloons if b["kind"] != "source-kept"), v.balloons
    # (a page lettered before the letterer recorded it has none: the source text's box, as before)
    assert v.outline({"box": [1, 2, 3, 4], "text_box": None}) == [1, 2, 3, 4] == v.outline({"box": [1, 2, 3, 4]})
    tx0, ty0, tx1, ty1 = v.outline(b0)
    assert (tx0, ty0, tx1, ty1) != tuple(b0["box"]), b0
    lettered = np.asarray(Image.open(p1).convert("RGB")).astype(int)
    erased = np.asarray(Image.open(job / "erase" / "p001.ours.png").convert("RGB")).astype(int)
    ys, xs = np.nonzero(np.abs(lettered - erased).max(2)[max(0, y0 - 60):y1 + 60, max(0, x0 - 60):x1 + 60] > 120)
    xs, ys = xs + max(0, x0 - 60), ys + max(0, y0 - 60)  # this balloon's letters (its neighbours are farther off)
    near = (xs >= tx0 - 60) & (xs < tx1 + 60) & (ys >= ty0 - 60) & (ys < ty1 + 60)
    held = (xs >= tx0) & (xs < tx1) & (ys >= ty0) & (ys < ty1)
    assert near.sum() > 200 and held[near].mean() > 0.98, (int(near.sum()), float(held[near].mean()), b0)
    in_box = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
    assert in_box[near].mean() < held[near].mean(), "the source text's box held the English as well as the outline"

    # new English, Letter again, and on to page 2 while it letters: page 2 never shows page 1's balloons, and
    # nothing is picked there by itself; page 1 changes (in the job and the .en.cbz), nothing else does
    ed.setPlainText(FIX)
    v.letter_again()
    assert v.helper is not None
    v.step(1)
    assert v.balloons == [] and v.editor.balloon is None and v.sel is None
    wait(app, "page 1 lettered again", lambda: "updated" in v.editor.status.text(),
         info=lambda: f"(the panel says: {v.editor.status.text()!r})")
    wait(app, "page 2's balloons", lambda: v.balloons and v.balloons_for == (str(job), "p002") and v.helper is None)
    assert v.sel is None and v.editor.balloon is None
    v.step(-1)
    wait(app, "page 1's balloons again", lambda: v.balloons and v.balloons_for == (str(job), "p001") and v.helper is None)
    fixes = edits.load(job)
    assert fixes["p001"][blk["key"]] == {"text": FIX, "src": blk["src"]}, fixes
    assert p1.read_bytes() != p1_before
    after = {n: zipfile.ZipFile(out).read(n) for n in zipfile.ZipFile(out).namelist()}
    assert list(after) == list(before) and [n for n in before if before[n] != after[n]] == [p1_name(job)]
    assert v.balloons[0]["blocks"][0]["fix"] == FIX and ch.fixes == 1 and "1 fix of yours" in win.detail(ch)
    wait(app, "the viewer shows the new page", lambda: v.key is not None and v.key[-1][2] == gui.stamp(str(p1)))
    v.grab().save(str(APP / "out" / "gui" / "edit-2-lettered.png"))

    # an empty English is refused; Back to the machine translation gives page 1 back byte for byte
    v.select_at(click)
    v.editor.fields[0][1].setPlainText("  ")
    v.letter_again()
    assert "has no English" in v.editor.status.text() and v.helper is None
    v.select_at(click)
    v.undo_fix()
    wait(app, "page 1 back to the machine translation", lambda: v.helper is None and "updated" in v.editor.status.text(),
         info=lambda: f"(the panel says: {v.editor.status.text()!r})")
    assert edits.load(job) == {} and not (job / "edits.json").exists() and ch.fixes == 0
    assert p1.read_bytes() == p1_before
    assert {n: zipfile.ZipFile(out).read(n) for n in zipfile.ZipFile(out).namelist()} == before

    # several balloons changed, then one Letter again: one lettering (one rewrite of the .en.cbz), both fixes kept;
    # then both back to the machine's English in one go
    calls = []
    real_run = v.run_helper
    v.run_helper = lambda args, *a, **k: (calls.append(args[0]), real_run(args, *a, **k))[1]
    b1 = v.balloons[1]
    x0b, y0b, x1b, y1b = b1["box"]
    click1 = QtCore.QPointF((x0b + x1b) / 2 * v.scale, (y0b + y1b) / 2 * v.scale)
    v.select_at(click)
    v.editor.fields[0][1].setPlainText(FIX)
    v.select_at(click1)
    v.editor.fields[0][1].setPlainText("A second fix.")
    v.select_at(click)
    assert v.editor.fields[0][1].toPlainText() == FIX and "2 balloons changed" in v.editor.status.text()
    v.step_balloon(1)  # the next balloon and back, the drafts kept; from the first back round to the last
    assert v.sel == 1 and v.editor.fields[0][1].toPlainText() == "A second fix."
    v.step_balloon(-1)
    assert v.sel == 0 and v.editor.fields[0][1].toPlainText() == FIX
    v.step_balloon(-1)
    assert v.sel == len(v.balloons) - 1 and v.editor.title.text() == f"Balloon {len(v.balloons)} of {len(v.balloons)}"
    v.select_at(click)
    v.letter_again()
    wait(app, "page 1 with both fixes", lambda: v.helper is None and "updated" in v.editor.status.text(),
         info=lambda: f"(the panel says: {v.editor.status.text()!r})")
    assert calls == ["page"], calls
    assert set(edits.load(job)["p001"]) == {blk["key"], b1["blocks"][0]["key"]} and ch.fixes == 2
    v.select_at(click)
    v.editor.fields[0][1].setPlainText(blk["machine"])
    v.select_at(click1)
    v.editor.fields[0][1].setPlainText(b1["blocks"][0]["machine"])
    v.letter_again()
    wait(app, "page 1 back", lambda: v.helper is None and "updated" in v.editor.status.text())
    assert calls == ["page", "page"] and edits.load(job) == {} and p1.read_bytes() == p1_before
    v.run_helper = real_run

    # English typed on chapter A's page stays A's: chapter B's page 1 (same stem, same crop names) shows its own
    # balloons and its own English
    v.select_at(click)
    v.editor.fields[0][1].setPlainText("Only for chapter A.")
    win.select(ch_b)
    win.open_viewer(0)
    wait(app, "chapter B's balloons", lambda: v.balloons and v.balloons_for == (str(job_b), "p001")
         and v.helper is None, info=lambda: f"(balloons for {v.balloons_for})")
    v.select_at(click)
    assert v.editor.fields[0][1].toPlainText() == blk["machine"], v.editor.fields[0][1].toPlainText()
    assert (str(job), "p001") in v.drafts and (str(job_b), "p001") not in v.drafts
    win.select(ch)
    win.open_viewer(0)
    wait(app, "chapter A's balloons again", lambda: v.balloons and v.balloons_for == (str(job), "p001")
         and v.helper is None)
    v.select_at(click)
    assert v.editor.fields[0][1].toPlainText() == "Only for chapter A."
    # Edit text off and on keeps it; closing the viewer with it asks first (Keep editing / Discard)
    v.edit.setChecked(False)
    v.edit.setChecked(True)
    wait(app, "the balloons", lambda: v.balloons and v.helper is None)
    v.select_at(click)
    assert v.editor.fields[0][1].toPlainText() == "Only for chapter A."
    answer = {"text": "Keep editing"}
    exec_, clicked = QtWidgets.QMessageBox.exec, QtWidgets.QMessageBox.clickedButton
    asked = []
    QtWidgets.QMessageBox.exec = lambda box: (asked.append(box.text()), 0)[1]
    QtWidgets.QMessageBox.clickedButton = lambda box: next(x for x in box.buttons() if x.text() == answer["text"])
    v.close()
    assert v.isVisible() and v.drafts
    # Back to the machine translation is about this balloon only: a draft on another balloon stays a draft
    v.editor.fields[0][1].setPlainText(blk["machine"])  # (balloon 1 unchanged again)
    v.select_at(click1)
    v.editor.fields[0][1].setPlainText("Balloon 2, a draft.")
    v.select_at(click)
    v.editor.fields[0][1].setPlainText(FIX)
    v.letter_again()  # (balloon 1 gets a fix; balloon 2's draft goes too: Letter again letters all)
    wait(app, "both lettered", lambda: v.helper is None and "updated" in v.editor.status.text())
    v.select_at(click1)
    v.editor.fields[0][1].setPlainText("Balloon 2, changed again.")
    v.select_at(click)
    v.undo_fix()
    wait(app, "balloon 1 back", lambda: v.helper is None and "updated" in v.editor.status.text())
    fixes = edits.load(job)["p001"]
    assert blk["key"] not in fixes and fixes[b1["blocks"][0]["key"]]["text"] == "Balloon 2, a draft.", fixes
    assert v.drafts[(str(job), "p001")][b1["blocks"][0]["key"]][1] == "Balloon 2, changed again."
    # a balloon left without English is named, and picked
    v.select_at(click1)
    v.editor.fields[0][1].setPlainText("")
    v.select_at(click)
    v.letter_again()
    assert "Balloon 2 has no English" in v.editor.status.text() and v.sel == 1 and v.helper is None
    # a machine English ending in a space isn't a change
    assert blk["key"] not in v.drafts.get((str(job), "p001"), {})
    v.balloons[0]["blocks"][0]["machine"] += " "
    v.select_at(click)
    v.capture()
    assert blk["key"] not in v.drafts.get((str(job), "p001"), {}), v.drafts
    # removing the chapter on show asks nothing (chapter A's drafts stay, for the question when closing), and its
    # own drafts go with it
    win.select(ch_b)
    win.open_viewer(0)
    wait(app, "chapter B's balloons", lambda: v.balloons and v.balloons_for == (str(job_b), "p001")
         and v.helper is None)
    v.select_at(click)
    v.editor.fields[0][1].setPlainText("Only for chapter B.")
    v.capture()
    n_asked = len(asked)
    win.remove(ch_b)
    assert not v.isVisible() and len(asked) == n_asked and (str(job), "p001") in v.drafts, (asked, v.drafts)
    assert not any(k[0] == str(job_b) for k in v.drafts), v.drafts
    win.select(ch)
    win.open_viewer(0)
    wait(app, "chapter A's balloons again", lambda: v.balloons and v.balloons_for == (str(job), "p001")
         and v.helper is None)
    # Discard: the question says where the drafts are; the viewer closes, the drafts go; then the fix of balloon 2
    # is dropped again for what follows
    answer["text"] = "Discard"
    v.close()
    assert ch.label in asked[-1] and "page 1)" in asked[-1], asked[-1]
    assert not v.isVisible() and not v.drafts
    QtWidgets.QMessageBox.exec, QtWidgets.QMessageBox.clickedButton = exec_, clicked
    win.open_viewer(0)
    wait(app, "the balloons", lambda: v.balloons and v.helper is None and v.balloons_for == (str(job), "p001"))
    v.select_at(click1)
    v.undo_fix()
    wait(app, "balloon 2 back", lambda: v.helper is None and "updated" in v.editor.status.text())
    assert edits.load(job) == {} and p1.read_bytes() == p1_before

    # English typed on a balloon that has no fix: Back to the machine translation takes it back, with no lettering
    pid = (str(job), "p001")
    calls = []
    real_run = v.run_helper
    v.run_helper = lambda args, *a, **k: (calls.append(args[0]), real_run(args, *a, **k))[1]
    v.select_at(click)
    assert not v.editor.undo.isEnabled()
    v.editor.fields[0][1].setPlainText("Typed, then taken back.")
    assert v.editor.undo.isEnabled()
    v.undo_fix()
    assert calls == [] and pid not in v.drafts and v.editor.fields[0][1].toPlainText() == blk["machine"], calls
    v.run_helper = real_run
    # a closed viewer opened again on the same page asks for its balloons again (the chapter may have been
    # translated again meanwhile)
    v.close()
    v.balloons = json.loads(json.dumps(v.balloons))
    v.balloons[0]["blocks"][0]["machine"] = "Stale."
    win.open_viewer(0)
    wait(app, "the balloons asked again", lambda: v.balloons and v.helper is None
         and v.balloons[0]["blocks"][0]["machine"] == blk["machine"])
    # new options give the chapter another job: what was typed for the old one goes, and the owner is told (once).
    # A chapter that hasn't run here follows the panel at once (follow_settings)...
    v.select_at(click)
    v.editor.fields[0][1].setPlainText("Typed for the fast job.")
    v.capture()
    win.select(ch)
    win.options.think.setChecked(True)  # (the same job: what was typed stays)
    win.apply_selected()
    assert pid in v.drafts and ch.opts["think"], v.drafts
    win.options.think.setChecked(False)
    n = len(told)
    win.options.quality.setChecked(True)
    assert not v.drafts and v.balloons_for is None and ch.opts["mode"] == "quality" and len(told) == n + 1 \
        and "dropped" in told[-1], (v.drafts, ch.opts, told[n:])
    win.apply_selected()
    win.options.fast.setChecked(True)
    assert len(told) == n + 1, told[n:]
    wait(app, "the job found again", lambda: win.job_of(ch) is not None)
    assert ch.job == job and ch.opts["mode"] == "fast", (ch.job, ch.opts)
    wait(app, "the balloons", lambda: v.balloons and v.helper is None and v.balloons_for == pid)
    # ...one that has run keeps its settings (its job was made with them) until Use for the selected chapters
    ch.log.append("--- (as if it had run here)")
    v.select_at(click)
    v.editor.fields[0][1].setPlainText("Typed for the fast job.")
    v.capture()
    win.options.quality.setChecked(True)
    assert pid in v.drafts and ch.opts["mode"] == "fast" and len(told) == n + 1, (v.drafts, ch.opts, told[n:])
    win.apply_selected()
    assert not v.drafts and v.balloons_for is None and ch.opts["mode"] == "quality" and len(told) == n + 2 \
        and "dropped" in told[-1], (v.drafts, ch.opts, told[n:])
    win.options.fast.setChecked(True)
    win.apply_selected()
    ch.log.pop()
    wait(app, "the job found again", lambda: win.job_of(ch) is not None)
    assert ch.job == job and ch.opts["mode"] == "fast" and len(told) == n + 2, (ch.job, ch.opts, told[n:])
    wait(app, "the balloons", lambda: v.balloons and v.helper is None and v.balloons_for == pid)

    # the job in use (the pipeline holds its lock): the balloon lookup says so, and finds them once it is free
    held = open(job.with_name(job.name + ".lock"), "a+b")
    runtime_os.lock(held)
    calls = []
    real_run = v.run_helper
    v.run_helper = lambda args, *a, **k: (calls.append(args[0]), real_run(args, *a, **k))[1]
    v.edit.setChecked(False)
    v.edit.setChecked(True)
    wait(app, "the lookup refused", lambda: "in use" in v.editor.status.text(),
         info=lambda: f"(the panel says: {v.editor.status.text()!r})")
    t_busy = time.time()
    while time.time() - t_busy < 3:  # (a busy job is checked in the app: no helper process is started)
        app.processEvents()
        time.sleep(0.05)
    assert v.balloons == [] and calls == [], calls
    v.run_helper = real_run
    held.close()
    wait(app, "the balloons, looked for again", lambda: len(v.balloons) > 0, timeout=20)

    # English typed before the page was translated again (its machine English changed) is dropped when the page's
    # balloons load, and the panel says so
    pid = (str(job), "p001")
    v.drafts[pid] = {blk["key"]: (dict(blk, machine="An older translation."), "Typed on the old one.")}
    v.edit.setChecked(False)
    v.edit.setChecked(True)
    wait(app, "the stale draft dropped", lambda: v.balloons and v.helper is None and pid not in v.drafts)
    assert "translated again" in v.editor.status.text(), v.editor.status.text()

    # a damaged .en.cbz: re-lettering fails and changes nothing (the job's page, its layout, the fixes), leaving no
    # temp file
    good_cbz = out.read_bytes()
    out.write_bytes(b"not a zip at all")
    lay_before = (job / "letter" / "p001.layout.json").read_bytes()
    change = json.dumps({"set": {blk["key"]: {"text": FIX, "src": blk["src"]}}}).encode()
    r = reletter("page", job, "p001", out, stdin=change)
    assert r.returncode != 0 and "BadZipFile" in r.stderr, r.stderr[-300:]
    assert p1.read_bytes() == p1_before and (job / "letter" / "p001.layout.json").read_bytes() == lay_before
    assert not (job / "edits.json").exists() and out.read_bytes() == b"not a zip at all"
    assert not [f.name for f in [*(job / "final").iterdir(), *(job / "letter").iterdir(), *TMP.iterdir()]
                if ".tmp" in f.name or f.name.endswith(".part")]
    out.write_bytes(good_cbz)

    # the fixes are saved before anything is replaced: when edits.json can't be written, the CBZ and the job's page
    # stay as they were
    (job / "edits.json").mkdir()
    cbz_bytes = out.read_bytes()
    r = reletter("page", job, "p001", out, stdin=json.dumps({"set": {blk["key"]: {"text": FIX, "src": blk["src"]}}}).encode())
    denied = "PermissionError" if runtime_os.WINDOWS else "IsADirectoryError"
    assert r.returncode != 0 and denied in r.stderr, r.stderr[-300:]
    assert out.read_bytes() == cbz_bytes and p1.read_bytes() == p1_before
    (job / "edits.json").rmdir()

    # a rename after the fixes are saved fails (the job's page can't be replaced): the error says the fix is saved;
    # lettering again without it puts everything back
    aside = p1.with_name("aside" + p1.suffix)
    p1.rename(aside)
    p1.mkdir()
    (p1 / "x").write_text("x")
    r = reletter("page", job, "p001", out, stdin=json.dumps({"set": {blk["key"]: {"text": FIX, "src": blk["src"]}}}).encode())
    assert r.returncode != 0 and "the fix is saved" in r.stderr.splitlines()[-1], r.stderr[-300:]
    assert edits.load(job)["p001"][blk["key"]]["text"] == FIX
    shutil.rmtree(p1)
    aside.rename(p1)
    r = reletter("page", job, "p001", out, stdin=json.dumps({"drop": [blk["key"]]}).encode())
    assert r.returncode == 0 and edits.load(job) == {} and p1.read_bytes() == p1_before, r.stderr[-300:]
    assert {n: zipfile.ZipFile(out).read(n) for n in zipfile.ZipFile(out).namelist()} == before

    # a fix whose source text has changed doesn't count; the count is checked when the chapter's job is found
    stale = {"p001": {blk["key"]: {"text": FIX, "src": blk["src"] + "?"}}}
    edits.save(job, stale)
    assert edits.count(job) == 0
    edits.save(job, {"p001": {blk["key"]: {"text": FIX, "src": blk["src"]}}})
    ch.job, ch.job_future, ch.fixes = None, None, 7
    wait(app, "the job found again", lambda: win.job_of(ch) is not None)
    assert ch.fixes == 1
    edits.save(job, {})
    ch.job, ch.job_future = None, None
    wait(app, "the job found again", lambda: win.job_of(ch) is not None)
    assert ch.fixes == 0

    # the .en.cbz moved: no editing, and reletter.py changes nothing
    out.rename(TMP / "moved.cbz")
    v.refresh()
    wait(app, "editing refused", lambda: "moved or deleted" in (v.can_edit(v.page()[0])[1] or ""), timeout=10,
         info=lambda: f"(it says: {v.can_edit(v.page()[0])[1]!r})")
    change = json.dumps({"set": {blk["key"]: {"text": FIX, "src": blk["src"]}}}).encode()
    r = reletter("page", job, "p001", out, stdin=change)
    assert r.returncode != 0 and not (job / "edits.json").exists() and p1.read_bytes() == p1_before, r.stderr
    (TMP / "moved.cbz").rename(out)
    # the job in use (the pipeline holds its lock while it runs): reletter.py says so and changes nothing
    held = open(job.with_name(job.name + ".lock"), "a+b")
    runtime_os.lock(held)
    r = reletter("page", job, "p001", out, stdin=change)
    assert r.returncode == 4 and "Busy" in r.stderr, (r.returncode, r.stderr[-500:])
    assert not (job / "edits.json").exists() and p1.read_bytes() == p1_before
    held.close()
    # a temp file a killed lettering left (and no lettered page) is no page: job_pages doesn't show it, and
    # reletter.py writes the page under its own name (the pipeline's); lettering a page again without a change
    # gives the same bytes
    p2 = next(f for f in (job / "final").glob("p002.*") if ".tmp." not in f.name)
    p2_bytes = p2.read_bytes()
    leftover = p2.with_name(p2.stem + ".tmp" + p2.suffix)
    p2.rename(leftover)
    pages = gui.job_pages(job, running=False, settle=0)
    assert "translated" not in pages[1].versions, pages[1].versions
    r = reletter("page", job, "p002", out, stdin=b"")
    assert r.returncode == 0, r.stderr[-800:]
    assert p2.read_bytes() == p2_bytes and sorted(f.name for f in (job / "final").glob("p002*")) == [p2.name]
    assert {n: zipfile.ZipFile(out).read(n) for n in zipfile.ZipFile(out).namelist()} == before
    # a page without a size of its own (every balloon kept its original text) gets the chapter's, scaled for its
    # resolution as the pipeline scales it
    lay_f = job / "letter" / "p001.layout.json"
    lay = json.loads(lay_f.read_text(encoding="utf-8"))
    own = next(x["page_size"] for x in lay if x.get("page_size"))
    lay_f.write_text(json.dumps([{k: x[k] for k in x if k != "page_size"} for x in lay]))
    size = subprocess.run([str(cli.PY), *runtime_os.PY_FLAGS, "-c", "import sys, json; from pathlib import Path; sys.path.insert(0, '.'); "
                           "import reletter; j = Path(sys.stdin.read()); reletter.setup(j); "
                           "print(json.dumps(reletter.chapter_size(j, 'p001')))"], input=str(job), cwd=APP,
                          capture_output=True, text=True, encoding="utf-8")
    lay_f.write_text(json.dumps(lay, indent=1))
    assert size.returncode == 0 and abs(json.loads(size.stdout.split()[-1]) - own) <= 0.15, (own, size.stdout,
                                                                                               size.stderr[-500:])
    v.close()
    win.close()

    # the pipeline keeps the fix when it translates again (--script: the job's own translation, no DeepSeek)
    script = TMP / "script.json"
    final_f = job / "translation_final.json"
    shutil.copy(final_f if final_f.exists() else job / "translation.json", script)
    machine = json.loads(script.read_text(encoding="utf-8"))
    edits.save(job, {"p001": {blk["key"]: {"text": FIX, "src": blk["src"]}}})
    finals = {f.name: f.read_bytes() for f in (job / "final").iterdir()}
    opts = json.loads((job / "job.json").read_text(encoding="utf-8"))["options"]
    cmd = [str(cli.PY), *runtime_os.PY_FLAGS, str(APP / "pipeline.py"), str(DEMO), "--job", str(job), "--resume", "--retranslate",
           "--script", str(script), "--mode", "fast", "-o", str(TMP / "again.en.cbz")] + \
        (["--private"] if opts.get("private") else [])
    status_before = (job / "status.json").stat().st_mtime_ns
    held = open(job.with_name(job.name + ".lock"), "a+b")  # (a re-letter in progress): the pipeline waits for it
    runtime_os.lock(held)
    proc = subprocess.Popen(cmd, cwd=APP, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    time.sleep(5)
    assert proc.poll() is None and (job / "status.json").stat().st_mtime_ns == status_before
    held.close()
    stdout, stderr = proc.communicate(timeout=600)
    assert proc.returncode == 0, stdout[-2000:] + stderr[-2000:]
    changed = [n for n, data in finals.items() if (job / "final" / n).read_bytes() != data]
    assert changed == [p1.name], changed
    kept = json.loads((job / "translation.json").read_text(encoding="utf-8"))
    assert kept == machine, "the job's script should stay the machine's translation"
    assert "p001" in edits.load(job)
    shutil.rmtree(TMP)
    print("edit_test: all checks passed")
    return 0


def reletter(*args, stdin=b""):
    """reletter.py in the venv, as the app runs it (stderr as text)."""
    r = subprocess.run([str(cli.PY), *runtime_os.PY_FLAGS, str(APP / "reletter.py"), *map(str, args)], input=stdin, cwd=APP,
                       capture_output=True, timeout=300)
    r.stderr = r.stderr.decode(errors="replace")
    return r


def p1_name(job):
    p = json.loads((job / "job.json").read_text(encoding="utf-8"))["pages"][0]
    f = next((job / "final").glob(f"{p['stem']}.*"))
    return Path(p["name"]).with_suffix(f.suffix).as_posix()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
