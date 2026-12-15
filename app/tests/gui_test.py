"""The desktop app (gui.py) end to end without the GPU: the real cli.py drives tests/fake_pipeline.py
(S_TRANSLATOR_PIPELINE) on copies of samples/color/pages, in a scratch folder under app/out/, offscreen.

Checks: adding by a drop (the command's rules: a folder, a CBZ, an unusable file, a chapter already in the list;
the drop highlight), moving chapters, the right-click menu, a second launch handing its chapters over, no DeepSeek
key, a bad glossary, two chapters translated one after the other (progress in the title), Stop and Resume (cli.py
resumes the job), Translate again (the finished job reused), waiting for the GPU lock, a page kept untranslated, a
refused input, a crash (Messages), Apply to a finished chapter, closing while a chapter runs (Stop and quit), and
the list kept between sessions (a chapter that was running comes back stopped). The Pages panel: the input's pages
before a job exists, pages updated live while it runs, a page kept untranslated; the page viewer's versions.
Screenshots go to app/out/gui/. About a minute.

Run from app/ with the venv (PyQt6 from PyPI):   .venv/bin/python -I tests/gui_test.py
It takes the GPU lock (~/s-translator-jobs/gpu.lock) as a real job does: don't run it beside one."""
import json
import re
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parent.parent
os.environ["QT_QPA_PLATFORM"] = "offscreen"
# (off the desktop's session bus: the test's windows put no progress on the taskbar's s-translator icon and
# send no notifications)
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"
os.environ["S_TRANSLATOR_PIPELINE"] = str(APP / "tests" / "fake_pipeline.py")
for k in ("FAKE_FAIL", "FAKE_REFUSE", "FAKE_CRASH"):
    os.environ.pop(k, None)
sys.path.insert(0, str(APP))
import gui  # noqa: E402
import runtime_os  # noqa: E402
from gui import QtCore, QtGui, QtNetwork, QtWidgets, Qt  # noqa: E402

SHOTS = APP / "out" / "gui"
TMP = SHOTS / "test_tmp"
DEMO = APP.parent / "samples" / "color" / "pages"  # Pepper&Carrot, CC BY 4.0
N = len(list(DEMO.iterdir()))  # its pages
os.environ["FAKE_S"] = str(0.25 * 9 / N)  # (a chapter takes as long as the 9-page one these waits were made for)


def chapter_dir(name):
    d = TMP / name
    d.mkdir()
    for f in sorted(DEMO.iterdir()):
        shutil.copy(f, d / f.name)
    (d / "order.txt").write_text(name)  # not a page: makes each copy's checksum its own
    return d


def wait(app, what, pred, timeout=90):
    end = time.time() + timeout
    while not pred():
        if time.time() > end:
            raise AssertionError(f"timed out waiting for: {what}")
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.02)


def texts_of(win):
    return [win.pages.item(r).text() for r in range(win.pages.count())]


def shot(win, name):
    win.grab().save(str(SHOTS / f"{name}.png"))


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    ch1, ch3, ch4, ch5, ch6, ch7, ch8 = (chapter_dir(n) for n in ("ch1", "ch3", "ch4", "ch5", "ch6", "ch7", "ch8"))
    gui.provider = lambda: {"host": "api.deepseek.com"}
    gui.deepseek_key = lambda: True  # the test doesn't depend on the repo's .env (the stand-in translates nothing)
    ch2 = TMP / "ch2.cbz"
    with zipfile.ZipFile(ch2, "w") as z:
        for f in sorted(DEMO.iterdir()):
            z.write(f, f.name)
    (TMP / "notes.txt").write_text("not a chapter")
    told = []
    QtWidgets.QMessageBox.information = staticmethod(lambda parent, title, text, *a: told.append(text))
    app = QtWidgets.QApplication([sys.argv[0]])
    if "Breeze" in QtWidgets.QStyleFactory.keys():
        app.setStyle("Breeze")
    QtGui.QIcon.setThemeName("breeze")
    # the app's own colours read on what they are drawn on (4.5:1), in a light theme and in Breeze Dark
    light = QtGui.QPalette()
    for role, c in (("Window", "#eff0f1"), ("Base", "#ffffff"), ("Text", "#232629"),
                    ("Highlight", "#3daee9"), ("PlaceholderText", "#707d8a")):
        light.setColor(getattr(QtGui.QPalette.ColorRole, role), QtGui.QColor(c))
    dark = QtGui.QPalette()
    for role, c in (("Window", "#202326"), ("Base", "#141618"), ("Text", "#fcfcfc"), ("WindowText", "#fcfcfc"),
                    ("Highlight", "#3daee9"), ("PlaceholderText", "#a1a9b1")):
        dark.setColor(getattr(QtGui.QPalette.ColorRole, role), QtGui.QColor(c))
    for pal in (app.palette(), light, dark):
        t = gui.Tones(pal)
        pairs = [(fg, bg) for _, bg, fg in t.state.values()] + [
            (t.on_fill, t.fill), (t.accent_text, t.tint), (t.muted, t.base), (t.chip_text, t.chip)]
        assert all(gui.contrast(a, b) >= 4.5 for a, b in pairs), [(a.name(), b.name()) for a, b in pairs]
    assert gui.Tones(dark).dark and not gui.Tones(light).dark
    state, jobs = TMP / "gui.json", TMP / "jobs"
    win = gui.Main(state, jobs)
    win.show()
    shot(win, "0-empty")

    # No real desktop notifications from tests, including Windows tray balloons.
    no_notify = patch.object(gui.Main, "notify", autospec=True)
    no_notify.start()

    # adding: a drop of a folder, a CBZ and a file that is no chapter; the same folder again
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in (ch1, ch2, TMP / "notes.txt")])
    enter = QtGui.QDragEnterEvent(QtCore.QPoint(400, 300), Qt.DropAction.CopyAction, mime, Qt.MouseButton.NoButton,
                                  Qt.KeyboardModifier.NoModifier)
    win.dragEnterEvent(enter)
    assert enter.isAccepted() and win.overlay.isVisible()
    shot(win, "0b-dragging")
    drop = QtGui.QDropEvent(QtCore.QPointF(400, 300), Qt.DropAction.CopyAction, mime, Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier)
    win.dropEvent(drop)
    a, b = win.chapters
    assert (a.label, b.label) == ("ch1", "ch2.cbz") and a.state == b.state == gui.QUEUED, win.chapters
    assert "notes.txt: not a CBZ/ZIP" in told[-1], told
    assert a.out == TMP / "ch1.en.cbz" and b.out == TMP / "ch2.en.cbz"
    assert win.add_inputs([str(ch1)]) == 0 and "already in the list" in told[-1]
    # the settings go to every chapter not started yet, at once (what the panel shows is what they run with)
    win.options.quality.setChecked(True)
    assert a.opts["mode"] == b.opts["mode"] == "quality" and "--quality" in a.command(jobs), (a.opts, b.opts)
    assert "Quality" in win.items[id(a)][1].summary(), win.items[id(a)][1].summary()
    # quality mode's quicker setting (FLUX in 3 steps): its own job folder, and nothing of it in fast mode
    assert win.options.flux3.isEnabled() and "--flux-steps=3" not in a.command(jobs), a.command(jobs)
    win.options.flux3.setChecked(True)
    assert a.opts["flux_steps"] == b.opts["flux_steps"] == 3 and "--flux-steps=3" in a.command(jobs), (a.opts, b.opts)
    assert "Quality, 3 steps" in win.items[id(a)][1].summary(), win.items[id(a)][1].summary()
    assert gui.cli.job_mode("quality", 3) == "quality3" and gui.cli.job_mode("quality") == "quality"
    win.options.fast.setChecked(True)
    assert a.opts["mode"] == b.opts["mode"] == "fast", (a.opts, b.opts)
    assert not win.options.flux3.isEnabled() and a.opts["flux_steps"] == 4, a.opts
    assert "--flux-steps=3" not in a.command(jobs) and "3 steps" not in win.items[id(a)][1].summary(), a.command(jobs)
    win.options.flux3.setChecked(False)
    # a chapter translated before it was added (its .en.cbz is there) hasn't run here either: it follows too
    x = chapter_dir("chx")
    (TMP / "chx.en.cbz").write_bytes(b"")
    win.add_inputs([str(x)])
    e = win.chapters[-1]
    assert e.state == gui.EXISTS and e.opts["mode"] == "fast", (e.state, e.opts)
    win.options.quality.setChecked(True)
    assert e.state == gui.EXISTS and "Quality" in win.items[id(e)][1].summary(), win.items[id(e)][1].summary()
    win.options.fast.setChecked(True)
    win.remove(e)
    assert win.a_start.isEnabled() and not win.a_stop.isEnabled() and not win.overlay.isVisible()

    # moving (Ctrl+Up/Down), the right-click menu, a second launch handing its chapters over
    win.select(b)
    win.move_selected(-1)
    assert win.chapters == [b, a] and win.list.item(0).data(Qt.ItemDataRole.UserRole) is b
    assert win.selected() == [b]
    win.move_selected(1)
    assert win.chapters == [a, b] and win.list.item(1).data(Qt.ItemDataRole.UserRole) is b
    texts = [x.text() for x in win.chapter_menu(a).actions() if x.text()]
    assert texts == ["Move up", "Move down", "Pages", "Messages", "Use the settings on the left", "Remove"], texts
    assert not win.chapter_menu(a).actions()[1].isEnabled()  # (the first action, Move up: a is at the top)
    name = gui.server_name(state)
    win.serve(name)
    assert win.server.isListening(), win.server.errorString()
    # A Windows pipe write may wait for the server to read it. Like a real second launch, the
    # client must not block the very event loop that needs to accept the connection.
    class Client(QtCore.QThread):
        def __init__(self, invalid=False):
            super().__init__()
            self.invalid, self.ok = invalid, False

        def run(self):
            if not self.invalid:
                self.ok = gui.hand_over(name, [str(ch6)])
                return
            sock = QtNetwork.QLocalSocket()  # a hand-over that isn't a list of paths is ignored
            sock.connectToServer(name)
            if sock.waitForConnected(2000) and sock.write(b"[1, 2]") == 6:
                self.ok = not sock.bytesToWrite() or sock.waitForBytesWritten(2000)
                sock.disconnectFromServer()

    def send(invalid=False):
        client = Client(invalid)
        client.start()
        wait(app, "the second launch", client.isFinished)
        assert client.ok

    send()
    wait(app, "the handed-over chapter", lambda: len(win.chapters) == 3)
    assert win.chapters[-1].label == "ch6"
    win.remove(win.chapters[-1])
    send(invalid=True)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    assert len(win.chapters) == 2

    # the Full log button doesn't make a chapter's whole input be read unless Messages shows
    win.set_panel(None)
    win.add_inputs([str(ch7)])
    h = win.chapters[-1]
    win.select(h)
    assert h.job_future is None
    win.set_panel("messages")
    assert h.job_future is not None
    win.set_panel("pages")
    # a job folder that couldn't be found (the input unreadable for a moment) is looked for again
    gui.JOB_RETRY_S = 0.5
    h.job, h.job_future = None, None
    # Await background file reads before moving a directory: Windows does not allow renaming open paths.
    for pool in (win.pool, win.cover_pool):
        pool.submit(lambda: None).result(timeout=10)
    for task in win.pages.pending.values():
        task.result(timeout=10)
    ch7.rename(TMP / "ch7-away")
    assert win.job_of(h) is None
    wait(app, "the failed checksum", lambda: h.job_future.done())
    assert win.job_of(h) is None and h.job_failed
    (TMP / "ch7-away").rename(ch7)
    time.sleep(0.6)
    win.job_of(h)
    wait(app, "the checksum again", lambda: win.job_of(h) is not None)
    win.remove(h)

    # no DeepSeek key: said in the settings, and Translate doesn't start; a glossary that can't be used
    gui.deepseek_key = lambda: False
    win.options._changed()
    assert win.options.nokey.isVisible()
    win.start()
    assert "DeepSeek has no key" in told[-1] and not win.active and win.current is None
    gui.deepseek_key = lambda: True
    win.options._changed()
    assert not win.options.nokey.isVisible()
    (TMP / "bad.json").write_text("[1, 2]")
    win.options.names.setText(str(TMP / "bad.json"))
    assert win.options.bad_names.isVisible() and "not a JSON object" in win.options.get()[1]
    win.options.names.setText("")
    assert not win.options.bad_names.isVisible()
    shot(win, "1-added")

    # a lettered page written again keeps its last version until the new one has settled
    j = TMP / "carry-job"
    (j / "pages").mkdir(parents=True)
    (j / "final").mkdir()
    shutil.copy(sorted(DEMO.iterdir())[0], j / "pages" / "p001.jpg")
    (j / "job.json").write_text(json.dumps({"pages": [{"stem": "p001", "name": "a.jpg", "ext": ".jpg", "file": "p001.jpg"}]}))
    shutil.copy(j / "pages" / "p001.jpg", j / "final" / "p001.jpg")
    os.utime(j / "final" / "p001.jpg", (time.time() - 5, time.time() - 5))
    (settled,) = gui.job_pages(j)
    assert settled.newest == "translated" and not settled.rewriting
    (j / "final" / "p001.jpg").write_bytes((j / "pages" / "p001.jpg").read_bytes())  # (written just now)
    (fresh,) = gui.job_pages(j)
    assert fresh.rewriting and fresh.newest == "original"
    (kept,) = gui.carry([settled], [fresh])
    assert kept.versions["translated"] == settled.versions["translated"]
    assert gui.carry([settled], None) is None  # (a job folder started over: no job.json for a moment)

    # Pages before a job exists: the input's own pages
    assert win.panel_which == "pages"
    win.select(b)
    wait(app, "ch2's input pages", lambda: win.pages.count() == N)
    assert all(win.pages.item(r).text() == f"{r + 1} · original" for r in range(N)), texts_of(win)

    # Translate, then Stop part-way through the first chapter; its pages show how far each has come
    win.select(a)
    with patch.dict(os.environ, FAKE_HOLD_BEFORE_READ=str(N)):
        win.start()
        wait(app, "ch1 reading", lambda: a.st is not None and a.st["read"] >= 3)
    wait(app, "ch1's pages, live", lambda: win.pages.count() == N and any(
        t.endswith(("erased", "…")) for t in texts_of(win)))
    assert any(win.pages.item(r).data(gui.KIND) == "working" for r in range(N))  # (outlined: the page in work)
    shot(win, "2b-pages-live")
    assert win.a_stop.isEnabled() and b.state == gui.QUEUED
    assert win.a_stop.isVisible() and not win.a_start.isVisible()  # (Translate and Stop share one place)
    card = win.items[id(a)][1]
    wait(app, "ch1's steps on its row", lambda: not card.meter.isHidden() and card.meter.live)
    wait(app, "ch1's cover", lambda: card.cover_img is not None and not card.cover_img.isNull())
    assert win.a_prog.isVisible() and win.prog_pct.text().endswith("%")
    assert a.left is None or a.left > 0
    wait(app, "progress in the title", lambda: re.match(r"\d+% · ch1 — s-translator$", win.windowTitle()))
    shot(win, "2-running")
    win.stop()
    wait(app, "ch1 stopped", lambda: a.state == gui.STOPPED)
    assert b.state == gui.QUEUED and not win.active and win.current is None
    read = len(list((a.job / "progress").glob("*.read")))
    assert 0 < read < N, read
    assert any(ln.startswith("stopped.") for ln in a.log), a.log
    assert a.note == "Resume continues where it stopped.", a.note
    meter = win.items[id(a)][1].meter  # how far it came: the row's four steps, grey now
    assert not meter.isHidden() and meter.counts == a.counts and a.counts[:2] == [N, a.st["read"]], a.counts
    assert not meter.live and win.a_start.isVisible() and not win.a_stop.isVisible()
    # the killed job left its lanes' marks (for --resume): a stopped chapter shows no page as being worked on
    assert (a.job / "progress" / "_current.gpu").exists()
    win.select(a)
    a.scan = None
    wait(app, "ch1's pages, stopped", lambda: win.pages.count() == N and not any(
        win.pages.item(r).data(gui.KIND) == "working" or win.pages.item(r).text().endswith("…") for r in range(N)))
    shot(win, "3-stopped")

    # Resume: cli.py resumes the job; then the second chapter runs by itself
    win.on_action(a, "resume")
    wait(app, "both done", lambda: a.state == gui.DONE and b.state == gui.DONE)
    assert any("resuming where it stopped" in ln for ln in a.log), a.log
    for ch in (a, b):
        with zipfile.ZipFile(ch.out) as z:
            assert len(z.namelist()) == N, z.namelist()
        assert ch.note.startswith(f"{N} pages in"), ch.note
    assert win.current is None and not win.active and win.windowTitle() == "s-translator"
    win.select(a)
    wait(app, "ch1's pages translated", lambda: texts_of(win) == [f"{r + 1} · translated" for r in range(N)])
    wait(app, "ch1's thumbnails", lambda: all(win.pages.want.get(r) in win.pages.cache for r in range(N)))
    assert win.panel_title.text() == f"ch1 · {N} pages · all translated", win.panel_title.text()
    lst, pan = win.vsplit.sizes()
    assert pan >= 240 and lst >= sum(win.list.sizeHintForRow(r) for r in range(2)), (lst, pan)  # (sized to the list)
    shot(win, "4-done")

    # the page viewer: the newest version, any other by hand (kept from page to page), Space compares
    win.open_viewer(2)
    v = win.viewer
    assert v.isVisible() and v.where.text() == f"Page 3 of {N}" and all(x.isEnabled() for x in v.versions.values())
    assert v.versions["translated"].isChecked() and Path(v.key[-1][0]).parent.name == "final", v.key
    shot(v, "4c-viewer")
    v.side.setChecked(True)  # the original on the left, the translation on the right
    assert [Path(k[0]).parent.name for k in v.key] == ["pages", "final"], v.key
    one = gui.load_image(v.key[0])
    assert v.img.width() > 2 * one.width() - 5 and v.img.height() == one.height()
    shot(v, "4d-viewer-side")
    v.side.setChecked(False)
    dbl = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonDblClick, QtCore.QPointF(5, 5), QtCore.QPointF(5, 5),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(v.pic, dbl)
    assert not v.fit.isChecked()  # (full size)
    QtWidgets.QApplication.sendEvent(v.pic, dbl)
    assert v.fit.isChecked()
    v.pin("original")
    assert Path(v.key[-1][0]).parent.name == "pages" and v.versions["original"].isChecked()
    v.step(1)
    assert v.where.text() == f"Page 4 of {N}" and v.versions["original"].isChecked() and win.pages.currentRow() == 3
    v.compare()
    assert v.versions["translated"].isChecked()
    v.close()

    # no notification while a window of the app is the one being looked at (the page viewer too)
    no_notify.stop()
    with (patch.object(gui.QtWidgets.QApplication, "activeWindow") as active,
          patch.object(gui.QtWidgets, "QSystemTrayIcon") as tray,
          patch.object(gui.shutil, "which", return_value="notify-send"),
          patch.object(QtCore.QProcess, "startDetached") as start):
        active.return_value = win.viewer
        win.notify(a)
        start.assert_not_called()
        tray.return_value.showMessage.assert_not_called()
        active.return_value = None
        win.notify(a)
        if runtime_os.WINDOWS:
            tray.return_value.showMessage.assert_called_once()
            start.assert_not_called()
            win.tray = None
        else:
            assert start.call_count == 1 and start.call_args.args[0] == "notify-send"
    no_notify.start()

    # without a DeepSeek key, Translate again (like Resume) doesn't start either
    gui.deepseek_key = lambda: False
    win.on_action(a, "again")
    assert "DeepSeek has no key" in told[-1] and win.current is None and not win.active and a.state == gui.QUEUED
    gui.deepseek_key = lambda: True

    # Translate again: the finished job is reused (cli.py: --retranslate)
    win.on_action(a, "again")
    wait(app, "ch1 translated again", lambda: a.state == gui.DONE and not a.force)
    assert any("reusing the pages read and erased" in ln for ln in a.log), a.log[-12:]

    # another translation holds the GPU lock: the chapter waits, and says so; then a page kept untranslated
    os.environ["FAKE_FAIL"] = "3"
    win.add_inputs([str(ch3)])
    c = win.chapters[-1]
    held = open(Path.home() / "s-translator-jobs" / "gpu.lock", "a+b")
    runtime_os.lock(held)
    win.start()
    wait(app, "ch3 waiting for the GPU", lambda: c.run.get("waiting", "").startswith("waiting: another translation"))
    assert win.detail(c).startswith("Waiting: another translation"), win.detail(c)
    shot(win, "4b-waiting")
    held.close()
    wait(app, "ch3 done", lambda: c.state == gui.DONE)
    assert c.kept == 1 and c.note.endswith("; 1 page kept untranslated: page 3 (erase: RuntimeError)"), c.note
    win.select(c)
    wait(app, "ch3's untranslated page", lambda: win.pages.count() == N and texts_of(win)[2] == "3 · untranslated")
    del os.environ["FAKE_FAIL"]
    os.environ["FAKE_REFUSE"] = "1"
    win.add_inputs([str(ch4)])
    d = win.chapters[-1]
    win.start()
    wait(app, "ch4 refused", lambda: d.state == gui.REFUSED)
    assert d.note == "Refused: the archive has 9999 files (limit 3000). Nothing was translated.", d.note
    del os.environ["FAKE_REFUSE"]

    # a crash: Failed, with Messages
    os.environ["FAKE_CRASH"] = "9"
    win.add_inputs([str(ch6)])
    g = win.chapters[-1]
    win.start()
    wait(app, "ch6 failed", lambda: g.state == gui.FAILED)
    del os.environ["FAKE_CRASH"]
    assert g.note.startswith("The pipeline stopped with an error (exit 9). Try again"), g.note
    card = win.items[id(g)][1]
    assert not card.buttons["log"].isHidden() and card.buttons["resume"].text() == "Try again"
    win.on_action(g, "log")
    assert win.log.isVisible() and win.log_of is g and "made-up crash" not in win.log.toPlainText()
    shot(win, "5-kept-refused-failed")
    win.log_toggle.setChecked(False)
    win.remove(g)

    # a chapter waiting that has run before (Resume) keeps its settings: its job was made with them
    c.state = gui.QUEUED
    win.options.quality.setChecked(True)
    assert c.opts["mode"] == "fast", c.opts
    c.state = gui.DONE
    # Apply: a finished chapter with another output folder is waiting again, with its new command
    win.options.quality.setChecked(True)
    win.options.infolder.setChecked(True)
    win.options.out_dir.setText(str(TMP / "elsewhere"))
    win.list.clearSelection()
    win.items[id(c)][0].setSelected(True)
    win.apply_selected()
    assert c.state == gui.QUEUED and c.out == TMP / "elsewhere" / "ch3.en.cbz", (c.state, c.out)
    cmd = c.command(jobs)
    assert "--quality" in cmd and f"--out={c.out}" in cmd and "--private" in cmd, cmd
    win.remove(c)
    win.remove_finished()
    assert win.chapters == [], win.chapters
    assert not win.bottom.isVisible()  # (an empty list: no Pages/Messages bar under it)
    win.options.beside.setChecked(True)

    # an exception a slot doesn't catch is logged and the app goes on (PyQt would abort it)
    gui.install_error_hook(TMP / "errors.log", lambda: win)
    QtCore.QTimer.singleShot(0, lambda: 1 / 0)
    wait(app, "the error logged", lambda: (TMP / "errors.log").exists())
    assert "ZeroDivisionError" in (TMP / "errors.log").read_text(encoding="utf-8")
    assert "went wrong" in win.statusBar().currentMessage()
    # CBZs that can't be read normally: an unsupported compression, an encrypted entry
    for flag, method, bad_name in ((0, 9, "deflate64"), (1, 0, "encrypted")):
        bad = TMP / f"{bad_name}.cbz"
        with zipfile.ZipFile(bad, "w") as z:
            z.write(sorted(DEMO.iterdir())[0], "p1.jpg")
        data = bytearray(bad.read_bytes())
        for sig, at in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):  # local and central headers: flags, method
            i = data.index(sig)
            data[i + at:i + at + 2] = flag.to_bytes(2, "little")
            data[i + at + 2:i + at + 4] = method.to_bytes(2, "little")
        bad.write_bytes(bytes(data))
        (pg,) = gui.input_pages([bad], TMP / "none.en.cbz")
        assert gui.load_image(pg.versions["original"]).isNull() and gui.thumbnail(pg.versions["original"]).isNull()

    # closing while a chapter runs: Stop and quit. The chapter being translated finds its job folder at once,
    # even with the worker for the chapters being looked at busy
    win.add_inputs([str(ch5)])
    e = win.chapters[-1]
    win.pool.submit(time.sleep, 8)
    t = time.time()
    win.start()
    wait(app, "ch5's progress while the other worker is busy", lambda: e.st is not None, timeout=6)
    assert time.time() - t < 6
    wait(app, "ch5 erasing", lambda: e.st is not None and e.st["erase"] >= 1)
    QtWidgets.QMessageBox.exec = lambda box: 0
    QtWidgets.QMessageBox.clickedButton = lambda box: next(x for x in box.buttons() if x.text() == "Stop and quit")
    win.close()
    assert win.quitting and win.isVisible()
    wait(app, "the window closed", lambda: not win.isVisible())
    assert e.state == gui.STOPPED, e.state
    assert not gui.hand_over(name, [str(ch6)])  # a closed window takes no more chapters
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert [x["state"] for x in saved["chapters"]] == ["stopped"] and saved["options"]["mode"] == "quality", saved

    # the next session: a chapter that was running when the app died comes back stopped; Resume finishes it
    saved["chapters"][0]["state"] = "running"
    state.write_text(json.dumps(saved))
    win2 = gui.Main(state, jobs)
    win2.show()
    (f,) = win2.chapters
    assert f.state == gui.STOPPED and "when the app closed" in f.note and win2.options.quality.isChecked()
    shot(win2, "6-next-session")
    win2.on_action(f, "resume")
    wait(app, "ch5 done", lambda: f.state == gui.DONE)
    assert any("resuming where it stopped" in ln for ln in f.log), f.log[-8:]
    win2.close()
    no_notify.stop()
    shutil.rmtree(TMP)
    print(f"gui_test: all checks passed; screenshots in {SHOTS}")


if __name__ == "__main__":
    main()
