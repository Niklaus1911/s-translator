"""Desktop integrations with a temporary profile. No actual Start menu writes or desktop notifications.
Run from app/: python -I tests/gui_portable_test.py (Qt6 only; no models, API keys or GPU).
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.update(QT_QPA_PLATFORM="offscreen", DBUS_SESSION_BUS_ADDRESS="unix:path=/nonexistent")
APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / "tests")]
import chapters  # noqa: E402
import edits  # noqa: E402
import gui  # noqa: E402
import gui_windows  # noqa: E402
import reletter  # noqa: E402
import runtime_os  # noqa: E402
from private_file_check import private_to_owner  # noqa: E402
from private_storage import write_private  # noqa: E402

TEXT = "Caffè & (雪) · 책"
gui.deepseek_key = lambda: False
gui.provider = lambda: {"host": "api.deepseek.com"}


class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = gui.QtWidgets.QApplication(["s-translator"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / TEXT
        self.root.mkdir()
        self.state = self.root / "GUI.json"

    def test_owner_only_on_create_replace_and_failed_replace(self):
        secret = self.root / "access.json"
        write_private(secret, TEXT)
        self.assertTrue(private_to_owner(secret))
        write_private(secret, TEXT + "\n")
        self.assertTrue(private_to_owner(secret))
        with patch.object(runtime_os, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                write_private(secret, "uncommitted")
        self.assertEqual(secret.read_bytes(), (TEXT + "\n").encode())
        self.assertEqual(list(self.root.iterdir()), [secret])

    def test_utf8_session_edits_and_job_lock(self):
        job = self.root / "job"
        job.mkdir()
        with reletter.lock(job):
            self.assertTrue(chapters.job_busy(job))
            with self.assertRaises(reletter.Busy):
                reletter.lock(job)
        self.assertFalse(chapters.job_busy(job))
        record = {"p001": {"00.png": {"text": TEXT, "src": "原文"}}}
        edits.save(job, record)
        self.assertEqual(edits.load(job), record)
        self.assertIn(TEXT.encode(), (job / edits.FILE).read_bytes())
        self.assertIsNone(chapters.glossary_problem(str(job / edits.FILE)))
        (job / edits.FILE).write_text(json.dumps(record), encoding="utf-8-sig")
        self.assertIsNone(chapters.glossary_problem(str(job / edits.FILE)))
        self.assertEqual(edits.load(job), record)
        self.assertEqual(chapters.tilde(Path.home() / TEXT), str(Path("~") / TEXT))
        win = gui.Main(self.state, job)
        win.options.set({"offline": True, "about": TEXT})
        win.close()
        restored = gui.Main(self.state, job)
        self.assertEqual(restored.options.about.text(), TEXT)
        restored.close()
        self.assertNotEqual(gui.server_name(self.state), gui.server_name(self.root / "another.json"))
        if runtime_os.WINDOWS:
            self.assertEqual(gui.server_name(self.state), gui.server_name(self.root / "gui.json"))

    def test_windows_job_handle_is_released_once(self):
        proc = Mock()
        with (patch.object(runtime_os, "attach_job", create=True, side_effect=[123, OSError]) as attach,
              patch.object(runtime_os, "close_job", create=True) as close):
            gui_windows.guard_child(proc)
            for _ in range(2):
                proc.started.connect.call_args.args[0]()
                proc.finished.connect.call_args.args[0]()
            self.assertEqual(attach.call_count, 2)
            close.assert_called_once_with(123)

    def test_pipe_retry_only_before_writing(self):
        missing, ready = Mock(), Mock()
        missing.waitForConnected.return_value = False
        ready.waitForConnected.return_value = True
        ready.write.side_effect = len
        ready.bytesToWrite.return_value = 0
        with (patch.object(gui.QtNetwork, "QLocalSocket", side_effect=[missing, ready, ready]),
              patch.object(gui.time, "sleep") as pause):
            self.assertTrue(gui.hand_over("test", [str(self.state)], starting=True))
            pause.assert_called_once()
            missing.write.assert_not_called()
            self.assertEqual(json.loads(ready.write.call_args.args[0]), [str(self.state.resolve())])
            ready.write.side_effect = None
            ready.write.return_value = 1  # partial delivery must not cause another attempt
            self.assertFalse(gui.hand_over("test", [str(self.state)], starting=True))
            self.assertEqual(ready.write.call_count, 2)

    def test_desktop_pauses_only_for_device_failure(self):
        import dml_runtime
        for code, active in ((dml_runtime.FAILED, False), (2, True)):
            ch = chapters.Chapter("chapter", [], "01", self.root, {})
            ch.begin()
            win = Mock(active=True, current=ch, quitting=False)
            gui.Main.finished(win, code, gui.QtCore.QProcess.ExitStatus.NormalExit)
            self.assertEqual(win.active, active)
            self.assertEqual(ch.state, chapters.FAILED)

    def test_backend_labels_follow_setup(self):
        import cuda_runtime
        import dml_runtime
        with patch.object(runtime_os, "WINDOWS", True), patch.object(cuda_runtime, "requested", return_value=True):
            options = gui.Options()
            self.assertIn("NVIDIA GPU", [lab.text() for lab in options.tiles[0].findChildren(gui.QtWidgets.QLabel)])
            options.close()
        for configured, pair in ((False, ("Faster on CPU", "Much slower on CPU")),
                                 (True, ("DirectML glyphs", "CPU art + DML glyphs")),
                                 (dml_runtime.DirectMLError(), ("Check DirectML", "Check DirectML"))):
            with (patch.object(runtime_os, "WINDOWS", True), patch.object(cuda_runtime, "requested", return_value=False),
                  patch.object(dml_runtime, "requested", side_effect=[configured])):
                options = gui.Options()
                for tile, text in zip(options.tiles, pair, strict=True):
                    self.assertIn(text, [lab.text() for lab in tile.findChildren(gui.QtWidgets.QLabel)])
                options.close()

    @unittest.skipUnless(runtime_os.WINDOWS, "Windows named pipes only")
    def test_windows_second_process_hands_over_unicode_path(self):
        # Exercise the actual launcher while another process holds this list's lock. The parent's
        # event loop must remain active to receive the chapter, including on named-pipe backends.
        page = self.root / "page.png"
        img = gui.QtGui.QImage(30, 40, gui.QtGui.QImage.Format.Format_RGB32)
        img.fill(gui.QtGui.QColor("white"))
        self.assertTrue(img.save(str(page)))
        win = gui.Main(self.state, self.root / "jobs")
        self.addCleanup(win.close)
        win.options.set({"offline": True})
        win.tell = Mock()
        win.serve(gui.server_name(self.state))
        self.assertTrue(win.server.isListening(), win.server.errorString())
        cmd = [sys.executable, *runtime_os.PY_FLAGS, str(APP / "gui.py"), "--state", str(self.state), str(page)]
        with self.state.with_name(self.state.name + ".lock").open("a+b") as lock:
            runtime_os.lock(lock)
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                until = time.monotonic() + 30
                while (proc.poll() is None or not win.chapters) and time.monotonic() < until:
                    self.app.processEvents()
                    time.sleep(0.01)
                if proc.poll() is None:
                    proc.kill()
                output = proc.communicate()[0].decode("utf-8", errors="replace")
            self.assertEqual(proc.returncode, 0, output)
            self.assertIn("already open", output)
            self.assertEqual(len(win.chapters), 1, output)
            self.assertEqual([Path(p) for p in win.chapters[0].paths], [page.resolve()])
            win.tell.assert_not_called()
            for pool in (win.pool, win.cover_pool, win.pages.pool):
                pool.shutdown(wait=True)
        win.close()

    def test_windowed_error_hook(self):
        with patch.object(sys, "stderr", None), patch.object(sys, "excepthook"):
            gui.install_error_hook(self.root / "errors.log")
            sys.excepthook(ValueError, ValueError(TEXT), None)
        self.assertIn(TEXT, (self.root / "errors.log").read_text(encoding="utf-8"))

    def test_helper_pipes(self):
        # Exercise the actual QProcess edit worker: both arguments and piped text outside the ANSI code page.
        (self.root / "reletter.py").write_text(
            "import json,sys\nprint(json.dumps([sys.argv[1], sys.stdin.read()], ensure_ascii=False))\n",
            encoding="utf-8")
        win = gui.Main(self.state, self.root / "jobs")
        viewer = gui.Viewer(win)
        received = []
        with patch.object(gui.gui_viewer, "ROOT", self.root), patch.object(gui.cli, "PY", Path(sys.executable)):
            viewer.run_helper([TEXT], received.append, TEXT.encode())
            until = time.monotonic() + 15
            while viewer.helper is not None and time.monotonic() < until:
                self.app.processEvents()
                time.sleep(0.01)
        self.assertEqual(received, [[TEXT, TEXT]], viewer.editor.status.text())
        viewer.close()
        win.close()

    def test_shortcut(self):
        # Write only to a private fixture folder. On Linux inspect the arguments without invoking COM.
        programs = self.root / "Programs"
        script = self.root / "gui.py"
        script.write_text("", encoding="utf-8")
        if runtime_os.WINDOWS:
            link = gui_windows.install_shortcut(script, gui.ICON, self.root, programs)
            self.assertTrue(link.is_file())
            info = gui.QtCore.QFileInfo(str(link))  # Qt independently resolves the native shortcut
            self.assertTrue(info.isShortcut())
            self.assertEqual(Path(info.symLinkTarget()).resolve(), runtime_os.PYTHON.with_name("pythonw.exe").resolve())
            args = subprocess.list2cmdline([*runtime_os.PY_FLAGS, str(script)])
            self.assertIn(args.encode("utf-16-le"), link.read_bytes())
        else:
            (self.root / "pythonw.exe").touch()
            with (patch.object(runtime_os, "PYTHON", self.root / "python.exe"),
                  patch.object(runtime_os, "PY_FLAGS", ["-X", "utf8", "-I"]), patch.object(gui_windows, "_save_link") as save):
                link = gui_windows.install_shortcut(script, gui.ICON, self.root, programs)
            save.assert_called_once_with(link, self.root / "pythonw.exe", f'-X utf8 -I "{script}"',
                                         self.root, self.root / "s-translator.ico")
        self.assertEqual(link, programs / "s-translator.lnk")
        self.assertFalse(gui.QtGui.QImage(str(self.root / "s-translator.ico")).isNull())

    def test_windows_notification_and_reveal(self):
        win = gui.Main(self.state, self.root / "jobs")
        ch = gui.Chapter(TEXT, [], TEXT, self.root, {"private": True}, state=gui.DONE, note="done")
        with (patch.object(gui.gui_window, "runtime_os", WINDOWS=True),
              patch.object(gui.QtWidgets, "QSystemTrayIcon") as tray,
              patch.object(gui.QtWidgets.QApplication, "activeWindow", return_value=None),
              patch.object(gui.QtGui.QDesktopServices, "openUrl") as open_url,
              patch.object(gui_windows, "reveal", return_value=True) as reveal,
              patch.object(gui.shutil, "which", side_effect=AssertionError("Linux program on Windows"))):
            win.notify(ch)
            tray.return_value.showMessage.assert_called_once_with("Chapter translated", "A chapter: done")
            win.show_in_folder(self.state)
            reveal.assert_called_once_with(self.state)
            open_url.assert_not_called()
            reveal.return_value = False
            win.show_in_folder(self.state)
            self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), self.root)
        win.close()

    def test_stop_before_event_is_ready(self):
        win = gui.Main(self.state, self.root / "jobs")
        ch = gui.Chapter(TEXT, [], TEXT, self.root, {}, state=gui.RUNNING)
        proc = Mock()
        win.current, win.proc, win.stop_id = ch, proc, "per-run"
        with (patch.object(gui.gui_window, "runtime_os", WINDOWS=True) as runtime,
              patch.object(gui.QtCore.QTimer, "singleShot") as timer, patch.object(win, "job_of", return_value=None),
              patch.object(win, "refresh"), patch.object(win, "show_card")):
            runtime.request_stop.side_effect = [False, True]
            win.stop()
            proc.terminate.assert_not_called()
            self.assertEqual(ch.state, gui.STOPPING)
            win.tick()
            self.assertIsNone(win.stop_id)
            win.tick()
            self.assertEqual(runtime.request_stop.call_count, 2)
            watchdog = timer.call_args.args[1]
            watchdog()
            runtime.terminate_job.assert_called_once_with("per-run")
            proc.kill.assert_called_once()
            win.current = win.proc = None
            watchdog()  # never kill the next job
            proc.kill.assert_called_once()
        win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
