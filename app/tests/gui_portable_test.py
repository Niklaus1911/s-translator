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
        # WSH writes only to a private fixture folder. On Linux inspect the command without launching it.
        programs = self.root / "Programs"
        script = self.root / "gui.py"
        script.write_text("", encoding="utf-8")
        if runtime_os.WINDOWS:
            link = gui_windows.install_shortcut(script, gui.ICON, self.root, programs)
            self.assertTrue(link.is_file())
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            code = """
                $ErrorActionPreference = 'Stop'
                $ws = New-Object -ComObject WScript.Shell
                $link = $ws.CreateShortcut($env:ST_LINK)
                if ($link.TargetPath -ne $env:ST_TARGET -or $link.Arguments -ne $env:ST_ARGS) { exit 1 }
            """
            env = {**os.environ, "ST_LINK": str(link), "ST_TARGET": str(runtime_os.PYTHON.with_name("pythonw.exe")),
                   "ST_ARGS": subprocess.list2cmdline([*runtime_os.PY_FLAGS, str(script)])}
            subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", code], env=env, check=True,
                           timeout=30)
        else:
            (self.root / "pythonw.exe").touch()
            with (patch.dict(os.environ, {"SystemRoot": str(self.tmp.name)}),
                  patch.object(runtime_os, "PYTHON", self.root / "python.exe"),
                  patch.object(runtime_os, "PY_FLAGS", ["-X", "utf8", "-I"]), patch.object(subprocess, "run") as run):
                link = gui_windows.install_shortcut(script, gui.ICON, self.root, programs)
            env = run.call_args.kwargs["env"]
            self.assertNotIn(TEXT, run.call_args.args[0][-1])
            self.assertEqual(env["ST_ARGS"], f'-X utf8 -I "{script}"')
            self.assertEqual(env["ST_TARGET"], str(self.root / "pythonw.exe"))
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
