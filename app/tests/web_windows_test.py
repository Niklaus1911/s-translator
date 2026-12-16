"""Windows web boundary regressions. Run on both Linux and native Windows, no model files."""
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runtime_os
import web


class WebWindows(unittest.TestCase):
    def test_browser_names(self):
        with patch.object(runtime_os, "WINDOWS", True):
            self.assertEqual(web.safe_name(r"C:\scans\世界 .cbz"), "世界 .cbz")
            self.assertEqual(web.safe_name("page.png:stream.png"), "page.png_stream.png")
            self.assertEqual(web.safe_name("chapter?.cbz. "), "chapter_.cbz")
            for name in ("con", "AUX.txt", "NUL.png", "CoM1.cbz", "LPT9.txt", "CONIN$.jpg"):
                self.assertEqual(web.safe_name(name), "_" + name)

    def test_browser_paths_stay_under_the_selected_root(self):
        lib = web.Library.__new__(web.Library)
        with tempfile.TemporaryDirectory(prefix="S-translator ブラウザ ") as tmp:
            root = Path(tmp).resolve() / "漫画"
            lib.roots = [root]
            lib.add_inputs = lambda names, **kw: (len(names), [])
            chapter = root / "Série" / "chapter 1"
            chapter.mkdir(parents=True)
            (chapter / "page.png").write_bytes(b"image")
            elsewhere = root.parent / "elsewhere"
            elsewhere.mkdir()
            (elsewhere / "secret.cbz").write_bytes(b"outside")
            link = chapter / "linked"
            if os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(elsewhere), str(link))
            else:
                link.symlink_to(elsewhere, target_is_directory=True)
            self.assertEqual(lib.browse(0, "Série/chapter 1")["path"], "Série/chapter 1")
            self.assertFalse(lib.browse(0, "Série/chapter 1")["dirs"])
            with self.assertRaises(web.Refused):
                lib.add_browsed(0, ["Série/chapter 1"])
            with self.assertRaises(web.Refused):
                lib.add_browsed(0, ["Série/chapter 1/linked/secret.cbz"])
            with patch.object(runtime_os, "WINDOWS", True):
                self.assertEqual(lib.inside(0, "/etc/passwd"), (root, root / "etc/passwd"))
                for alias in (r"\escape", r"..\files", r"\\server\share", "//server/share", "C:/files",
                              "C:files", "name.cbz:stream", "../files", "folder. /files", "a/NUL.cbz", "a\x00b"):
                    with self.subTest(alias=alias), self.assertRaises(web.Refused):
                        lib.inside(0, alias)

    def test_read_only_browse_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            lib = web.Library.__new__(web.Library)
            lib.roots, lib.home = [base], base / "home"
            with patch.object(runtime_os, "WINDOWS", True), patch.object(os, "access", return_value=True):
                self.assertEqual(lib.out_dir_for(base, [base / "input.cbz"]), "")
                self.assertEqual(lib.out_dir_for(base.parent, [base]), str(base))
                self.assertEqual(list(base.iterdir()), [])
                with patch.object(os, "open", side_effect=PermissionError) as denied:
                    self.assertEqual(lib.out_dir_for(base, [base / "input.cbz"]), str(lib.home / "translated"))
                    self.assertEqual(lib.out_dir_for(base.parent, [base]), str(lib.home / "translated"))
                    self.assertEqual(denied.call_count, 2)  # one try per folder even with os.access True

    @unittest.skipUnless(os.name == "nt", "native Windows ACL")
    def test_browse_readable_windows_folder_without_create_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            base = home / "library"
            base.mkdir()
            with zipfile.ZipFile(base / "input.cbz", "w") as z:
                z.writestr("page.png", b"page")
            lib = web.Library.__new__(web.Library)
            lib.roots, lib.home = [base], home
            lib.chapter_opts = lambda: ({}, None)
            lib.save = lib.next = lambda: None
            lib.chapters = []
            # Deny Add File on this one throwaway directory, not the files below it.
            subprocess.run(["icacls", str(base), "/deny", "*S-1-1-0:(WD)"], capture_output=True, check=True)
            try:
                with self.assertRaises(PermissionError):
                    (base / "blocked").touch()
                self.assertEqual(lib.add_browsed(0, ["input.cbz"]), (1, []))
                self.assertEqual(lib.chapters[0].out, home / "translated" / "input.en.cbz")
            finally:
                subprocess.run(["icacls", str(base), "/remove:d", "*S-1-1-0"], capture_output=True, check=True)

    def test_public_static_files_are_an_allowlist(self):
        handler = SimpleNamespace(headers={}, CSP=web.Handler.CSP, send=Mock())

        def status(path):
            handler.send.reset_mock()
            web.Handler.static(handler, path)
            handler.send.assert_called_once()
            return handler.send.call_args.args[0]

        for f in web.STATIC.iterdir():
            if f.is_file() and not f.name.startswith("."):
                self.assertEqual(status("/static/" + f.name), 200, f)
        self.assertEqual(status("/static/icon.svg"), 200)
        for name in (r"..\icons\s-translator.svg", r"C:\some\page.html", "../icons/s-translator.svg",
                     "app.js:copy.js", "NUL.png", "missing.css"):
            self.assertEqual(status("/static/" + name), 404)

    def test_stop_retries_startup_and_uses_original_token(self):
        lib = web.Library.__new__(web.Library)
        lib.stop_id = "original"
        proc = Mock()
        proc.poll.return_value = None
        done = threading.Event()
        proc.wait.side_effect = lambda **kw: done.set()
        with patch.object(runtime_os, "request_stop", side_effect=[False, True]) as signal:
            lib.terminate(proc)
            lib.stop_id = "next"
            self.assertTrue(done.wait(5))
            self.assertEqual([x.args[0] for x in signal.call_args_list], ["original", "original"])
        proc.kill.assert_not_called()
        proc.terminate.assert_not_called()

    def test_stop_timeout_terminates_the_entire_command(self):
        lib = web.Library.__new__(web.Library)
        lib.stop_id = "original"
        proc, done = Mock(), threading.Event()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("command", 0)
        proc.kill.side_effect = done.set
        with patch.object(web, "STOP_KILL_S", 0), patch.object(runtime_os, "terminate_job") as kill:
            lib.terminate(proc)
            self.assertTrue(done.wait(5))
            kill.assert_called_once_with("original")

    def test_addresses_without_linux_ip(self):
        infos = [(0, 0, 0, "", (ip, 0)) for ip in ("127.0.0.1", "169.254.1.1", "10.0.0.7", "10.0.0.7")]
        with patch.object(runtime_os, "WINDOWS", True), patch.object(web.socket, "getaddrinfo", return_value=infos), \
                patch.object(web.socket, "socket") as sock, patch.object(web.subprocess, "run") as run:
            sock.return_value.getsockname.return_value = ("10.0.0.8", 0)
            self.assertEqual(web.addresses(), [("10.0.0.8", ""), ("10.0.0.7", "")])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
