"""Offline installer contracts. Run on either OS with python -I tests/windows_setup_test.py."""
import contextlib
import hashlib
import io
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_windows as setup


class WindowsSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="setup 漫画 & ")
        self.addCleanup(tmp.cleanup)
        tools = patch.object(setup, "TOOLS", Path(tmp.name))
        tools.start()
        self.addCleanup(tools.stop)
        self.zip = setup.TOOLS / "downloads" / "example.zip"
        self.zip.parent.mkdir()
        # Guard against unintended network use, including on failure paths.
        blocked = patch.object(setup.models, "download", side_effect=AssertionError("unexpected download"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def fixture(self, members):
        with zipfile.ZipFile(self.zip, "w") as archive:
            for name in members:
                archive.writestr(name, name)
        return ("https://example.invalid/example.zip", self.zip.stat().st_size,
                hashlib.sha256(self.zip.read_bytes()).hexdigest())

    def test_windows_lock_has_only_one_cv2_provider(self):
        # The GUI and headless wheels write the same cv2.pyd. Only headless works on Windows N
        # without the optional Media Feature Pack.
        lock = tomllib.loads((setup.APP / "uv.lock").read_text(encoding="utf-8"))
        providers = {p["name"] for p in lock["package"] if p["name"].startswith("opencv-python")
                     if any(w["url"].endswith("win_amd64.whl") for w in p.get("wheels", []))}
        self.assertEqual(providers, {"opencv-python-headless"})

    def test_select_groups(self):
        self.assertEqual(setup.parse([])[1], ["base", "quality", "offline", "fonts"])
        self.assertEqual(setup.parse(["--models=none"])[1], [])
        opts, groups = setup.parse(["--models=fonts,base,fonts", "--check", "--verify"])
        self.assertEqual(groups, ["fonts", "base"])
        self.assertTrue(opts.check and opts.verify)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            setup.parse(["--models=base,none"])
        self.assertEqual(exc.exception.code, 2)

    def test_verify_and_repair_runtime(self):
        spec = self.fixture(["llama-server.exe", "ggml.dll", "LICENSE-LLVM", "other.exe", "other.cmd"])
        exe = setup.server("llama-server", spec, False)
        self.assertEqual(exe.read_bytes(), b"llama-server.exe")
        self.assertEqual({p.name for p in exe.parent.iterdir()}, {"llama-server.exe", "ggml.dll", "LICENSE-LLVM"})
        setup.server("llama-server", spec, True)
        dll = exe.with_name("ggml.dll")
        dll.write_bytes(b"tampered")
        with self.assertRaisesRegex(setup.models.Fail, "missing or damaged"):
            setup.server("llama-server", spec, True)
        self.assertEqual(dll.read_bytes(), b"tampered")  # --check must not repair or download
        setup.server("llama-server", spec, False)
        self.assertEqual(dll.read_bytes(), b"ggml.dll")

    def test_bad_cache_does_not_run_or_redownload_in_check_mode(self):
        spec = self.fixture(["sd-server.exe"])
        self.zip.write_bytes(b"x" * spec[1])
        with self.assertRaisesRegex(setup.models.Fail, "missing or damaged"):
            setup.server("sd-server", spec, True)
        self.assertFalse((setup.TOOLS / "servers").exists())

    def test_reject_unsafe_members(self):
        for member in ("../escape.dll", r"..\escape.dll", r"C:\evil.dll", "x:alt.dll"):
            with self.subTest(member=member):
                spec = self.fixture([member, "sd-server.exe"])
                with self.assertRaisesRegex(setup.models.Fail, "unexpected archive path"):
                    setup.server("sd-server", spec, False)
        self.assertFalse((setup.TOOLS / "servers").exists())


if __name__ == "__main__":
    unittest.main()
