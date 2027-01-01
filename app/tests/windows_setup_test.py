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

    def test_windows_onnx_runtime_wheels_do_not_overlap(self):
        lock = tomllib.loads((setup.APP / "uv.lock").read_text(encoding="utf-8"))
        runtimes = [p for p in lock["package"] if p["name"].startswith("onnxruntime")]
        for suffix, name in (("win_amd64.whl", "onnxruntime-directml"), ("x86_64.whl", "onnxruntime")):
            selected = {p["name"] for p in runtimes if any(w["url"].endswith(suffix) for w in p["wheels"])}
            self.assertEqual(selected, {name})

    def test_directml_needs_an_explicit_opt_in(self):
        self.assertIsNone(setup.parse([])[0].backend)  # keep the current backend
        args, _ = setup.parse(["--backend=directml", "--adapter=0", "--models=base"])
        self.assertEqual((args.backend, args.adapter), ("directml", 0))
        for flags in (["--adapter=0"], ["--backend=cpu", "--adapter=1"],
                      ["--backend=directml", "--models=none"], ["--backend=directml", "--adapter=-1"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                setup.parse(flags)

    def test_cuda_is_an_opt_in_with_the_matching_servers(self):
        args, _ = setup.parse(["--backend=cuda", "--models=base"])
        self.assertEqual(args.backend, "cuda")
        for flags in (["--backend=cuda", "--models=none"], ["--backend=cuda", "--adapter=0"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                setup.parse(flags)
        release = lambda spec: spec[0].rsplit("/", 2)[-2]
        for name, spec in setup.SERVERS.items():  # an A/B between the two must differ in the backend only
            self.assertEqual(release(spec), release(setup.CUDA_SERVERS[name]))
        spec = self.fixture(["sd-server.exe", "ggml-cuda.dll"])
        self.assertEqual(setup.server("sd-server", spec, False, setup.cuda_runtime.SERVERS),
                         setup.TOOLS / "servers-cuda/sd-server/sd-server.exe")
        self.assertFalse((setup.TOOLS / "servers").exists())

    def test_windows_torch_is_cpu_unless_cuda_is_chosen(self):
        project = tomllib.loads((setup.APP / "pyproject.toml").read_text(encoding="utf-8"))
        groups = project["dependency-groups"]
        self.assertEqual(project["tool"]["uv"]["default-groups"], ["windows-cpu"])
        versions = [{d.split(";")[0].split("+")[0].strip() for d in groups[g]} for g in ("windows-cpu", "windows-cuda")]
        self.assertEqual(versions[0], versions[1])  # the same release on both
        self.assertTrue(all("sys_platform == 'win32'" in d for g in groups.values() for d in g))
        self.assertFalse([d for d in project["project"]["dependencies"] if d.startswith("torch") and "win32" in d])
        launcher = (setup.APP.parent / "setup.cmd").read_text(encoding="utf-8")
        self.assertIn("--no-default-groups --group %ST_TORCH%", launcher)

    def test_a_server_that_crashes_names_the_visual_cpp_runtime(self):
        crash = setup.subprocess.CompletedProcess([], 3221225477, "", "")
        with patch.object(setup.subprocess, "run", return_value=crash), \
                patch.object(setup, "vc_runtime", return_value="v14.30"), \
                patch("ctypes.windll", create=True), \
                self.assertRaisesRegex(setup.models.Fail, r"0xc0000005; Visual C\+\+ runtime installed: v14\.30"):
            setup.probe(Path("llama-server.exe"), "--version")

    def test_test_page_checks_selected_backend_and_requires_base(self):
        for backend in ("cpu", "cuda", "directml"):
            args, groups = setup.parse(["--models=base", "--backend=" + backend, "--test-page"])
            self.assertTrue(args.test_page)
            self.assertEqual(groups, ["base"])
            with patch.object(setup.subprocess, "run") as run:
                setup.test_page(backend)
                run.assert_called_once_with([sys.executable, "-I", "-X", "utf8",
                                             setup.APP / "tests" / "windows_vision_smoke.py",
                                             "--expect-device", backend], cwd=setup.APP, check=True)
        self.assertTrue(setup.parse(["--check", "--test-page"])[0].test_page)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            setup.parse(["--models=fonts", "--test-page"])

    def test_no_overlay_of_unknown_ort_or_linked_environment(self):
        app = setup.TOOLS
        site = app / ".venv" / "Lib" / "site-packages"
        site.mkdir(parents=True)
        setup.prepare_environment(app)
        with patch.object(Path, "is_junction", lambda p: p == app / ".venv"):
            with self.assertRaisesRegex(setup.models.Fail, "linked environment"):
                setup.prepare_environment(app)
        old = site / "onnxruntime-1.31.1.dist-info"
        old.mkdir()
        (old / "METADATA").write_bytes(b"not the old wheel")
        with self.assertRaisesRegex(setup.models.Fail, "unrecognized ONNX"):
            setup.prepare_environment(app)
        self.assertEqual((old / "METADATA").read_bytes(), b"not the old wheel")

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
