"""Model process and CPU boundaries, no model downloads. Run with python -X utf8 -I tests/model_runtime_test.py."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model_runtime as models
import pipeline
import runtime_os

# Like the packaged llama-server.exe and sd-server.exe, this is a real interpreter, not a venv
# redirector. Exercise the redirector as a separate case and check the actual serving process too.
DIRECT_PYTHON = str(Path(sys.base_prefix) / "python.exe") if runtime_os.WINDOWS else sys.executable


def serving_pid(url):
    with models.open_model_url(url + "/pid", timeout=5) as response:
        return int(response.read())


def stand_in():
    """Act like the tiny part of each executable needed to test real spawn, polling and shutdown."""
    is_sd = "--listen-port" in sys.argv
    address = sys.argv[sys.argv.index("--listen-ip" if is_sd else "--host") + 1]
    port = int(sys.argv[sys.argv.index("--listen-port" if is_sd else "--port") + 1])
    assert address == "127.0.0.1" and port

    class Model(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/pid":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(str(os.getpid()).encode())
                return
            assert self.path == ("/sdcpp/v1/models/status" if is_sd else "/health")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"state":"ready"}')

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": body["messages"][0]}]}).encode())

    with http.server.HTTPServer((address, port), Model) as server:
        server.serve_forever()


class ModelRuntime(unittest.TestCase):
    def test_glyph_tiles_keep_reflection_overlap_and_strict_threshold(self):
        import detect
        import numpy as np
        from PIL import Image
        calls = []

        def predict(tile):
            self.assertEqual(tile.shape, (1, 3, 64, 1024))
            self.assertTrue(tile.flags.c_contiguous and tile.dtype == np.float32)
            self.assertTrue(np.array_equal(tile[0, :, -1], tile[0, :, -3]))  # reflect, not blank padding
            calls.append(tile)
            return np.full((1, 1, 64, 1024), 0.25 if len(calls) == 1 else 0.75, np.float32)

        pixels = np.arange(63 * 1111 * 3, dtype=np.uint8).reshape(63, 1111, 3)
        mask = detect.glyph_reader(predict)(Image.fromarray(pixels))
        self.assertEqual(len(calls), 2)
        self.assertTrue(np.array_equal(calls[0][:, :, :, 87:], calls[1][:, :, :, :-87]))
        self.assertEqual(mask.shape, (63, 1111))
        self.assertFalse(mask[:, :1024].any())  # 0.5 in the overlap is background
        self.assertTrue((mask[:, 1024:] == 255).all())

    def test_requested_directml_does_not_silently_run_torch(self):
        import detect
        import export_glyph
        fake = SimpleNamespace(requested=lambda: True, open_model=Mock(), DirectMLError=RuntimeError)
        with patch.object(detect, "os", SimpleNamespace(name="nt")), patch.dict(sys.modules, dml_runtime=fake), \
                patch.object(detect, "glyph_pytorch", side_effect=AssertionError("unexpected CPU fallback")), \
                patch.object(export_glyph, "ensure_model", side_effect=ValueError("broken export")):
            with self.assertRaisesRegex(RuntimeError, "broken export"):
                detect.load_glyphseg()
            fake.open_model.assert_not_called()

    def test_windows_executable_and_cpu_flags(self):
        with patch.object(models, "WINDOWS", True), patch.object(models.cuda_runtime, "requested", return_value=False), \
                patch.dict(os.environ, LLAMA_ARG_N_GPU_LAYERS="", LLAMA_SERVER=""):
            self.assertEqual(Path(models.executable(ROOT, "llama-server", "LLAMA_SERVER")),
                             ROOT / ".tools/servers/llama-server/llama-server.exe")
            self.assertEqual(models.llama_options(multimodal=True), ["-ngl", "0", "-np", "1", "--no-mmproj-offload"])
            os.environ.update(LLAMA_ARG_N_GPU_LAYERS="33", LLAMA_SERVER="C:/custom path/llama-server.exe")
            self.assertEqual(models.executable(ROOT, "llama-server", "LLAMA_SERVER"), os.environ["LLAMA_SERVER"])
            self.assertEqual(models.llama_options(multimodal=True), ["-ngl", "33", "-np", "1"])
        with patch.object(models, "WINDOWS", False), patch.dict(os.environ, LLAMA_ARG_N_GPU_LAYERS=""):
            self.assertEqual(models.llama_options(), ["-ngl", "99"])

    def test_cpu_lane_never_calls_gpu_allocator_or_timer(self):
        # No torch.cuda properties, counters, cache or synchronization on this fake CPU-only wheel.
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        erase = SimpleNamespace(Lama=lambda _: None, art_eraser=lambda *_: None, erase_page=lambda *a, **kw: "erased")
        detect = SimpleNamespace(load_models=lambda: (None, None, None))
        routes = SimpleNamespace(reader=lambda *_: None)
        with patch.dict(sys.modules, torch=torch, erase=erase, detect=detect, ocr_route=routes):
            lane = pipeline.GpuLane("lama", ROOT, 10)
            lane.cap(3)
            self.assertEqual(lane._track("page", lambda: 23, "read"), 23)
            lane.handover()
            lane.drop_readers()
            lane.erase_one(SimpleNamespace(run=lambda *args, **kw: args[3](*args[4:], **kw)), "page")
            lane.close()
            self.assertEqual((lane.total, lane.vram), (0, {}))

    def test_llama_local_request_and_shutdown(self):
        self.check_llama(DIRECT_PYTHON)

    @unittest.skipUnless(runtime_os.WINDOWS, "Windows venv launcher only")
    def test_windows_venv_server_child_is_reaped(self):
        self.check_llama(sys.executable)

    def check_llama(self, exe):
        import translate
        with tempfile.TemporaryDirectory(prefix="models 漫画 ") as tmp, \
                patch.object(pipeline, "LLAMA_SERVER", exe), \
                patch.object(models.urllib.request, "urlopen", side_effect=AssertionError("system proxy opener")):
            log = Path(tmp) / "server.log"
            server = pipeline.LlamaServer([*runtime_os.PY_FLAGS, str(Path(__file__).resolve()), "--model"], log)
            try:
                port = server.start(timeout=20)
                proc = server.proc
                self.assertEqual(server.url, f"http://127.0.0.1:{port}")
                pid = serving_pid(server.url)
                if exe == DIRECT_PYTHON:
                    self.assertEqual(pid, proc.pid)
                if runtime_os.WINDOWS:
                    # A venv launcher may exit just before its child closes the log. Pin the
                    # specific process before shutdown: polling the possibly reused PID is unsafe.
                    import _winapi
                    serving = _winapi.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
                    self.addCleanup(_winapi.CloseHandle, serving)
                with patch.object(translate, "URL", server.url):
                    self.assertEqual(translate.chat("中文 → English", tries=1), "中文 → English")
            finally:
                server.close()
            self.assertIsNotNone(proc.poll())
            if runtime_os.WINDOWS:
                self.assertEqual(_winapi.WaitForSingleObject(serving, 5000), 0, "server child still running")
            self.assertIsNone(server.url)
            server.close()
            log.unlink()  # a live log handle would prevent this on Windows

    def test_startup_error_closes_log_and_reaps_process(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "LLAMA_SERVER", DIRECT_PYTHON):
            log = Path(tmp) / "server.log"
            server = pipeline.LlamaServer(["-I", "-c", "import time; time.sleep(120)"], log)
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                server.start(timeout=0)
            self.assertIsNone(server.proc)
            self.assertIsNone(server.log)
            self.assertIsNone(server.url)
            log.unlink()
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("loading", 30), 0]
        models.stop_server(proc)
        proc.kill.assert_called_once_with()
        self.assertEqual(proc.wait.call_count, 2)

    def test_owned_and_external_sd_server(self):
        import erase
        popen = runtime_os.popen

        def spawn(cmd, **kwargs):
            self.assertEqual(cmd[0], erase.SD_SERVER)
            return popen([DIRECT_PYTHON, *runtime_os.PY_FLAGS, str(Path(__file__).resolve()), "--model", *cmd[1:]],
                         **kwargs)

        with tempfile.TemporaryDirectory(prefix="FLUX 中文 ") as tmp, patch.object(erase, "OUT", Path(tmp)), \
                patch.dict(os.environ, SDCPP_URL=""), patch.object(erase, "vram_free_gb", return_value=None), \
                patch.object(runtime_os, "popen", side_effect=spawn) as starts:
            server = erase.FluxSdcpp()
            try:
                server._ensure()
                proc = server.proc
                self.assertEqual(serving_pid(server.url), proc.pid)
                os.environ["SDCPP_URL"] = server.url
                external = erase.FluxSdcpp()
                external._ensure()
                external.close()
                self.assertIsNone(proc.poll())
                starts.assert_called_once()
            finally:
                server.close()
            self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    if "--model" in sys.argv:
        stand_in()
    else:
        unittest.main()
