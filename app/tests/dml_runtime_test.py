"""DirectML selection, profiling and failure handling. A virtual runner is not a GPU test."""
import contextlib
import io
import json
import os
import queue
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dml_runtime as dml
import edits
import pipeline

INTEL = dict(index=0, name="Integrated", vendor=0x8086, device=1, subsystem=1, memory_mib=512)
AMD = dict(index=2, name="Radeon", vendor=0x1002, device=2, subsystem=2, memory_mib=16384)
CPU = "CPUExecutionProvider"


def node(op, provider=dml.PROVIDER):
    return {"cat": "Node", "args": {"provider": provider, "op_name": op}}


class DirectML(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.home / "tools/dml.json"
        self.enterContext(patch.object(dml, "CONFIG", self.config))
        self.enterContext(patch.object(dml.cuda_runtime, "CONFIG", self.home / "tools/cuda.json"))  # not this PC's
        dml.clear_report()

    def test_mode_labels_do_not_depend_on_the_browser_platform(self):
        for state, expected in ((True, "DirectML glyphs"), (False, "Faster on CPU")):
            with patch.object(dml, "requested", return_value=state):
                self.assertEqual(dml.mode_labels()[0], expected)
        with patch.object(dml, "requested", side_effect=dml.DirectMLError()):
            self.assertEqual(dml.mode_labels(), ("Check DirectML", "Check DirectML"))

    def test_preflight_has_no_side_effects_and_is_not_a_placement_claim(self):
        with patch.object(dml, "adapters", return_value=[INTEL, AMD]), contextlib.redirect_stdout(io.StringIO()) as out:
            dml.preflight(None)
            self.assertIn("DXGI 2: Radeon (execution not yet verified)", out.getvalue())
            with self.assertRaises(dml.DirectMLError):
                dml.preflight(1)
        self.assertFalse(self.config.exists())
        self.assertFalse(dml.report())

    def test_select_real_index_and_refuse_changed_identity(self):
        cards = [INTEL, AMD]
        self.assertEqual(dml._select(cards), AMD)
        self.assertEqual(dml._select(cards, 0), INTEL)
        for choices in ([], cards):
            with self.assertRaises(dml.DirectMLError):
                dml._select(choices, 1)
        with patch.object(dml, "adapters", return_value=cards):
            with self.assertRaises(dml.DirectMLError):
                dml._current(dict(INTEL, index=2))

    @unittest.skipUnless(os.name == "nt", "requires live DXGI")
    def test_dxgi_enumeration(self):
        cards = dml.adapters()
        self.assertEqual([a["index"] for a in cards], sorted({a["index"] for a in cards}))
        self.assertTrue(all(a["name"] and a["vendor"] for a in cards))
        with self.assertRaises(dml.DirectMLError):
            dml.setup_backend("directml", check=False, base=True, adapter=2**31 - 1)
        self.assertFalse(self.config.exists())
        print(f"DXGI: {len(cards)} hardware adapters; nonexistent adapter rejected before any settings change")

    def test_reject_cpu_fallback_and_unrelated_placement(self):
        for events in ([], [node("Conv", CPU)], [node("Shape")], [node("Conv"), node("FusedConv", CPU)]):
            with self.assertRaises(dml.DirectMLError):
                dml._placement(events, {"Conv"})
        proof = dml._placement([node("DmlFusedNode_0"), node("Shape", CPU)], {"Conv"})
        self.assertEqual((proof["fused_nodes"], proof["cpu_nodes"], proof["conv_nodes"]), (1, 1, 0))

    def test_session_contract(self):
        def options():
            return SimpleNamespace(add_free_dimension_override_by_name=dims.__setitem__)

        dims = {}
        session = SimpleNamespace(disable_fallback=lambda: None, get_providers=lambda: [dml.PROVIDER, CPU])
        ort = SimpleNamespace(SessionOptions=options, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=7),
                              disable_telemetry_events=lambda: None, get_available_providers=lambda: [dml.PROVIDER])
        seen = []

        def start(path, so, *, providers):
            self.assertFalse(so.enable_mem_pattern)
            self.assertTrue(so.enable_profiling)
            self.assertEqual(so.execution_mode, 7)
            seen.append(providers[0])
            return session

        ort.InferenceSession = start
        with patch.dict(sys.modules, onnxruntime=ort):
            dml._start("test", AMD, (1, 3, 224, 736), self.home)
            self.assertEqual(seen, [(dml.PROVIDER, {"device_id": "2"})])
            self.assertEqual(dims, {"height": 224, "width": 736})
            session.get_providers = lambda: [CPU]
            with self.assertRaises(dml.DirectMLError):
                dml._start("test", AMD, (1, 3, 224, 736), self.home)

    def test_proof_per_shape_and_no_persistence_until_verified(self):
        # Simulated profile below: never print it as hardware evidence in CI.
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        dirs = []

        def start(path, card, shape, folder):
            self.assertEqual(card, AMD)
            dirs.append(folder)
            out = folder / "test.json"
            out.write_text(json.dumps([node("Conv")]), encoding="utf-8")
            return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="image")],
                                   run=lambda _, args: [args["image"][:, :1]], end_profiling=lambda: str(out))

        def validate(predict):
            for hw in ((64, 96), (64, 96), (96, 96)):
                data = np.ones((1, 3, *hw), np.float32)
                np.testing.assert_array_equal(predict(data), data[:, :1])

        export = SimpleNamespace(ensure_model=lambda check: "fixture", validate=validate)
        with (patch.dict(sys.modules, export_glyph=export), patch.object(dml, "_start", start),
              patch.object(dml, "adapters", return_value=[INTEL, AMD])):
            dml.setup_backend("directml", check=False, base=True, adapter=2)
            self.assertEqual(dml.report()["glyph"]["calls"], 3)
            self.assertEqual(len(dirs), 2)
            self.assertTrue(all(not p.exists() for p in dirs))
            saved = self.config.read_bytes()
            self.assertEqual(json.loads(saved), AMD)
            stamp = self.config.stat().st_mtime_ns
            dml.setup_backend(None, check=True, base=True, adapter=None)
            self.assertEqual(stamp, self.config.stat().st_mtime_ns)
            export.validate = lambda _: (_ for _ in ()).throw(RuntimeError("parity failed"))
            with self.assertRaisesRegex(RuntimeError, "parity failed"):
                dml.setup_backend("directml", check=False, base=True, adapter=2)
            self.assertEqual(self.config.read_bytes(), saved)
            dml.setup_backend("cpu", check=False, base=False, adapter=None)
            self.assertFalse(self.config.exists())
            with self.assertRaises(RuntimeError):
                dml.setup_backend("directml", check=True, base=True, adapter=None)

    def test_switch_backend_restarts_reading_and_keeps_edits_even_if_loading_fails(self):
        page, job = self.home / "page.png", self.home / "job"
        Image.new("RGB", (64, 64), "white").save(page)
        args = [str(page), "--sequential", "--job", str(job), "--resume"]
        record = job / "job.json"
        self.enterContext(patch.dict(os.environ))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(pipeline.runtime_os, "sync_files"))
        load = self.enterContext(patch.object(pipeline, "GpuLane", side_effect=dml.DirectMLError("load failed")))
        with patch.object(dml, "requested", return_value=False):
            self.assertEqual(pipeline.main(args), dml.FAILED)
        stem = json.loads(record.read_bytes())["pages"][0]["stem"]
        fixes = {stem: {"00.png": {"src": "こんにちは", "text": "Hi!"}}}
        edits.save(job, fixes)
        progress = pipeline.Progress(job)
        for directml in (True, False):
            for step in progress.STEPS:
                (progress.d / f"{stem}.{step}").touch()
            complete = progress.d / "_complete"
            complete.touch()
            script = job / "translation_final.json"
            script.write_text("{}", encoding="utf-8")
            load.reset_mock()
            with patch.object(dml, "requested", side_effect=dml.DirectMLError("invalid selection")):
                self.assertEqual(pipeline.main(args), dml.FAILED)
            load.assert_not_called()
            self.assertTrue(complete.exists() and script.exists())
            with patch.object(dml, "requested", return_value=directml):
                self.assertEqual(pipeline.main(args), dml.FAILED)
            load.assert_called_once()
            self.assertFalse(any(progress.done(stem, step) for step in progress.STEPS))
            self.assertFalse(complete.exists() or script.exists())
            options = json.loads(record.read_bytes())["options"]
            self.assertEqual(options.get("glyph"), "directml" if directml else None)
            self.assertEqual(edits.load(job), fixes)

    def test_device_loss_stops_queued_pages_and_retries_but_keeps_completed_reply(self):
        import translate

        # Hold the first response until pages two and three are already queued and page four
        # has lost the device. No actual inference, provider settings or network access.
        pages = [self.home / f"{i}.png" for i in range(4)]
        for page in pages:
            Image.new("RGB", (100, 100), "white").save(page)
        old = self.home / "previous.en.cbz"
        old.write_bytes(b"previous")
        for response in ("ok", "timeout", "incomplete"):
            with self.subTest(response=response):
                job = self.home / response
                started, lost = threading.Event(), threading.Event()

                class Ready(queue.Queue):
                    def put(self, item):
                        if item is None:
                            lost.set()
                        super().put(item)

                def read(clock, stem, path, **kwargs):
                    if path.name == pages[-1].name:
                        started.wait(5)
                        raise dml.DirectMLError("adapter disappeared")

                def request(*args, **kwargs):
                    started.set()
                    if not lost.wait(10):
                        raise AssertionError("pipeline did not stop")
                    if response == "timeout":
                        raise TimeoutError
                    content = '{"1":"Hello"}' if response == "ok" else '{}'
                    return io.StringIO(json.dumps({"choices": [{"message": {"content": content}}]}))

                def page_reply(stem, *args):
                    reply, _ = translate.ds_translate(stem, [{"src": "你好"}], {"1": 0}, {}, "", [])
                    return {"blocks": [{"src": "你好", "text": reply["1"]}]}

                gpu = SimpleNamespace(flux=None, read=read, erase_one=Mock(), close=Mock())
                provider = {"endpoint": "https://example.invalid", "model": "fixture", "key": "fixture"}
                with (patch.dict(os.environ), contextlib.redirect_stderr(io.StringIO()),
                      contextlib.redirect_stdout(io.StringIO()), patch.object(pipeline, "GpuLane", return_value=gpu),
                      patch.object(pipeline, "ProcessPoolExecutor", return_value=pipeline.Inline()),
                      patch.object(pipeline, "queue", SimpleNamespace(Queue=Ready)),
                      patch.object(pipeline, "letter_measure") as measure,
                      patch.object(translate, "ds_provider", return_value=provider),
                      patch.object(translate, "time", SimpleNamespace(time=time.time, sleep=Mock())),
                      patch.object(translate, "translate_page", side_effect=page_reply) as translate_page,
                      patch.object(translate.urllib.request, "urlopen", side_effect=request) as calls):
                    code = pipeline.main([*map(str, pages), "--job", str(job), "-o", str(old), "--workers", "1"])
                self.assertEqual(code, dml.FAILED)
                self.assertTrue(started.is_set() and lost.is_set())
                self.assertEqual(calls.call_count, 1)
                self.assertEqual(translate_page.call_count, 1)
                measure.assert_not_called()
                self.assertFalse((job / "progress/_current.net").exists())
                script = job / "translation.json"
                self.assertEqual(old.read_bytes(), b"previous")
                if response == "ok":
                    saved = json.loads(script.read_bytes())
                    self.assertEqual(list(saved.values()), [{"blocks": [{"src": "你好", "text": "Hello"}]}])
                    self.assertTrue(pipeline.Progress(job).done(next(iter(saved)), "translate"))
                else:
                    self.assertFalse(script.exists())

    def test_cli_stops_batch_only_for_device_failure(self):
        import cli
        inputs = [self.home / name for name in ("first.cbz", "second.cbz")]
        for chapter in inputs:
            with zipfile.ZipFile(chapter, "w") as archive:
                archive.writestr("page.png", b"fixture")
        for code, count in ((dml.FAILED, 1), (2, 2)):
            proc = SimpleNamespace(returncode=code, poll=lambda: code)
            with (patch.object(cli, "GpuLock"), patch.object(cli, "system_log"),
                  patch.object(cli.signal, "signal"), patch.object(cli.runtime_os, "popen", return_value=proc) as run,
                  contextlib.redirect_stdout(io.StringIO()) as log):
                result = cli.main(["--jobs-dir", str(self.home / "jobs"), *map(str, inputs)])
            self.assertEqual(result, code)
            self.assertEqual(run.call_count, count)
            if code == dml.FAILED:
                self.assertIn(dml.RECOVERY, log.getvalue())

    def test_web_pauses_only_for_device_failure(self):
        import web
        for code, active in ((dml.FAILED, False), (2, True)):
            lib = web.Library.__new__(web.Library)
            lib.active, lib.save = True, Mock()
            ch = web.Chapter("chapter", [], "01", self.home, {})
            ch.begin()
            lib.current = ch
            lib.next = Mock()
            lib.finished(ch, code, crashed=False)
            self.assertEqual(lib.active, active)
            self.assertEqual(ch.state, web.FAILED)

    def test_failed_adapter_does_not_publish_or_poison_resume(self):
        class Lost:
            def __init__(self, *args):
                self.flux = None

            def read(self, *args, **kwargs):
                raise dml.DirectMLError("adapter disappeared")

            def close(self):
                pass

        page, old = self.home / "page.png", self.home / "previous.en.cbz"
        job, script = self.home / "job", self.home / "script.json"
        Image.new("RGB", (192, 256), "white").save(page)
        old.write_bytes(b"previous")
        script.write_text("{}", encoding="utf-8")
        args = [str(page), "--sequential", "--job", str(job), "--script", str(script), "-o", str(old)]
        with patch.dict(os.environ), patch.object(pipeline, "GpuLane", Lost), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(pipeline.main(args), dml.FAILED)
        self.assertIn(dml.RECOVERY, out.getvalue())
        self.assertEqual(old.read_bytes(), b"previous")
        self.assertFalse((job / "progress/_current.gpu").exists())
        self.assertFalse((job / "progress/_complete").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
