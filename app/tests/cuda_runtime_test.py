"""The NVIDIA backend's selection, servers and refusals. No card, no model and no download needed."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cuda_runtime as cuda
import dml_runtime
import languages
import model_runtime
import pipeline
import rocm_env
import runtime_os
import setup_windows as setup

CARD = {"name": "GeForce", "memory_mib": 6141, "compute": "8.9", "cuda": "12.6"}


class Cuda(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.home / "tools/cuda.json"
        self.enterContext(patch.object(cuda, "CONFIG", self.config))
        self.enterContext(patch.object(dml_runtime, "CONFIG", self.home / "tools/dml.json"))
        self.enterContext(patch.object(runtime_os, "WINDOWS", True))
        self.enterContext(patch.object(model_runtime, "WINDOWS", True))
        self.enterContext(patch.dict(os.environ, LLAMA_SERVER="", LLAMA_ARG_N_GPU_LAYERS=""))

    def select(self):
        with patch.object(runtime_os, "replace", os.replace):
            cuda.select(CARD)

    def test_selection_switches_servers_layers_and_labels(self):
        exe = lambda: Path(model_runtime.executable(ROOT, "llama-server", "LLAMA_SERVER"))
        cpu = exe()
        self.assertFalse(cuda.requested())
        self.assertEqual(model_runtime.llama_options(multimodal=True), ["-ngl", "0", "-np", "1", "--no-mmproj-offload"])
        self.select()
        self.assertEqual(json.loads(self.config.read_text(encoding="utf-8")), CARD)
        self.assertEqual(exe(), ROOT / ".tools/servers-cuda/llama-server/llama-server.exe")
        # auto lets llama-server fit the card; the picture encoder goes on it too
        self.assertEqual(model_runtime.llama_options(multimodal=True), ["-ngl", "auto", "-np", "1"])
        self.assertEqual(dml_runtime.mode_labels()[0], "NVIDIA GPU")
        cuda.select(None)
        self.assertEqual((exe(), cuda.requested()), (cpu, False))
        cuda.select(None)  # nothing selected: no error

    def test_linux_ignores_the_file(self):
        self.select()
        with patch.object(runtime_os, "WINDOWS", False), patch.object(model_runtime, "WINDOWS", False):
            self.assertFalse(cuda.requested())
            self.assertEqual(model_runtime.llama_options(), ["-ngl", "99"])

    def test_servers_load_pytorchs_cuda_libraries(self):
        lib = self.home / "torch/lib"
        lib.mkdir(parents=True)
        spec = SimpleNamespace(submodule_search_locations=[str(lib.parent)])
        with patch.object(cuda.importlib.util, "find_spec", return_value=spec):
            self.assertIsNone(cuda.torch_lib())  # the CPU wheel has a torch/lib too
            self.assertEqual(cuda.server_env({"Path": "x"}), {"Path": "x"})
            for name in cuda.LIBS:
                (lib / name).touch()
            self.assertEqual(cuda.server_env({"Path": "x", "A": "1"}), {"Path": str(lib) + os.pathsep + "x", "A": "1"})
            self.assertEqual(cuda.server_env({}), {"PATH": str(lib)})
            self.select()
            with patch.object(rocm_env, "os", SimpleNamespace(name="nt", environ={"PATH": "y"})):
                self.assertEqual(rocm_env.server_env("sd-server"), {"PATH": str(lib) + os.pathsep + "y"})

    def test_a_cpu_pytorch_put_back_counts_as_no_card(self):
        driver = SimpleNamespace(cuInit=lambda _: 0, cuDeviceGetCount=lambda n: setattr(n._obj, "value", 1) or 0)
        with patch("ctypes.WinDLL", return_value=driver, create=True):
            for lib, want in ((ROOT, True), (None, False)):
                with patch.object(cuda, "torch_lib", return_value=lib):
                    self.assertEqual(cuda.available(), want)

    def test_missing_card_is_refused_before_any_work(self):
        self.select()
        page = ROOT.parent / "samples/color/pages/pc_e37p02.jpg"
        job = self.home / "job"
        with patch.object(cuda, "available", return_value=False), contextlib.redirect_stdout(io.StringIO()) as out:
            code = pipeline.main([str(page), "--job", str(job)])
        self.assertEqual(code, dml_runtime.FAILED)  # not 2: the runner would move its whole queue to failed/
        self.assertIn("The NVIDIA GPU is unavailable", out.getvalue())
        self.assertFalse(job.exists())
        self.assertEqual(dml_runtime.recovery(), cuda.RECOVERY)  # what the command and the runner say for FAILED
        cuda.select(None)
        self.assertEqual(dml_runtime.recovery(), dml_runtime.RECOVERY)

    def test_the_runner_keeps_its_queue_and_says_what_to_do(self):
        import runner
        self.select()
        for name in ("a.cbz", "b.cbz"):
            (self.home / "inbox").mkdir(exist_ok=True)
            with zipfile.ZipFile(self.home / "inbox" / name, "w") as z:
                z.writestr("page.png", name)
        gone = SimpleNamespace(wait=lambda *_: dml_runtime.FAILED, poll=lambda: dml_runtime.FAILED,
                               returncode=dml_runtime.FAILED)
        with patch.object(runner.runtime_os, "popen", return_value=gone) as started, \
                patch.object(runner, "system_log", return_value=contextlib.nullcontext()), \
                patch.object(runner, "GpuLock", return_value=contextlib.nullcontext()), \
                patch.object(runner, "gpu_used_mb", return_value=0), patch.object(runner.signal, "signal"), \
                patch.object(runner, "ready_inputs", lambda d, _: sorted(d.iterdir())), \
                patch.object(runner.runtime_os, "lock", lambda *_, **__: None), contextlib.redirect_stdout(io.StringIO()) as out:
            runner.main(["--root", str(self.home), "--once"])
        self.assertEqual(started.call_count, 1)
        self.assertEqual(sorted(f.name for f in (self.home / "inbox").iterdir()), ["a.cbz", "b.cbz"])
        self.assertEqual(list((self.home / "failed").iterdir()), [])
        self.assertIn(cuda.RECOVERY, out.getvalue())

    def test_a_card_that_did_not_pass_setup_stays_unused(self):
        """A setup that stopped half way leaves the CUDA PyTorch without the choice."""
        page = str(ROOT.parent / "samples/color/pages/pc_e37p02.jpg")
        with patch.dict(os.environ), patch.object(languages, "stranger", side_effect=KeyboardInterrupt):
            for windows, want in ((False, "0"), (True, "-1")):
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # (the shell's own choice doesn't make the card verified)
                with patch.object(runtime_os, "WINDOWS", windows), contextlib.suppress(KeyboardInterrupt):
                    pipeline.main([page, "--job", str(self.home / "j"), "--workers", "1"])
                self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), want)

    def test_setup_keeps_the_choice_only_after_the_card_passed(self):
        import detect
        import export_glyph
        dml_runtime.CONFIG.parent.mkdir(parents=True)
        dml_runtime.CONFIG.write_text("{}", encoding="utf-8")
        common = (patch.object(cuda, "card", return_value=CARD), patch.object(detect, "glyph_pytorch"),
                  patch.object(runtime_os, "replace", os.replace))
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for p in common:
                stack.enter_context(p)
            with patch.object(export_glyph, "validate", side_effect=RuntimeError("parity")), \
                    self.assertRaisesRegex(RuntimeError, "parity"):
                setup.setup_cuda(False)
            stack.enter_context(patch.object(export_glyph, "validate"))
            with patch.object(setup, "probe", return_value="Available devices:"), \
                    self.assertRaisesRegex(setup.models.Fail, "no CUDA device"):
                setup.setup_cuda(False)
            self.assertFalse(cuda.requested())
            self.assertTrue(dml_runtime.CONFIG.exists())
            with patch.object(setup, "probe", return_value="  CUDA0: GeForce"):
                setup.setup_cuda(True)
                self.assertFalse(cuda.requested())  # --check never changes the selection
                setup.setup_cuda(False)
        self.assertTrue(cuda.requested())
        self.assertFalse(dml_runtime.CONFIG.exists())

    def test_lama_finishes_a_crop_too_large_for_the_card_on_the_cpu(self):
        import erase
        import numpy as np
        import torch
        seen, trouble = [], "The following operation failed in the TorchScript interpreter.\nCUDA out of memory. Tried"

        def load(_, map_location):
            def model(image, mask):
                seen.append((map_location, image.shape))
                if map_location == "card":
                    raise RuntimeError(trouble)  # (what TorchScript raises, not torch.OutOfMemoryError)
                return image * (1 - mask)
            return SimpleNamespace(eval=lambda: model)

        rgb, mask = np.full((40, 300, 3), 200, np.uint8), np.zeros((40, 300), bool)
        mask[10:20, 50:90] = True
        tensor_to = torch.Tensor.to
        with patch.object(erase, "DEV", "card"), patch.object(torch.jit, "load", side_effect=load) as loads, \
                patch.object(torch.Tensor, "to", lambda t, dev: tensor_to(t, "cpu")), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            lama = erase.Lama("lama.pt")
            for _ in range(2):
                got = lama(rgb, mask)
        self.assertTrue((got[mask] == 0).all() and (got[~mask] == 200).all())
        self.assertEqual([d for d, _ in seen], ["card", "cpu"] * 2)
        self.assertEqual({shape for _, shape in seen}, {(1, 3, 256, 512)})  # the same padded crop on both
        self.assertEqual(loads.call_count, 2)  # the CPU copy is loaded once
        self.assertIn("300x40 crop", out.getvalue())
        with patch.object(erase, "DEV", "card"), patch.object(torch.jit, "load", side_effect=load), \
                patch.object(torch.Tensor, "to", lambda t, dev: tensor_to(t, "cpu")):
            lama = erase.Lama("lama.pt")
            trouble = "another error"
            with self.assertRaisesRegex(RuntimeError, "another error"):  # only memory is worked around
                lama(rgb, mask)
            trouble = "CUDA out of memory"
            with patch.object(runtime_os, "WINDOWS", False), self.assertRaisesRegex(RuntimeError, "out of memory"):
                lama(rgb, mask)  # Linux: the page fails, as before

    def lane(self, total, free, windows):
        """A GpuLane on a fake card: -> (the lane, the ceilings it set, GB)."""
        caps = []
        card = SimpleNamespace(
            is_available=lambda: True, get_device_properties=lambda _: SimpleNamespace(total_memory=int(total * 2**30)),
            mem_get_info=lambda: (int(free * 2**30), int(total * 2**30)),
            set_per_process_memory_fraction=lambda f, _: caps.append(round(f * total, 2)))
        mods = dict(torch=SimpleNamespace(cuda=card, version=SimpleNamespace(hip=None if windows else "7.2")),
                    erase=SimpleNamespace(Lama=lambda _: None, art_eraser=lambda *_: None),
                    detect=SimpleNamespace(load_models=lambda: (None, None, None)),
                    ocr_route=SimpleNamespace(reader=lambda *_: None))
        with patch.dict(sys.modules, mods), patch.object(runtime_os, "WINDOWS", windows):
            return pipeline.GpuLane("lama", ROOT, 10), caps

    def test_the_ceiling_stays_inside_the_cards_free_memory(self):
        lane, caps = self.lane(6, 4.96, True)
        self.assertEqual((lane.small, lane.device, caps), (True, "cuda", [4.76]))
        lane, caps = self.lane(24, 22.5, True)
        self.assertEqual((lane.small, caps), (False, [10]))
        lane, caps = self.lane(16, 3, False)  # Linux: as it was, whatever else holds the card
        self.assertEqual((lane.small, lane.device, caps), (False, "rocm", [10]))
        self.assertFalse(self.lane(8, 7.5, False)[0].small)  # ... and a small card still reads and erases page by page
        self.assertEqual(self.lane(6, 0.1, True)[1], [1])  # a full card: a page may fail, not the whole run


if __name__ == "__main__":
    unittest.main()
