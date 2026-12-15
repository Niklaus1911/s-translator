"""Optional real-weight parity test for the ONNX export; never claims DirectML execution.

Run after installing the base models, ONNX and ONNX Runtime. No network or GPU is required.
From app/: python -X utf8 -I tests/glyph_export_test.py [--full]
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"


def cpu_predict(path):
    import onnxruntime as ort
    session = shape = None

    def run(tile):
        nonlocal session, shape
        if tile.shape != shape:
            session = None
            options = ort.SessionOptions()
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.intra_op_num_threads = 2
            options.add_free_dimension_override_by_name("height", tile.shape[2])
            options.add_free_dimension_override_by_name("width", tile.shape[3])
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            assert session.get_providers() == ["CPUExecutionProvider"]
            assert tuple(session.get_inputs()[0].shape) == tile.shape
            shape = tile.shape
        return session.run(["glyph"], {"image": tile})[0]
    return run


def main(full):
    import numpy as np
    import torch
    from PIL import Image
    import detect
    import export_glyph
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="S-translator 字形 ") as tmp:
        path = Path(tmp) / "model" / "glyph.onnx"
        with patch.object(export_glyph, "GRAPH", path):
            try:
                export_glyph.ensure_model(check=True)
            except RuntimeError:
                assert not path.parent.exists()
            else:
                raise AssertionError("check unexpectedly created an ONNX file")
            assert export_glyph.ensure_model(check=False) == path
            before = path.stat().st_mtime_ns
            assert export_glyph.ensure_model(check=True) == path and path.stat().st_mtime_ns == before
            predict = cpu_predict(path)
            export_glyph.validate(predict)
            actual = detect.glyph_reader(predict)
            reference = detect.glyph_reader(detect.glyph_pytorch("cpu"))
            with Image.open(export_glyph.SAMPLE) as ko, Image.open(ROOT.parent / "samples/zh/pages/pc_e06p01.jpg") as zh:
                cases = [ko.crop((914, 2478, 1265, 2731)), zh.resize((1317, 863))]
                if full:
                    cases.append(ko)
                for im in cases:
                    expected, got = reference(im), actual(im)
                    diff = np.count_nonzero(expected != got)
                    ink = np.count_nonzero(expected)
                    print(f"PyTorch CPU vs ORT CPU, {im.size}: {diff} mask differences, {ink} ink pixels", flush=True)
                    assert ink > 100 and diff <= ink // 1000
            path.with_suffix(".json").write_text("{}", encoding="utf-8")
            try:
                export_glyph.ensure_model(check=True)
            except RuntimeError:
                assert path.stat().st_mtime_ns == before
            else:
                raise AssertionError("accepted a damaged export stamp")
    print("ok: dynamic glyph export and mask parity on CPU only")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="also segment a complete 2481 x 3503 page twice")
    main(ap.parse_args().full)
