"""Export the installed glyph segmenter locally. No network, new model, precision conversion or model redistribution."""
import json
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import runtime_os  # noqa: E402
from fetch_models import sha256  # noqa: E402

# Bump with changes to glyph_net, the export contract or the incompatible runtime versions.
GRAPH = ROOT / ".tools/onnx/glyph-v1.onnx"
SAMPLE = ROOT.parent / "samples/color/pages/pc_e37p02.jpg"  # public Pepper&Carrot, see samples/color/LICENSE.txt


def _export(path):
    import onnx
    import torch
    from detect import glyph_net
    model = torch.nn.Sequential(glyph_net(), torch.nn.Sigmoid()).eval()
    axes = {name: {2: "height", 3: "width"} for name in ("image", "glyph")}
    # The pinned 2.13 TorchScript exporter produces a single IR 8 graph using stock opset 17 operators.
    # Keep both spatial dimensions dynamic: short pages use the same 32px alignment as larger ones.
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "You are using the legacy TorchScript-based ONNX export", DeprecationWarning)
        torch.onnx.export(model, (torch.zeros(1, 3, 256, 320),), str(path), opset_version=17, dynamo=False,
                          input_names=["image"], output_names=["glyph"], dynamic_axes=axes)
    onnx.checker.check_model(str(path))


def ensure_model(*, check: bool) -> Path:
    """Validate the source and artifact. Runtime and --check never generate or repair any files."""
    from detect import GLYPH_WEIGHTS
    items = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    item = next(i for i in items if i["dir"] == GLYPH_WEIGHTS.parent.name)
    expected = item["files"][GLYPH_WEIGHTS.name]["sha256"]
    if not GLYPH_WEIGHTS.is_file() or sha256(GLYPH_WEIGHTS) != expected:
        raise RuntimeError("The installed glyph weights are missing or damaged; rerun setup.cmd --verify.")
    stamp = GRAPH.with_suffix(".json")
    try:
        saved = json.loads(stamp.read_text(encoding="utf-8"))
        if saved == {"source": expected, "graph": sha256(GRAPH)}:
            return GRAPH
    except (OSError, ValueError):
        pass
    if check:
        raise RuntimeError("The local glyph export is missing or damaged; rerun setup.cmd --backend=directml.")
    GRAPH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=GRAPH.parent) as tmp:
        graph, meta = Path(tmp) / GRAPH.name, Path(tmp) / stamp.name
        _export(graph)
        meta.write_text(json.dumps({"source": expected, "graph": sha256(graph)}), encoding="utf-8")
        runtime_os.replace(graph, GRAPH)
        runtime_os.replace(meta, stamp)
    return GRAPH


def validate(predict) -> None:
    """Check actual Korean ink on two different shapes against the exact CPU model, not an all-zero dummy."""
    import numpy as np
    from PIL import Image
    from detect import glyph_pixels, glyph_pytorch
    reference = glyph_pytorch("cpu")
    with Image.open(SAMPLE) as page:
        for box in ((900, 2496, 1284, 2752), (576, 2112, 1600, 3136)):
            arr = glyph_pixels(page.crop(box))
            tile = np.ascontiguousarray(arr.transpose(2, 0, 1))[None]
            expected = reference(tile)
            result = predict(tile)
            if not isinstance(result, np.ndarray) or result.shape != expected.shape or result.dtype != np.float32 \
                    or not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
                raise RuntimeError("Invalid glyph probabilities: expected a finite float32 mask of the input size.")
            ink = np.count_nonzero(expected > 0.5)
            changed = np.count_nonzero((expected > 0.5) != (result > 0.5))
            delta = np.abs(expected - result)
            # Floating-point accumulation order varies by GPU; reject material probability or mask differences.
            if ink < 100 or changed > ink // 1000 or delta.mean() > 1e-4 or delta.max() > 0.05:
                raise RuntimeError(f"Glyph parity failed on {arr.shape[:2]}: {changed}/{ink} ink pixels differ, "
                                   f"mean error {delta.mean():.6g}, maximum {delta.max():.6g}.")
