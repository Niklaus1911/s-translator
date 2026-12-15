"""Run one CC BY Pepper&Carrot page through the real Fast vision models. No translation API.

After setup.cmd --models=base, run from the project root:
  app\\.venv\\Scripts\\python.exe -I -X utf8 app\\tests\\windows_vision_smoke.py
After a DirectML setup on supported hardware, add --expect-device directml. This checks
the glyph model's execution provider; the remaining PyTorch models stay on the CPU.
Hayai reads the Korean sign; the English word is supplied. See samples/color/LICENSE.txt.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image, ImageChops

APP = Path(__file__).resolve().parents[1]
SAMPLE = APP.parent / "samples/color/pages/pc_e37p02.jpg"


def check(root, device):
    page, job = root / "현상수배.png", root / "vision job"
    script, output = root / "script.json", root / "sample.en.cbz"
    with Image.open(SAMPLE) as im:
        im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        assert im.size == (725, 1024)
        im.save(page)
    block = {"files": ["00.png"], "src": "현상수배", "text": "WANTED"}
    script.write_text(json.dumps({"p001": {"lang": "en", "blocks": [block]}}, ensure_ascii=False), encoding="utf-8")
    # Use only the files setup installed, not a developer's Hub cache. PADDLE_OFF selects
    # Hayai's real local reading; --script bypasses translation and all shortening calls.
    env = dict(os.environ, HF_HOME=str(root / "hf"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               TRANSFORMERS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1", PADDLE_OFF="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for key in ("DEEPSEEK_API_KEY", "HF_TOKEN", "PIPELINE_KILL_AT"):
        env.pop(key, None)
    if device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    cmd = [sys.executable, "-I", "-X", "utf8", "pipeline.py", page, "--private", "--sequential",
           "--mode", "fast", "--script", script, "--job", job, "-o", output]
    result = subprocess.run(cmd, cwd=APP, env=env, timeout=600)
    if result.returncode:
        # This temporary job contains only the bundled, public page.
        log = job / "private.log"
        if log.exists():
            print(log.read_text(encoding="utf-8", errors="replace")[-2000:], file=sys.stderr)
        result.check_returncode()

    summary = json.loads((job / "timing.json").read_bytes())["summary"]
    assert summary["pytorch_device"] == "cpu", summary
    glyph = (summary.get("directml") or {}).get("glyph") or {}
    if device == "directml":
        assert glyph.get("provider") == "DmlExecutionProvider" and glyph["calls"] >= 1, summary
    else:
        assert not glyph.get("calls"), glyph
    assert summary["pages"] == 1 and not (summary["failed"] or summary["kept_untranslated"]), summary
    assert summary["usage"]["requests"] == 0 and not (job / "paddle_server.log").exists()
    stages = ("read: detect koharu", "read: detect ogkalu", "read: glyph segmenter", "read: ocr hayai", "erase: lama")
    for stage in stages:
        assert summary["profile"][stage]["calls"] == 1, (stage, summary["profile"])
    ocr = json.loads((job / "crops/p001/ocr_routed.json").read_bytes())
    assert set(ocr) == {"00.png"}, ocr
    reading = ocr["00.png"]
    assert reading["lang"] == "ko" and reading["engine"].startswith("hayai"), reading
    assert sum("가" <= c <= "힣" for c in reading["text"]) >= 2, reading

    layout, = json.loads((job / "letter/p001.layout.json").read_bytes())
    assert layout["text_box"] and "".join(layout["lines"]).replace("-", "") == "WANTED", layout
    final = job / "final/p001.png"
    with Image.open(page) as original, Image.open(job / "erase/p001.ours.png") as clean, Image.open(final) as after:
        assert ImageChops.difference(original.convert("RGB"), clean.convert("RGB")).getbbox(), "no erasure"
        assert ImageChops.difference(clean.convert("RGB"), after.convert("RGB")).getbbox(), "no lettering"
    with zipfile.ZipFile(output) as z:
        assert z.namelist() == [page.name] and z.testzip() is None
        assert z.read(page.name) == final.read_bytes()
    print(f"ok: {device}, both detectors, glyphs, Hayai ({reading['text']}), LaMa, supplied WANTED and CRC-checked CBZ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-device", choices=("cpu", "directml"), default="cpu",
                        help="require the selected glyph backend without changing the saved configuration")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="s-translator vision ") as work:
        check(Path(work), args.expect_device)
