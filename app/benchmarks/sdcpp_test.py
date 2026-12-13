"""FLUX.2-klein-4B on stable-diffusion.cpp (Vulkan) vs the PyTorch/diffusers setup, on the 27 synthetic
benchmark cases (scored against the true background) and timed.

  .venv/bin/python -I benchmarks/sdcpp_test.py run [tag] [extra sd-cli args...]   -> out/synth/res_sdcpp_<tag>/NN.png
  then: .venv/bin/python -I benchmarks/synth_bench.py score   (picks up every res_* folder listed in ERASERS env)

One sd-cli process per case (model load excluded from the timing by reading sd-cli's own sampling time
where available; wall time is also recorded).
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/, models/ and fonts/
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]  # rocm_env; synth_bench
from rocm_env import server_env  # noqa: E402
SD = Path(os.environ.get("SD_CLI") or ROOT / "models/_src_sdcpp/build-hip/bin/sd-cli")  # the HIP build; res_sdcpp_q8 is
# the Vulkan build's (build-vk), which hard-hung the PC under load (FINDINGS, "Later the same day")
M = ROOT / "models/sdcpp"
CASES = ROOT / "out/synth/cases"
PROMPT = os.environ.get("SD_PROMPT", "Remove the text and reconstruct the background.")


def run(tag="q8", extra=()):
    meta = json.loads((CASES / "cases.json").read_text())
    od = ROOT / f"out/synth/res_sdcpp_{tag}"
    od.mkdir(parents=True, exist_ok=True)
    tmp = od / "_tmp"
    tmp.mkdir(exist_ok=True)
    side = int(os.environ.get("SD_SIDE", "768"))
    rows = []
    only = os.environ.get("SD_CASES")
    if only:
        meta = [c for c in meta if c["id"] in {int(x) for x in only.split(",")}]
    prefill = os.environ.get("SD_PREFILL")  # e.g. "lama": start from that eraser's result and only refine it
    for c in meta:
        i = c["id"]
        win = Image.open(CASES / f"{i:02d}_win.png").convert("RGB")
        start = Image.open(ROOT / f"out/synth/res_{prefill}/{i:02d}.png").convert("RGB") if prefill else win
        mask = Image.open(CASES / f"{i:02d}_mask.png").convert("L")
        s = side / max(win.size)
        W, H = max(16, int(round(win.width * s / 16)) * 16), max(16, int(round(win.height * s / 16)) * 16)
        start.resize((W, H), Image.LANCZOS).save(tmp / "in.png")
        mask.resize((W, H), Image.NEAREST).save(tmp / "mask.png")
        cmd = [str(SD), "--diffusion-model", str(M / "flux-2-klein-4b-Q8_0.gguf"),
               "--llm", str(M / "Qwen3-4B-Q8_0.gguf"), "--vae", str(M / "full_encoder_small_decoder.safetensors"),
               "-i", str(tmp / "in.png"), "--mask", str(tmp / "mask.png"), "-r", str(tmp / "in.png"),
               "-p", PROMPT, "--cfg-scale", "1", "--steps", "4", "--sampling-method", "euler",
               "--strength", os.environ.get("SD_STRENGTH", "1.0"), "-W", str(W), "-H", str(H),
               "--seed", "0", "-o", str(tmp / "out.png"), *extra]
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=server_env(str(SD)))  # PyTorch's ROCm
        wall = time.time() - t
        log = p.stdout + p.stderr
        if p.returncode != 0 or not (tmp / "out.png").exists():
            print(f"case {i}: FAILED rc={p.returncode}\n" + log[-1500:])
            return
        m = re.findall(r"sampling completed, taking ([\d.]+)s", log)
        samp = float(m[-1]) if m else float("nan")
        res = Image.open(tmp / "out.png").convert("RGB").resize(win.size, Image.LANCZOS)
        res.save(od / f"{i:02d}_raw.png")
        # identical post-processing to the PyTorch FLUX path (colour-drift correction, smooth-surround
        # colour matching, 1-2 px soft edge)
        from synth_bench import postprocess
        cm = np.asarray(mask) > 127
        out = postprocess(np.asarray(win), cm, np.asarray(res, np.float32))
        Image.fromarray(out).save(od / f"{i:02d}.png")
        (tmp / "out.png").unlink()
        rows.append({"id": i, "wall": wall, "sampling": samp})
        print(f"case {i:2d}: wall {wall:5.1f}s  sampling {samp:5.1f}s  {W}x{H}", flush=True)
        if i == 0:
            (od / "first_log.txt").write_text(log)
    (od / "times.json").write_text(json.dumps(rows, indent=1))
    print(f"mean wall {np.mean([r['wall'] for r in rows]):.1f}s, mean sampling {np.nanmean([r['sampling'] for r in rows]):.1f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else "q8", sys.argv[3:])
