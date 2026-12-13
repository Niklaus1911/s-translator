"""PaddleOCR-VL over the Korean/Chinese test crops (fresh server, one request at a time) while the GPU's core and
memory clocks, load and power are sampled 20 times a second. For the GFXOFF slowdown: are the clocks low?
Run: .venv/bin/python -I benchmarks/paddle_clocks.py [label] [crops root]"""
import json, sys, threading, time
from pathlib import Path
from statistics import median
B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(B))
from PIL import Image  # noqa: E402
from ocr_engines import eng_llama  # noqa: E402
from pipeline import LlamaServer, PADDLE  # noqa: E402
D = Path("/sys/class/drm/card1/device"); H = next(D.glob("hwmon/hwmon*"))
rd = lambda f: int(f.read_text())
crops = []
ROOT_CROPS = Path(sys.argv[2]) if len(sys.argv) > 2 else B / "out/crops"  # e.g. out/jobs/gfx1/crops
for rf in sorted(ROOT_CROPS.glob("*/ocr_routed.json")):
    crops += [rf.parent / f for f, v in json.loads(rf.read_text()).items() if v["lang"] in ("ko", "zh")]
ims = [Image.open(c).convert("RGB") for c in crops]
out = B / "out/paddle_clocks"; out.mkdir(parents=True, exist_ok=True)
srv = LlamaServer(["-m", str(PADDLE / "PaddleOCR-VL-1.6-GGUF.gguf"), "--mmproj",
                   str(PADDLE / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf"), "--temp", "0", "-ngl", "99", "-c", "8192"],
                  out / "server.log")
f = eng_llama(srv.start(180))
samples, stop = [], threading.Event()
def sample():
    while not stop.is_set():
        samples.append((rd(H / "freq1_input") / 1e6, rd(H / "freq2_input") / 1e6, rd(D / "gpu_busy_percent"),
                        rd(H / "power1_average") / 1e6))
        time.sleep(0.05)
th = threading.Thread(target=sample); th.start()
try:
    t = time.time(); res = [f(im) for im in ims]; dt = time.time() - t
finally:
    stop.set(); th.join(); srv.close()
busy = [s for s in samples if s[2] > 5]
label = sys.argv[1] if len(sys.argv) > 1 else "now"
print(f"[{label}] {len(ims)} crops in {dt:.1f} s ({dt / len(ims):.2f} s/crop); performance level "
      f"{(D / 'power_dpm_force_performance_level').read_text().strip()}")
print(f"  while busy ({len(busy)} of {len(samples)} samples): core clock median {median(s[0] for s in busy):.0f} MHz, "
      f"memory clock median {median(s[1] for s in busy):.0f} MHz, power median {median(s[3] for s in busy):.0f} W")
from collections import Counter
print("  memory clock while busy (MHz: share):", {k: f"{v / len(busy):.0%}" for k, v in sorted(Counter(round(s[1]) for s in busy).items())})
(out / f"{label}.json").write_text(json.dumps({"seconds": dt, "samples": samples, "readings": res}, ensure_ascii=False))
