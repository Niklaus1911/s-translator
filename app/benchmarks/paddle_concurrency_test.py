"""Does PaddleOCR-VL (llama-server, 4 slots) give the same text when crops are sent 4 at a time instead of one at a
time? On every Korean/Chinese crop of the test pages: one pass sequential, one pass with 4 requests in flight;
prints how many readings differ and the time of each pass.
Run: .venv/bin/python -I benchmarks/paddle_concurrency_test.py"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(B))
from PIL import Image  # noqa: E402

from ocr_engines import eng_llama  # noqa: E402
from pipeline import LlamaServer, PADDLE  # noqa: E402

crops = []
for routed_f in sorted((B / "out/crops").glob("*/ocr_routed.json")):
    routed = json.loads(routed_f.read_text())
    crops += [routed_f.parent / f for f, v in routed.items() if v["lang"] in ("ko", "zh")]
print(len(crops), "Korean/Chinese crops")
out = B / "out/paddle_concurrency"
out.mkdir(parents=True, exist_ok=True)
ims = [Image.open(c).convert("RGB") for c in crops]


def cold_pass(workers):
    """A freshly started server (llama-server caches earlier requests), then every crop once."""
    srv = LlamaServer(["-m", str(PADDLE / "PaddleOCR-VL-1.6-GGUF.gguf"), "--mmproj",
                       str(PADDLE / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf"), "--temp", "0", "-ngl", "99", "-c", "8192"],
                      out / f"server{workers}.log")
    f = eng_llama(srv.start(180))
    try:
        t = time.time()
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(f, ims))
        return res, time.time() - t
    finally:
        srv.close()


seq, t_seq = cold_pass(1)
par, t_par = cold_pass(4)
seq2, t_seq2 = cold_pass(1)
d = [(str(c.relative_to(B / "out/crops")), a, b) for c, a, b in zip(crops, seq, par) if a != b]
d2 = sum(a != b for a, b in zip(seq, seq2))
print(f"fresh server each pass: sequential {t_seq:.1f} s, 4 at a time {t_par:.1f} s, sequential again {t_seq2:.1f} s")
print(f"readings that differ: 4-at-a-time vs sequential {len(d)} of {len(crops)}; sequential vs sequential {d2}")
for x in d[:10]:
    print("  ", x)
(out / "result.json").write_text(json.dumps({"seq": seq, "par": par, "seq2": seq2}, ensure_ascii=False, indent=1))
