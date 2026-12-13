"""A durable step mark wins over a lane left behind by a crash. No GPU or models."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import Progress  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
    prog = Progress(Path(tmp))
    assert prog.interrupted() == []
    print("ok: a clean job has no interruptions")
    for step in Progress.STEPS:
        stem = step + "_page"
        lane = "net" if step == "translate" else "gpu"
        prog.enter(lane, stem, step)
        assert prog.interrupted() == [(step, stem, 1)]
        prog.enter(lane, stem, step)
        prog.mark(stem, step)
        got = prog.interrupted()
        assert got == [], f"{step}: completed work was counted as interrupted: {got}"
        assert stem not in prog.left_out(), f"{step}: a successfully completed page was left out"
        assert not (prog.d / f"_current.{lane}").exists()
        print(f"ok: {step} completed before a crash is kept, not left out")
    for attempt in (1, 2):
        prog.enter("gpu", "hanging", "read")
        assert prog.interrupted() == [("read", "hanging", attempt)]
    assert "hanging" in prog.left_out()
    print("ok: two genuinely interrupted attempts still leave the page out")
    (prog.d / "_current.gpu").write_text("broken")
    assert prog.interrupted() == []
    assert not (prog.d / "_current.gpu").exists()
    print("ok: a malformed lane is discarded")
print("all passed")
