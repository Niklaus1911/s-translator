"""Concurrent status writes must not overwrite a newer phase with an old snapshot. No GPU."""
import json
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import Progress, Status  # noqa: E402


class DelayedLock:
    def __init__(self):
        self.lock = threading.Lock()
        self.waiting, self.resume = threading.Event(), threading.Event()

    def __enter__(self):
        if threading.current_thread().name == "delayed-status":
            self.waiting.set()
            assert self.resume.wait(5), "timed out waiting to resume writer"
        self.lock.acquire()

    def __exit__(self, *args):
        self.lock.release()


with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
    root = Path(tmp)
    status = Status.__new__(Status)
    status.f, status.prog = root / "status.json", Progress(root)
    status.n, status.failed, status.lettered = 1, {}, set()
    status.t0, status.phase = 1, "reading"
    status.lock, status.stop = DelayedLock(), threading.Event()
    status.write()
    assert json.loads(status.f.read_text())["read"] == 0
    print("ok: empty progress writes a valid status")
    thread = threading.Thread(target=status.write, name="delayed-status", daemon=True)
    thread.start()
    assert status.lock.waiting.wait(5), "writer did not reach the lock"
    try:
        status.prog.mark("p", "read")
        status.close()
        assert json.loads(status.f.read_text())["phase"] == "done"
    finally:
        status.lock.resume.set()
        thread.join(5)
    assert not thread.is_alive()
    result = json.loads(status.f.read_text())
    assert result["phase"] == "done", f"in-flight writer restored stale phase: {result['phase']}"
    assert result["read"] == 1, "in-flight writer restored stale progress counts"
    print("ok: an in-flight writer cannot undo the final phase or progress counts")
    before = status.f.read_bytes()
    with patch("pipeline.os.replace", side_effect=OSError("unavailable")):
        status.write()
    assert status.f.read_bytes() == before
    print("ok: a failed replacement preserves the last valid status")
print("all passed")
