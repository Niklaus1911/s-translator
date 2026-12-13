"""A finished command must not leave cached pages marked working. No GPU or HTTP server needed."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    job = Path(directory)
    (job / "pages").mkdir()
    (job / "pages/p.png").write_bytes(b"page")
    (job / "progress").mkdir()
    (job / "progress/_current.gpu").write_text("read p")
    (job / "job.json").write_text(json.dumps({"pages": [{"stem": "p", "file": "p.png"}]}))
    for state, code, crashed in ((web.STOPPING, 130, False), (web.RUNNING, 1, False),
                                 (web.RUNNING, -9, True)):
        lib = web.Library.__new__(web.Library)
        ch = web.WebChapter("test", [], "test", str(job), {})
        ch.begin()
        lib.current, lib.proc, lib.active = ch, None, True
        lib.job_of = lambda chapter: job
        lib.save = lambda: None
        lib.next = lambda: None
        assert lib.scan_pages(ch)[0].working == "reading…"
        ch.state = state
        lib.finished(ch, code, crashed)
        assert lib.scan_pages(ch)[0].working is None, f"{ch.state} page is still marked working"
        print(f"ok: {ch.state} clears cached working state immediately")
    ch.scan = None
    lib.finished(ch, -1, True)
    assert lib.scan_pages(ch)[0].working is None
    print("ok: finishing without a page cache also works")
print("all passed")
