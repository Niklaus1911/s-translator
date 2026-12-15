"""Non-files and vanished entries must not stop the runner's queue discovery. No GPU or models."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runner  # noqa: E402

failures = []


def check(name, test):
    try:
        test()
    except Exception as e:
        failures.append(name)
        print(f"FAIL: {name}: {type(e).__name__}: {e}")
    else:
        print(f"ok: {name}")


def dangling(path, target):
    """A broken link, where this account may make one (Windows: Developer Mode or an administrator)."""
    try:
        path.symlink_to(target)
    except OSError as e:
        if os.name != "nt" or getattr(e, "winerror", None) != 1314:
            raise
        print("skip broken links: this Windows account can't make symlinks")


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)
    inbox = tmp / "queue"
    inbox.mkdir()
    dangling(inbox / "broken.cbz", inbox / "missing")
    (inbox / "folder.cbz").mkdir()
    first, last = inbox / "first.cbz", inbox / "last.ZIP"
    first.write_bytes(b"first")
    last.write_bytes(b"last")
    now = time.time()
    os.utime(first, (now - 20, now - 20))
    os.utime(last, (now - 10, now - 10))

    def ready():
        seen = {}
        assert runner.ready_inputs(inbox, seen) == []
        assert runner.ready_inputs(inbox, seen) == [first, last]
        last.write_bytes(b"still copying")
        assert runner.ready_inputs(inbox, seen) == [first]
    check("broken links and directories are ignored; stable archives stay oldest first", ready)

    def disappearing():
        vanished = inbox / "vanished.cbz"
        vanished.touch()
        stat = Path.stat

        def gone(self, *a, **kw):
            if self == vanished:
                raise FileNotFoundError("synthetic concurrent removal")
            return stat(self, *a, **kw)

        with patch.object(Path, "stat", gone):
            assert runner.ready_inputs(inbox, {}) == []
    check("an entry disappearing during discovery does not abort the scan", disappearing)

    def once():
        home = tmp / "runner"
        (home / "inbox/folder.cbz").mkdir(parents=True)
        dangling(home / "inbox/broken.zip", home / "gone")
        result = subprocess.run([sys.executable, "-I", str(ROOT / "runner.py"), "--root", str(home), "--once"],
                                capture_output=True, text=True, timeout=2)
        assert result.returncode == 0, result.stderr
        assert "runner stopped" in result.stdout
    check("the real --once command exits when only non-file archive names remain", once)

if failures:
    raise AssertionError(f"{len(failures)} checks failed")
print("all passed")
