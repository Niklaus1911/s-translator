"""A helper that cannot start must release the page editor and allow retries. No GPU or .env."""
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gui  # noqa: E402
import cli  # noqa: E402

app = gui.QtWidgets.QApplication([sys.argv[0]])
with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)
    main = gui.Main(tmp / "gui.json", tmp / "jobs")
    viewer = gui.Viewer(main)
    done, failed = [], []
    viewer.editor.busy(True, "Finding the balloons…")
    with patch.object(cli, "PY", tmp / "missing-python"):
        viewer.run_helper(["balloons", tmp, "p"], done.append, failed=lambda: failed.append(True))
        until = time.time() + 2
        while time.time() < until and viewer.helper is not None:
            app.processEvents()
            time.sleep(0.01)
    assert viewer.helper is None, "failed-to-start helper remains set: Edit text cannot retry"
    assert failed == [True] and done == []
    assert viewer.editor.go.isEnabled() and "didn't work" in viewer.editor.status.text()
    print("ok: failed helper launch releases the editor and invokes failure once")

    # A real process exits on this missing synthetic job before any renderer or model is loaded.
    viewer.run_helper(["balloons", tmp / "missing-job", "p"], done.append, failed=lambda: failed.append(True))
    until = time.time() + 5
    while time.time() < until and viewer.helper is not None:
        app.processEvents()
        time.sleep(0.01)
    assert viewer.helper is None and failed == [True, True] and done == []
    print("ok: a subsequent helper can start and normal command errors still release it")
    viewer.close()
    main.close()
print("all passed")
