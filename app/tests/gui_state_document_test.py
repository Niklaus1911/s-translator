"""Missing, damaged and non-object gui.json documents must not prevent desktop startup. No GPU."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gui  # noqa: E402

app = gui.QtWidgets.QApplication([sys.argv[0]])
failures = []
with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)
    for name, content in (("missing", None), ("truncated", '{"chapters":'), ("null", "null"),
                          ("array", "[]"), ("number", "7"), ("string", '"damaged"'), ("object", "{}")):
        state = tmp / f"{name}.json"
        if content is not None:
            state.write_text(content)
        win = None
        try:
            win = gui.Main(state, tmp / "jobs")
            assert win.chapters == []
            saved = json.loads(state.read_text())
            assert isinstance(saved, dict) and saved["chapters"] == []
            print(f"ok: {name} state opens and saves a usable list")
        except Exception as e:
            failures.append(name)
            print(f"FAIL: {name} state: {type(e).__name__}: {e}")
        finally:
            if win is not None:
                win.close()
    state = tmp / "kept.json"
    ch = gui.Chapter("synthetic", [], "synthetic", str(tmp), dict(gui.DEFAULT_OPTS), state=gui.RUNNING)
    state.write_text(json.dumps({"chapters": [ch.to_json()]}))
    win = gui.Main(state, tmp / "jobs")
    assert len(win.chapters) == 1 and win.chapters[0].state == gui.STOPPED
    win.close()
    print("ok: valid saved chapters remain present and running chapters reopen stopped")
if failures:
    raise AssertionError(f"{len(failures)} checks failed")
print("all passed")
