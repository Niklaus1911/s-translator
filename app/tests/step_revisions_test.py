"""Resume must discard stale readings and erasures in dependency order. No models or network."""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline  # noqa: E402


class Prepared(Exception):
    """Stop after normal resume and cleanup, before workers, models or API clients start."""


def prepare(args):
    with patch.object(pipeline, "Status", side_effect=Prepared), patch.object(os, "sync"), \
            patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
        try:
            pipeline.main(args)
        except Prepared:
            return
    raise AssertionError("job never reached the end of resume preparation")


def check(revisions, expected):
    current = pipeline.STEP_REVS
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        job = base / "job"
        for name in ("1", "2"):
            Image.new("RGB", (32, 32), "white").save(base / f"{name}.png")
        args = [str(base / "1.png"), str(base / "2.png"), "--job", str(job), "--sequential", "--mode", "fast"]
        prepare(args)
        record = job / "job.json"
        meta = json.loads(record.read_text())
        assert len(meta["pages"]) == 2 and meta["revs"] == current
        if revisions is None:
            del meta["revs"]
        else:
            meta["revs"] = revisions
        record.write_text(json.dumps(meta))
        # Page 1 reached translation, page 2 only reading. Neither may gain a step on resume.
        progress = pipeline.Progress(job)
        marked = (progress.STEPS, ("read",))
        for pg, steps in zip(meta["pages"], marked, strict=True):
            for step in steps:
                (progress.d / f"{pg['stem']}.{step}").touch()
        artifacts = [job / "translation.json", job / "translation_final.json", job / "timing.json",
                     job / "letter/result.png", job / "final/result.png"]
        for f in artifacts:
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(b"sentinel")
        prepare([*args, "--resume"])
        assert json.loads(record.read_text())["revs"] == current
        for pg, steps in zip(meta["pages"], marked, strict=True):
            got = tuple(s for s in progress.STEPS if progress.done(pg["stem"], s))
            assert got == tuple(s for s in steps if s in expected), (revisions, pg, got)
        for f in artifacts:
            assert f.exists() == ("translate" in expected), (revisions, f)
        print(f"ok: {revisions} -> keep {expected}")


if __name__ == "__main__":
    now = pipeline.STEP_REVS
    check(None, ())
    check({"read": 3, "erase": 5}, ())
    check({**now, "read": 3}, ())
    check({**now, "erase": 5}, ("read",))
    check(dict(now), pipeline.Progress.STEPS)
    print("step revisions: all passed")
