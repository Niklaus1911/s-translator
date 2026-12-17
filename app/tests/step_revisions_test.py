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
    with patch.object(pipeline, "Status", side_effect=Prepared), patch.object(os, "sync", create=True), \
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
        read_cache = {}
        for pg, steps in zip(meta["pages"], marked, strict=True):
            for step in steps:
                (progress.d / f"{pg['stem']}.{step}").touch()
            ocr = job / "crops" / pg["stem"] / "ocr_routed.json"
            ocr.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps({"00.png": {"lang": "ko", "text": "안녕하세요"}}).encode()
            ocr.write_bytes(data)
            read_cache[ocr] = data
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
        if "read" in expected:
            assert all(p.read_bytes() == data for p, data in read_cache.items()), revisions
        print(f"ok: {revisions} -> keep {expected}")


def check_interrupted(step, completed):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        job = base / "job"
        images = [base / f"{n}.png" for n in (1, 2)]
        for image in images:
            Image.new("RGB", (32, 32), "white").save(image)
        args = [*map(str, images), "--job", str(job), "--workers", "1", "--mode", "fast"]
        prepare(args)
        record = job / "job.json"
        meta = json.loads(record.read_text())
        meta["revs"][step] -= 1
        record.write_text(json.dumps(meta))
        earlier, stem = [p["stem"] for p in meta["pages"]]
        progress = pipeline.Progress(job)

        # One earlier attempt really stopped. The latest one may have stopped only after its durable mark,
        # but before leaving the lane. Invalidation must not make those two histories indistinguishable.
        progress.enter("gpu", stem, step)
        assert progress.interrupted() == [(step, stem, 1)]
        progress.enter("gpu", stem, step)
        with patch.object(os, "sync", create=True):
            for done in ("read", "erase"):
                progress.mark(earlier, done)
            for done in progress.STEPS[:progress.STEPS.index(step) + int(completed)]:
                progress.mark(stem, done)
        progress.enter("net", earlier, "translate")

        prepare([*args, "--resume"])
        assert not progress.done(stem, step), (step, completed)
        assert not list(progress.d.glob("_current.*"))
        assert not list(progress.d.glob("*.translate.stops"))
        expected = 1 if completed else 2
        assert (progress.d / f"{stem}.{step}.stops").read_text() == str(expected), (step, completed)
        assert progress.left_out() == ({} if completed else {stem: f"{step}: stopped the job 2 times"})
        print(f"ok: stale {step} stage that {'completed stays eligible' if completed else 'stopped twice is left out'}")


if __name__ == "__main__":
    now = pipeline.STEP_REVS
    check(None, ())
    check({"read": 3, "erase": 5}, ())
    check({**now, "read": 3}, ())
    check({**now, "erase": 5}, ("read",))
    check({"read": 4, "erase": 9}, ("read",))
    check({"read": 4, "erase": 8}, ("read",))
    check({"read": 4, "erase": 6}, ("read",))
    check({"read": 4, "erase": 7}, ("read",))
    check(dict(now), pipeline.Progress.STEPS)
    for step in ("read", "erase"):
        check_interrupted(step, completed=True)
        check_interrupted(step, completed=False)
    print("step revisions: all passed")
