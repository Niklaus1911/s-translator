"""Runner archives and their settings move together, including collisions and failures. No GPU."""
import errno
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runner  # noqa: E402

failures = []


def check(name, test):
    try:
        test()
    except AssertionError as e:
        failures.append(name)
        print(f"FAIL: {name}: {e}")
    else:
        print(f"ok: {name}")


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    tmp = Path(directory)

    def job(label, code, collision=False):
        root = tmp / label
        for name in ("inbox", "outbox", "done", "failed"):
            (root / name).mkdir(parents=True)
        cbz = root / "inbox/chapter.cbz"
        cbz.write_bytes(b"synthetic input")
        side = cbz.with_suffix(".json")
        side.write_text(json.dumps({"about": "the new chapter"}))
        if collision:
            (root / "done/chapter.cbz").write_bytes(b"previous input")

        class Process:
            def __init__(self, cmd, **kw):
                if "-o" in cmd and code == 0:
                    Path(cmd[cmd.index("-o") + 1]).write_bytes(b"synthetic output")

            def wait(self, *args):
                return code

        with patch.object(runner.subprocess, "Popen", Process):
            runner.run_job(root, cbz)
        return root, cbz, side

    def success():
        root, cbz, side = job("success", 0, True)
        assert (root / "done/chapter (2).cbz").read_bytes() == b"synthetic input"
        assert (root / "done/chapter (2).json").is_file(), "renamed archive lost its matching settings filename"
        assert (root / "done/chapter.cbz").read_bytes() == b"previous input"
        assert not cbz.exists() and not side.exists()
    check("successful jobs keep archive and settings names paired after a collision", success)

    def refused():
        root, cbz, side = job("refused", 5)
        assert (root / "failed/chapter.cbz").is_file()
        assert (root / "failed/chapter.json").is_file(), "refused job left its settings in the inbox"
        assert not cbz.exists() and not side.exists()
    check("refused jobs move their settings to failed instead of leaking them to the next upload", refused)

    def metadata_collision():
        inbox, done = tmp / "loose", tmp / "archive"
        inbox.mkdir()
        done.mkdir()
        cbz = inbox / "book.zip"
        cbz.write_bytes(b"new")
        cbz.with_suffix(".json").write_bytes(b"new settings")
        (done / "book.json").write_bytes(b"old settings")
        target = runner.move_aside(cbz, done)
        assert target.name == "book (2).zip", "existing settings were not considered when choosing the pair's name"
        assert target.with_suffix(".json").read_bytes() == b"new settings"
        assert (done / "book.json").read_bytes() == b"old settings"
    check("a settings-only collision reserves a new basename for both files", metadata_collision)

    def windows_collision():
        inbox, done = tmp / "inbox", tmp / "done"
        inbox.mkdir()
        done.mkdir()
        rt = runner.runtime_os
        with patch.object(rt, "WINDOWS", True), patch.object(rt, "long_paths", return_value=False):
            # Numbering adds four units, moving to done saves one. At 256 only the settings overflow.
            for length, ext in ((256, ".zip"), (257, ".cbz")):
                src = inbox / ("a" * (length - rt.name_length(str(inbox)) - 5) + ext)
                src.write_bytes(b"archive")
                src.with_suffix(".json").write_bytes(b"settings")
                original = done / src.name
                original.write_bytes(b"previous")
                dst = runner.move_aside(src, done)
                assert not rt.path_too_long(dst) and not rt.path_too_long(dst.with_suffix(".json"))
                assert dst.read_bytes() == b"archive" and dst.with_suffix(".json").read_bytes() == b"settings"
                assert original.read_bytes() == b"previous" and not src.with_suffix(".json").exists()
            src = inbox / "short.cbz"
            src.touch()
            with patch.object(rt, "path_too_long", return_value=True):
                try:
                    runner.move_aside(src, done)
                except OSError as e:
                    assert e.errno == errno.ENAMETOOLONG and src.exists()
                else:
                    raise AssertionError("even the fallback name was too long")
    check("Windows collisions keep both paths below MAX_PATH or leave the input in place", windows_collision)

    def no_sidecar():
        cbz = tmp / "plain.CBZ"
        cbz.write_bytes(b"plain")
        target = runner.move_aside(cbz, tmp / "plain-done")
        assert target.name == "plain.CBZ" and target.read_bytes() == b"plain"
        assert not target.with_suffix(".json").exists()
    check("an archive without settings still moves normally", no_sidecar)

    def same_stem_archives():
        inbox, failed = tmp / "pair-inbox", tmp / "pair-failed"
        inbox.mkdir()
        (inbox / "vol.zip").write_bytes(b"zip")
        (inbox / "vol.cbz").write_bytes(b"cbz")
        (inbox / "vol.json").write_bytes(b"shared settings")
        first = runner.move_aside(inbox / "vol.zip", failed)
        assert (inbox / "vol.json").read_bytes() == b"shared settings", "the queued archive lost its settings"
        assert first.with_suffix(".json").read_bytes() == b"shared settings"
        second = runner.move_aside(inbox / "vol.cbz", failed)
        assert second.stem != first.stem, "two archives share one settings file in failed/"
        assert second.with_suffix(".json").read_bytes() == b"shared settings"
        assert not (inbox / "vol.json").exists()
        plain = inbox / "vol.zip"
        plain.write_bytes(b"no settings")
        third = runner.move_aside(plain, failed)
        assert not third.with_suffix(".json").exists(), "an archive without settings took another's"
    check("same-stem archives keep their own settings and never share one in failed/", same_stem_archives)

if failures:
    raise AssertionError(f"{len(failures)} checks failed")
print("all passed")
