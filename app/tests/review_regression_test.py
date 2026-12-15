"""Stdlib-only PR #10 regressions. Run from app/: python3 -I tests/review_regression_test.py."""
import contextlib
import errno
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cli
import languages
import pipeline
import runner


def archive(path, payload, code=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("page.png", payload)
        if code:
            z.comment = languages.MARK + b" " + code.encode("ascii")


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_force_preserves_unmarked_explicit_input(self):
        for code in ("en", "fr"):
            with self.subTest(code=code):
                source = self.root / "chapter.cbz"
                collision = self.root / f"chapter.{code}.cbz"
                archive(source, b"source")
                archive(collision, b"other chapter")
                old = collision.read_bytes()
                args = ["--force", "--to", code, "--jobs-dir", str(self.root / "jobs"), str(source), str(collision)]
                with patch.object(languages.Lang, "fonts_present", return_value=True), \
                     patch.object(cli, "run_chapter") as run:
                    with self.assertRaisesRegex(SystemExit, "would be written over"):
                        cli.main(args)
                    run.assert_not_called()
                self.assertEqual(collision.read_bytes(), old)

    def test_force_skips_marked_output_of_other_chapter(self):
        source, out = self.root / "chapter.cbz", self.root / "chapter.fr.cbz"
        archive(source, b"source")
        archive(out, b"previous translation", "fr")
        args = ["--force", "--to", "fr", "--jobs-dir", str(self.root / "jobs"), str(source), str(out)]
        with patch.object(languages.Lang, "fonts_present", return_value=True), \
             patch.object(cli.signal, "signal"), patch.object(cli, "run_chapter", return_value=0) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[3:5], ([source], out))

    def test_runner_ignores_stale_output_but_accepts_new_exit_one(self):
        inbox, outbox = self.root / "inbox", self.root / "outbox"
        inbox.mkdir()
        source = inbox / "chapter.cbz"
        archive(source, b"source")
        old, fresh = b"previous output", b"new partial output"
        pending = [old, None, fresh]

        def spawn(cmd, *args, **kwargs):
            class Child:
                def wait(self, *args):
                    if cmd[0] == "bash":
                        return 0
                    data = pending.pop(0)
                    if data is not None:
                        out = Path(cmd[cmd.index("-o") + 1])
                        part = out.with_suffix(".part")
                        part.write_bytes(data)
                        os.replace(part, out)
                    return 1
            return Child()

        with patch.object(runner.subprocess, "Popen", side_effect=spawn), contextlib.redirect_stdout(io.StringIO()):
            runner.run_job(self.root, source)
            self.assertFalse(source.exists())
            (self.root / "done" / source.name).rename(source)
            runner.run_job(self.root, source)
            self.assertTrue(source.exists(), "a stale archive must not finish the rerun")
            self.assertEqual((outbox / "chapter.en.cbz").read_bytes(), old)
            runner.run_job(self.root, source)
        self.assertFalse(source.exists())
        self.assertEqual((outbox / "chapter.en.cbz").read_bytes(), fresh)
        self.assertFalse((outbox / "chapter (2).en.cbz").exists())

    @unittest.skipUnless(os.name == "posix", "requires byte-preserving filesystem paths")
    def test_non_utf8_names_can_resume(self):
        inbox = self.root / "inbox"
        inbox.mkdir()
        source = inbox / os.fsdecode(b"chapter-\xff.cbz")
        archive(source, b"source")
        (self.root / "runner.json").write_text('{"private": false}')
        self.assertEqual(len(pipeline.sha256_of([source])), 64)
        states = [False, True]

        def spawn(cmd, *args, **kwargs):
            class Child:
                def wait(self, *args):
                    if cmd[0] == "bash":
                        return 0
                    if states.pop(0):
                        archive(Path(cmd[cmd.index("-o") + 1]), b"result")
                    return 1
            return Child()

        with patch.object(runner.subprocess, "Popen", side_effect=spawn), contextlib.redirect_stdout(io.StringIO()):
            runner.run_job(self.root, source)
            self.assertTrue(source.exists())
            runner.run_job(self.root, source)
        self.assertFalse(source.exists())
        self.assertTrue((self.root / "done" / source.name).is_file())
        self.assertTrue((self.root / "outbox" / (source.stem + ".en.cbz")).is_file())

    def test_no_swap_io_failure_restores_old_output(self):
        part = self.root / "chapter.part"
        out = self.root / "chapter.ja.cbz"
        archive(part, b"new", "ja")
        archive(out, b"old", "ja")
        old, new = out.read_bytes(), part.read_bytes()
        real = languages._noreplace

        def no_swap(src, dst, flags):
            raise OSError(errno.EINVAL, "rename flags unavailable")

        def failed_write(src, dst):
            if src.name.endswith(".incoming") and not dst.exists():
                raise OSError(errno.EIO, "simulated publication failure")
            return real(src, dst)

        with patch.object(languages, "_renameat2", side_effect=no_swap), \
             patch.object(languages, "_noreplace", side_effect=failed_write):
            with self.assertRaises(OSError) as exc:
                languages.publish(part, out, "ja")
        self.assertEqual(exc.exception.errno, errno.EIO)
        self.assertEqual(out.read_bytes(), old)
        self.assertEqual(part.read_bytes(), new)
        self.assertEqual(list(self.root.glob("*.previous")), [])


if __name__ == "__main__":
    unittest.main()
