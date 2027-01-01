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


def publication_mode(fallback):
    if fallback:
        return patch.object(languages, "_renameat2", side_effect=OSError(errno.EINVAL, "no swap"))
    return contextlib.nullcontext()


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()  # (Windows: TEMP may be a short 8.3 path; cli resolves to the long one)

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

    def test_readable_target_requires_exact_marker_even_at_publication(self):
        part = self.root / "chapter.part"
        out = self.root / "chapter.ja.cbz"
        for fallback in (False, True):
            for marker in (b" ko", b" ja notes", b"", b"-notes"):
                with self.subTest(fallback=fallback, marker=marker):
                    archive(part, b"new", "ja")
                    archive(out, b"other chapter")
                    with zipfile.ZipFile(out, "a") as z:
                        z.comment = languages.MARK + marker
                    old, new = out.read_bytes(), part.read_bytes()
                    with publication_mode(fallback), self.assertRaises(FileExistsError):
                        languages.publish(part, out, "ja")
                    self.assertEqual(out.read_bytes(), old)
                    self.assertEqual(part.read_bytes(), new)
                    self.assertTrue(languages.stranger(out, "ja"))
                    self.assertIsNone(languages.own_code(out))
            archive(part, b"new", "ja")
            new = part.read_bytes()
            archive(out, b"old", "ja")
            self.assertFalse(languages.stranger(out, "ja"))
            self.assertEqual(languages.own_code(out), "ja")
            with publication_mode(fallback):
                languages.publish(part, out, "ja")
            self.assertEqual(out.read_bytes(), new)
            self.assertFalse(part.exists())

    def test_stat_error_or_dangling_link_is_not_an_empty_destination(self):
        out = self.root / "chapter.ja.cbz"
        self.assertFalse(languages.stranger(out, "ja"))
        with patch.object(Path, "stat", side_effect=OSError(errno.EIO, "cannot inspect the path")):
            self.assertTrue(languages.stranger(out, "ja"))
        try:
            out.symlink_to(self.root / "missing")
        except OSError as e:  # (Windows: symlinks need Developer Mode or an administrator)
            if os.name != "nt" or getattr(e, "winerror", None) != 1314:
                raise
            self.skipTest("a dangling link: this Windows account can't make symlinks")
        self.assertTrue(languages.stranger(out, "ja"))

    def test_unreadable_displaced_file_is_not_proof_of_ownership(self):
        part = self.root / "chapter.part"
        out = self.root / "chapter.ja.cbz"
        real_zip = zipfile.ZipFile
        for fallback in (False, True):
            for failure in (OSError(errno.EIO, "cannot read"), NotImplementedError("unsupported ZIP version")):
                with self.subTest(fallback=fallback, failure=type(failure).__name__):
                    archive(part, b"new", "ja")
                    archive(out, b"someone else's raw")
                    old, new = out.read_bytes(), part.read_bytes()
                    faults = []

                    def faulty_zip(path, *args, **kwargs):
                        # Fail only the displaced file's first inspection, not the subsequent rollback.
                        if not faults and str(path).endswith((".incoming", ".previous")):
                            faults.append(path)
                            raise failure
                        return real_zip(path, *args, **kwargs)

                    with publication_mode(fallback), patch.object(zipfile, "ZipFile", faulty_zip):
                        with self.assertRaises(FileExistsError):
                            languages.publish(part, out, "ja")
                    self.assertEqual(len(faults), 1)
                    self.assertEqual(out.read_bytes(), old)
                    self.assertEqual(part.read_bytes(), new)

    def test_runner_full_length_basename_resumes_without_an_impossible_sidecar(self):
        inbox = self.root / "inbox"
        inbox.mkdir()
        # A 255-byte sidecar is valid and must still override the defaults.
        limit = inbox / ("n" * 250 + ".cbz")
        try:
            limit.with_suffix(".json").write_text('{"about": "from sidecar"}')
        except FileNotFoundError:  # Windows without long paths: no such file can be in the inbox at all
            if os.name != "nt" or len(str(limit)) < 260:
                raise
            self.skipTest("the path passes Windows' 260 characters (LongPathsEnabled is off)")
        self.assertEqual(runner.settings(self.root, limit)["about"], "from sidecar")
        # This archive fits exactly. Its *optional* sidecar would require 256 bytes.
        source = inbox / ("n" * 251 + ".cbz")
        archive(source, b"original")
        original = source.read_bytes()
        (self.root / "runner.json").write_text('{"about": "from defaults"}')
        self.assertEqual(runner.settings(self.root, source)["about"], "from defaults")
        outputs = []

        def spawn(cmd, *args, **kwargs):
            class Child:
                def wait(self, *args):
                    if cmd[0] == "bash":
                        return 0
                    outputs.append(Path(cmd[cmd.index("-o") + 1]))
                    if len(outputs) == 1:
                        return 1
                    archive(outputs[-1], b"result")
                    return 0
            return Child()

        with patch.object(runner.subprocess, "Popen", side_effect=spawn), contextlib.redirect_stdout(io.StringIO()):
            runner.run_job(self.root, source)
            self.assertTrue(source.exists())
            runner.run_job(self.root, source)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0], outputs[1])
        self.assertTrue(outputs[1].is_file())
        self.assertTrue(runner.report_of(outputs[1], "en").is_file())
        self.assertFalse(source.exists())
        self.assertEqual([p.read_bytes() for p in (self.root / "done").glob("*.cbz")], [original])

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

        with patch.object(languages.runtime_os, "WINDOWS", False), \
             patch.object(languages, "_renameat2", side_effect=no_swap), \
             patch.object(languages, "_noreplace", side_effect=failed_write):
            with self.assertRaises(OSError) as exc:
                languages.publish(part, out, "ja")
        self.assertEqual(exc.exception.errno, errno.EIO)
        self.assertEqual(out.read_bytes(), old)
        self.assertEqual(part.read_bytes(), new)
        self.assertEqual(list(self.root.glob("*.previous")), [])


if __name__ == "__main__":
    unittest.main()
