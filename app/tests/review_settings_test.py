"""Cross-language chapter settings and output ownership without a GPU."""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chapters
import gui_window
import languages
import web


def archive(path, code=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("page.png", b"page")
        if code:
            z.comment = languages.MARK + b" " + code.encode("ascii")


class ReviewSettings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "chapter.cbz"
        archive(self.source)
        archive(self.root / "chapter.en.cbz")
        archive(self.root / "chapter.fr.cbz", "fr")

    def chapter(self, state):
        return web.WebChapter("chapter", [self.source], "chapter", self.root, {}, state=state, force=True)

    def test_force_stays_with_the_output_in_both_apps(self):
        class Desktop:
            viewer = None

        for give in (web.Library.give_opts, lambda ch, opts: gui_window.Main.give_opts(Desktop(), ch, opts)):
            for state in (chapters.STOPPED, chapters.QUEUED, chapters.FAILED):
                ch = self.chapter(state)
                give(ch, {**ch.opts, "target": "fr"})
                self.assertEqual(ch.state, chapters.EXISTS)
                self.assertFalse(ch.force)
                self.assertNotIn("--force", ch.command(self.root))

                ch = self.chapter(state)
                give(ch, {**ch.opts, "about": "new description"})
                self.assertEqual(ch.state, state)
                self.assertTrue(ch.force)

    def test_web_alternative_target_ignores_broken_english_glossary(self):
        lib = web.Library(self.root / "home", self.root / "jobs")
        name = str(self.root / "missing.json")
        lib.options.update(target="fr", names=name)
        with patch.object(languages.Lang, "fonts_present", return_value=True):
            opts, wrong = lib.chapter_opts()
            self.assertIsNone(wrong)
            self.assertEqual(opts["names"], "")
            self.assertEqual(lib.options["names"], name)
            lib.options["target"] = "en"
            self.assertIn("glossary", lib.chapter_opts()[1])

    def test_source_archive_cannot_masquerade_as_translation(self):
        out = self.root / "chapter.ja.cbz"
        ch = self.chapter(chapters.EXISTS)
        ch.opts["target"] = "ja"
        for code in (None, "ko", "ja"):
            with self.subTest(code=code):
                archive(out, code)
                self.assertEqual(ch.output_ready, code == "ja")
                result = chapters.input_pages(ch.paths, ch.out, ch.opts["target"])
                self.assertEqual(len(result), 1)
                self.assertEqual("translated" in result[0].versions, code == "ja")


if __name__ == "__main__":
    unittest.main()
