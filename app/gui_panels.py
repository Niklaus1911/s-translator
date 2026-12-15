"""The main window's parts: a chapter's row in the list (Card, with its StageMeter), the settings (Options, with
the DeepSeek provider's window, ProviderWindow), the empty list's drop area (Empty), the Pages panel (PagesView,
PageDelegate) and Review names (NamesReview)."""
import concurrent.futures
import html
from pathlib import Path

import cli
import languages
import runtime_os
from gui_jobs import (DEFAULT_OPTS, DONE, EXISTS, FAILED, QUEUED, REFUSED, ROOT, RUNNING, STEPS, STOPPED, STOPPING,
                      THUMB_H, THUMB_W, chips, deepseek_key, fix_names, glossary_problem, learned_names, provider,
                      set_provider, thumbnail, tilde)
from gui_look import ICON, Segmented, Tile, hint, icon, label, restyle, section, tones, warning
from gui_qt import Qt, QtCore, QtGui, QtWidgets, Signal

# a chapter's actions: (key, icon, text, tooltip)
ACTIONS = {
    "open": ("open", "Open", "Open the translation (Enter, or a double click)"),
    "folder": ("folder-open", "Show in folder", "Show the translation in the file manager"),
    "again": ("view-refresh", "Translate again", "Translate and letter again with this chapter's settings; the pages "
              "already read and erased are reused while its job is kept"),
    "resume": ("media-playback-start", "Resume", "Continue where it stopped"),
    "stop": ("media-playback-stop", "Stop", "Stop it; Resume continues where it stopped"),
    "names": ("document-edit", "Review names", "The names this chapter added to the names glossary, with the lines "
              "they came from: correct a spelling there"),
    "log": ("format-justify-left", "Messages", "Show the command's messages for this chapter"),
    "remove": ("window-close", "Remove", "Remove it from the list (Delete); no file is deleted"),
}
SHOWN = {QUEUED: ("remove",), RUNNING: ("stop",), STOPPING: (), STOPPED: ("resume", "remove"),
         FAILED: ("log", "resume", "remove"), DONE: ("open", "names", "folder", "again", "remove"),
         EXISTS: ("open", "names", "folder", "again", "remove"), REFUSED: ("log", "remove")}


def shown(ch, key, there):
    """Whether a chapter's row (and its menu) offers this action now; there: its translation exists."""
    return key in SHOWN[ch.state] and (there or key not in ("open", "folder")) and (
        key != "names" or (ch.learned > 0 and bool(ch.opts["names"])))


FILLED = ("open", "resume")  # a chapter's main action: a filled button with text
ICON_ONLY = ("folder", "again", "remove")  # icon buttons (their text is the tooltip's first line)


class StageMeter(QtWidgets.QWidget):
    """A chapter's four steps side by side (Read, Erase, Translate, Letter), each its count and a thin bar: in the
    highlight colour while it runs, grey when it stopped or failed."""
    def __init__(self):
        super().__init__()
        self.counts, self.live = None, True
        f = self.font()
        f.setPointSizeF(f.pointSizeF() * 0.9)
        self.setFont(f)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)

    def set(self, counts, live):
        if (counts, live) != (self.counts, self.live):
            self.counts, self.live = list(counts), live
            self.setAccessibleDescription(", ".join(f"{s} {d} of {counts[0]}" for s, d in zip(STEPS, counts[1:])))
            self.update()

    def sizeHint(self):
        return QtCore.QSize(360, self.fontMetrics().height() + 12)

    def minimumSizeHint(self):
        return QtCore.QSize(200, self.fontMetrics().height() + 12)

    def paintEvent(self, e):
        if not self.counts:
            return
        t, n = tones(), max(1, self.counts[0])
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        fm, bold = self.fontMetrics(), QtGui.QFont(self.font())
        bold.setBold(True)
        gap = 12
        w = (self.width() - 3 * gap) / 4
        for i, (name, done) in enumerate(zip(STEPS, self.counts[1:])):
            x = i * (w + gap)
            p.setFont(self.font())
            p.setPen(t.muted)
            p.drawText(QtCore.QPointF(x, fm.ascent()), name)
            p.setFont(bold)
            p.setPen(t.text)
            p.drawText(QtCore.QRectF(x, 0, w, fm.height()), Qt.AlignmentFlag.AlignRight, f"{done}/{self.counts[0]}")
            bar = QtCore.QRectF(x, fm.height() + 5, w, 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(t.track if self.live else t.frozen_track)
            p.drawRoundedRect(bar, 3, 3)
            if done:
                p.setBrush(t.accent if self.live else t.frozen)
                p.drawRoundedRect(QtCore.QRectF(bar.x(), bar.y(), max(6.0, w * min(1.0, done / n)), 6), 3, 3)
        p.end()


class Card(QtWidgets.QFrame):
    """A chapter's row: its first page, name and a state badge; its settings as chips and where the English CBZ
    goes; the four steps' progress once it has started; one line of what it is doing; the buttons its state allows
    (Open and Resume filled, Show in folder, Translate again and Remove as icons)."""
    action = Signal(str)
    COVER = QtCore.QSize(46, 64)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        pal = self.palette()
        app = QtWidgets.QApplication.palette()
        for role in (QtGui.QPalette.ColorRole.Highlight, QtGui.QPalette.ColorRole.HighlightedText):
            pal.setColor(role, app.color(role))
        self.setPalette(pal)
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(12, 10, 10, 10)
        h.setSpacing(12)
        self.cover, self.cover_img = QtWidgets.QLabel(), None
        self.cover.setFixedSize(self.COVER)
        self.set_cover(None)
        h.addWidget(self.cover, 0, Qt.AlignmentFlag.AlignTop)
        body = QtWidgets.QVBoxLayout()
        body.setSpacing(5)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(10)
        self.name = label(bold=True, size=1.07)
        self.badge = QtWidgets.QLabel()
        self.badge.setTextFormat(Qt.TextFormat.RichText)
        f = self.badge.font()
        f.setPointSizeF(f.pointSizeF() * 0.9)
        f.setBold(True)
        self.badge.setFont(f)
        top.addWidget(self.name)
        top.addWidget(self.badge)
        top.addStretch(1)
        meta = QtWidgets.QHBoxLayout()
        meta.setSpacing(5)
        self.chips = [label(size=0.88) for _ in range(6)]
        for c in self.chips:
            meta.addWidget(c)
        self.settings = label(size=0.9, muted=True)  # where the English CBZ goes
        self.settings.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.settings_parts = ("", "")
        meta.addSpacing(3)
        meta.addWidget(self.settings, 1)
        self.meter = StageMeter()
        self.bar = QtWidgets.QProgressBar()  # (no step counts yet: the share done)
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(6)
        self.detail = label(wrap=True)
        body.addLayout(top)
        body.addLayout(meta)
        body.addSpacing(2)
        body.addWidget(self.meter)
        body.addWidget(self.bar)
        body.addWidget(self.detail)
        h.addLayout(body, 1)
        acts = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(acts)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.buttons = {}
        for key, (ic, text, tip) in ACTIONS.items():
            if key in ICON_ONLY:
                b = QtWidgets.QToolButton()
                b.setText(text)
                b.setIcon(icon(ic))
                b.setObjectName("ghost" if key == "remove" else "iconbtn")
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                b.setToolTip(f"{text}: {tip[0].lower()}{tip[1:]}" if key != "remove" else tip)
            else:
                b = QtWidgets.QPushButton(text)
                if key not in FILLED:
                    b.setIcon(icon(ic))
                b.setToolTip(tip)
            b.setAccessibleName(text)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            row.addWidget(b)
            self.buttons[key] = b
        h.addWidget(acts, 0, Qt.AlignmentFlag.AlignTop)

    def set_cover(self, img):
        """The chapter's first page, small (a dashed frame until it is loaded, or if it can't be read)."""
        self.cover_img = img
        t, dpr = tones(), self.devicePixelRatioF()
        w, h = self.COVER.width(), self.COVER.height()
        pm = QtGui.QPixmap(round(w * dpr), round(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if img is not None and not img.isNull():
            s = img.scaled(QtCore.QSize(round((w - 2) * dpr), round((h - 2) * dpr)), Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
            s.setDevicePixelRatio(dpr)
            sw, sh = s.width() / dpr, s.height() / dpr
            x, y = (w - sw) / 2, (h - sh) / 2
            p.drawImage(QtCore.QPointF(x, y), s)
            p.setPen(QtGui.QPen(t.border, 1))
            p.drawRect(QtCore.QRectF(x - 0.5, y - 0.5, sw + 1, sh + 1))
        else:
            p.setPen(QtGui.QPen(t.border, 1, Qt.PenStyle.DashLine))
            p.drawRoundedRect(QtCore.QRectF(4.5, 6.5, w - 9, h - 13), 3, 3)
        p.end()
        self.cover.setPixmap(pm)

    def show_chapter(self, ch, detail):
        t, st = tones(), ch.state
        restyle(self, f"#card {{ border-bottom: 1px solid {t.rule.name()}; }}")
        self.name.setText(ch.label)
        self.name.setToolTip("\n".join(ch.paths))
        kind, mark, text = ch.badge()
        dot, bg, fg = t.state[kind]
        restyle(self.badge, f"QLabel {{ background: {bg.name()}; color: {fg.name()}; border-radius: 9px; "
                            "padding: 1px 9px; }")
        self.badge.setText(f'<span style="color:{dot.name()}">{mark}</span>&nbsp;{html.escape(text)}')
        css = f"QLabel {{ background: {t.chip.name()}; color: {t.chip_text.name()}; border-radius: 3px; padding: 0 6px; }}"
        for c, text in zip(self.chips, chips(ch.opts) + [""] * len(self.chips)):
            restyle(c, css)
            c.setText(text)
            c.setVisible(bool(text))
        self.settings_parts = ("→ ", tilde(ch.out))
        self.settings.setToolTip(str(ch.out))
        self.elide()
        metered = bool(ch.counts) and st in (RUNNING, STOPPING, STOPPED, FAILED)
        if metered:
            self.meter.set(ch.counts, live=st == RUNNING)
        self.meter.setVisible(metered)
        self.bar.setVisible(not metered and (st in (RUNNING, STOPPING) or (st in (STOPPED, FAILED) and ch.frac > 0)))
        self.bar.setValue(int(1000 * min(1.0, ch.frac)))
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        there = ch.output_ready
        for k, b in self.buttons.items():
            b.setVisible(shown(ch, k, there))
            if k in FILLED:
                restyle(b, t.filled())
        self.buttons["resume"].setText("Try again" if st == FAILED else "Resume")

    def summary(self):
        """The settings shown, in a few words (the chips)."""
        return " · ".join(c.text() for c in self.chips if c.text())

    def elide(self):
        head, path = self.settings_parts
        fm = self.settings.fontMetrics()
        room = self.settings.width() - fm.horizontalAdvance(head) - 4
        self.settings.setText(head + fm.elidedText(path, Qt.TextElideMode.ElideMiddle, max(60, room)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.elide()


class WheelSafeCombo(QtWidgets.QComboBox):
    """A combo box the mouse wheel changes only once it has focus: scrolling the settings past it leaves it as it
    is (the wheel goes on to the scroll area)."""
    def __init__(self, *a):
        super().__init__(*a)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class Options(QtWidgets.QWidget):
    """The settings for the chapters added next and every chapter not started yet (and for the selected ones,
    started or not, with its button)."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(4)
        v.addWidget(label("Settings for new chapters", size=1.1, bold=True))
        v.addWidget(label("Also used by every chapter not started yet", size=0.9, muted=True, wrap=True))

        v.addWidget(section("Mode"))
        self.fast = QtWidgets.QRadioButton("Fast")
        self.quality = QtWidgets.QRadioButton("Quality")
        self.fast.setToolTip("Text over artwork is removed with LaMa. Text in balloons is removed the same way in "
                             "both modes.")
        self.quality.setToolTip("Text over artwork is redrawn with FLUX.2-klein: the best result, several times "
                                "slower. Text in balloons is removed the same way in both modes.")
        # Linux GPU timing estimates do not apply on Windows. Read setup's choice without loading a model.
        if runtime_os.WINDOWS:
            import dml_runtime
            fast, quality = dml_runtime.mode_labels()
        else:
            fast, quality = "~7 min / 50 pages", "15–25 min / 50 pages"
        self.tiles = (Tile(self.fast, fast, "Text on art: LaMa"),
                      Tile(self.quality, quality, "Text on art: FLUX.2"))
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        for tile in self.tiles:
            tile.setToolTip(tile.radio.toolTip())
            row.addWidget(tile, 1)
        v.addLayout(row)
        self.flux3 = QtWidgets.QCheckBox("Quicker: FLUX in 3 steps")
        self.flux3.setToolTip("Quality mode with FLUX in 3 steps instead of 4: a fifth less time per region. A small "
                              "drawing right beside the text can come out smeared.")
        v.addWidget(self.flux3)
        v.addWidget(hint("One fewer step · a small drawing beside the text can smear"))

        v.addWidget(section("Translation"))
        self.target = WheelSafeCombo()
        self.target.setToolTip("The language the chapters are translated into, with either translator. Each language "
                               "is a translation of its own: name.fr.cbz, name.ja.cbz…")
        self.target.setAccessibleName("Translate into")
        for code, lg in languages.LANGS.items():
            self.target.addItem(lg.native if lg.native == lg.name else f"{lg.native} · {lg.name}", code)
        into = label("Translate into", size=0.95)
        into.setBuddy(self.target)
        self.target_note = label(size=0.9, muted=True, wrap=True)
        v.addWidget(into)
        v.addWidget(self.target)
        v.addWidget(self.target_note)
        self.deepseek = QtWidgets.QToolButton()
        self.deepseek.setText("DeepSeek · online")
        self.offline = QtWidgets.QToolButton()
        self.offline.setText("Hy-MT2 · offline")
        self.offline.setToolTip("Hy-MT2 on this PC: no internet needed; slower, and weaker on damaged text")
        self.translator = Segmented((self.deepseek, self.offline))
        self.keyok = label("✓ DeepSeek key found", size=0.9)
        self.nokey = warning("No DeepSeek key: set one under Provider, or choose Hy-MT2.")
        self.provider_b = QtWidgets.QToolButton()
        self.provider_b.setObjectName("link")
        self.provider_b.setToolTip("Where the text to translate is sent, with which key and model (saved in the "
                                   ".env file in the repository)")
        self.provider_b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.provider_b.clicked.connect(self.open_provider)
        self.provider_w = None
        self.offline_hint = label("No internet needed; slower, and weaker on damaged text", size=0.9, muted=True,
                                  wrap=True)
        self.think = QtWidgets.QCheckBox("Thinking mode")
        self.think.setToolTip("DeepSeek repairs more damaged OCR text; about 5× slower to translate")
        for w in (self.translator, self.keyok, self.nokey, self.provider_b, self.offline_hint, self.think,
                  hint("Repairs badly read text · about 5× slower")):
            v.addWidget(w)

        v.addWidget(section("Series (optional)"))
        self.about = QtWidgets.QLineEdit()
        self.about.setPlaceholderText("Genre, who is who")
        self.about.setToolTip("One line about the series for the translator")
        self.about.setClearButtonEnabled(True)
        self.names = QtWidgets.QLineEdit()
        self.names.setPlaceholderText("A JSON file")
        self.names.setToolTip('A JSON glossary {"source name": "English name"} so names stay the same in every '
                              "chapter. Each chapter adds the names it used that the glossary lacks (not to the "
                              "examples in app/glossaries/)")
        self.names.setClearButtonEnabled(True)
        self.bad_names = warning()
        about, names = label("About the series", size=0.95), label("Names glossary", size=0.95)
        about.setBuddy(self.about)
        names.setBuddy(self.names)
        for w in (about, self.about, names,
                  self.with_button(self.names, "document-open", "Choose the glossary", self.pick_names),
                  self.bad_names):
            v.addWidget(w)

        self.save_head = section("Save the English CBZ")  # (the language chosen: _changed)
        v.addWidget(self.save_head)
        self.beside = QtWidgets.QRadioButton("Next to each chapter")
        self.beside.setToolTip("<name>.en.cbz in the chapter's own folder")
        self.beside_hint = hint("name.en.cbz in the chapter's folder")
        self.infolder = QtWidgets.QRadioButton("In one folder")
        self.out_dir = QtWidgets.QLineEdit()
        self.out_dir.setPlaceholderText("a folder")
        self.out_dir.textChanged.connect(self.out_dir.setToolTip)
        row = self.with_button(self.out_dir, "folder-open", "Choose the folder", self.pick_out)
        row.layout().setContentsMargins(27, 0, 0, 0)
        for w in (self.beside, self.beside_hint, self.infolder, row):
            v.addWidget(w)

        v.addWidget(section("Logs and disk"))
        self.private = QtWidgets.QCheckBox("Private")
        self.private.setToolTip("Page names and text stay out of the logs (the pipeline's own output goes to the job's "
                                "private.log). The translation is the same.")
        self.discard = QtWidgets.QCheckBox("Delete the job when done")
        self.discard.setToolTip(f"Saves disk space. Otherwise a finished job is kept {cli.KEEP_DAYS} days, so "
                                "Translate again reuses the pages already read and erased.")
        for w in (self.private, hint("Page names and text stay out of the logs"), self.discard,
                  hint("Saves space; Translate again starts over")):
            v.addWidget(w)
        v.addStretch(1)
        v.addSpacing(8)
        self.apply = QtWidgets.QPushButton("Use for the selected chapters")
        self.apply.setToolTip("Give these settings to the selected chapters that have already run (stopped or "
                              "finished); chapters not started yet always have them")
        self.apply.setEnabled(False)
        v.addWidget(self.apply)
        # radio buttons in different frames: grouped by hand
        self.groups = []
        for pair in ((self.fast, self.quality), (self.beside, self.infolder)):
            g = QtWidgets.QButtonGroup(self)
            for b in pair:
                g.addButton(b)
            self.groups.append(g)

        for w in (self.fast, self.quality, self.flux3, self.deepseek, self.offline, self.think, self.beside,
                  self.infolder, self.private, self.discard):
            w.toggled.connect(self._changed)
        for w in (self.about, self.names, self.out_dir):
            w.textChanged.connect(self._changed)
        self.target.currentIndexChanged.connect(lambda _: self._changed())
        self.infolder.clicked.connect(lambda: self.out_dir.text().strip() or self.pick_out())
        self.retheme()

    def retheme(self):
        """The colours the style sheets hold, again from the palette (the theme changed)."""
        t = tones()
        for tile in self.tiles:
            tile.restyle()
        self.translator.restyle()
        restyle(self.keyok, f"color: {t.state['good'][2].name()};")
        box = (f"QLabel {{ background: {t.state['bad'][1].name()}; color: {t.state['bad'][2].name()}; "
               "border-radius: 4px; padding: 6px 8px; }")
        restyle(self.nokey, box)
        restyle(self.bad_names, box)

    def with_button(self, edit, ic, tip, slot):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        b = QtWidgets.QToolButton()
        b.setObjectName("iconbtn")
        b.setIcon(icon(ic))
        b.setToolTip(tip)
        b.clicked.connect(slot)
        h.addWidget(edit, 1)
        h.addWidget(b)
        return w

    def _changed(self):
        self.flux3.setEnabled(self.quality.isChecked())
        self.think.setEnabled(self.deepseek.isChecked())
        self.out_dir.setEnabled(self.infolder.isChecked())
        key = deepseek_key()
        self.nokey.setVisible(self.deepseek.isChecked() and not key)
        self.keyok.setVisible(self.deepseek.isChecked() and key)
        self.provider_b.setText(f"Provider: {provider()['host']} · change")
        self.provider_b.setVisible(self.deepseek.isChecked())
        self.offline_hint.setVisible(self.offline.isChecked())
        lg = languages.LANGS[self.target.currentData() or "en"]
        why = lg.problem(self.offline.isChecked()) if lg.code != "en" else None
        note = ([why[0].upper() + why[1:] + "."] if why else []) + (
            ["The names glossary is used only for English."] if lg.code != "en" and self.names.text().strip() else [])
        self.target_note.setText(" ".join(note))
        self.target_note.setVisible(bool(note))
        self.save_head.setText(f"Save the {lg.name} CBZ")
        self.beside.setToolTip(f"<name>.{lg.code}.cbz in the chapter's own folder")
        self.beside_hint.setText(f"name.{lg.code}.cbz in the chapter's folder")
        bad = glossary_problem(self.names.text()) if (self.target.currentData() or "en") == "en" else None
        self.bad_names.setText(f"This glossary can't be used: {bad}" if bad else "")
        self.bad_names.setVisible(bad is not None)
        self.changed.emit()

    def open_provider(self):
        if self.provider_w is None:
            self.provider_w = ProviderWindow(self)
            self.provider_w.saved.connect(self._changed)
        self.provider_w.open()

    def pick_names(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Names glossary",
                                                     self.names.text() or str(ROOT / "glossaries"),
                                                     "JSON glossary (*.json)")
        if f:
            self.names.setText(f)

    def pick_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save the translations in",
                                                       self.out_dir.text() or str(Path.home()))
        if d:
            self.out_dir.setText(d)
            self.infolder.setChecked(True)
        elif not self.out_dir.text().strip():
            self.beside.setChecked(True)

    def set(self, o):
        o = {**DEFAULT_OPTS, **o}
        (self.quality if o["mode"] == "quality" else self.fast).setChecked(True)
        self.flux3.setChecked(o["flux_steps"] == 3)
        (self.offline if o["offline"] else self.deepseek).setChecked(True)
        self.think.setChecked(o["think"])
        self.about.setText(o["about"])
        self.names.setText(o["names"])
        self.out_dir.setText(o["out_dir"])
        (self.infolder if o["out_dir"] else self.beside).setChecked(True)
        self.private.setChecked(o["private"])
        self.discard.setChecked(o["discard"])
        self.target.setCurrentIndex(max(0, self.target.findData(o.get("target") or "en")))
        self._changed()

    def raw(self):
        """The settings as shown, checked or not (kept between sessions)."""
        return {"mode": "quality" if self.quality.isChecked() else "fast",
                "flux_steps": 3 if self.flux3.isChecked() else 4, "offline": self.offline.isChecked(),
                "think": self.think.isChecked(), "about": self.about.text().strip(), "names": self.names.text().strip(),
                "out_dir": self.out_dir.text().strip() if self.infolder.isChecked() else "",
                "private": self.private.isChecked(), "discard": self.discard.isChecked(),
                "target": self.target.currentData() or "en"}

    def get(self):
        """(settings for a chapter, None) or (None, what is wrong)."""
        o = self.raw()
        o["think"] = o["think"] and not o["offline"]
        o["flux_steps"] = o["flux_steps"] if o["mode"] == "quality" else 4
        if o["target"] != "en":
            if (why := languages.LANGS[o["target"]].problem(o["offline"])):
                return None, why[0].upper() + why[1:] + "."
            o["names"] = ""  # keep the raw setting for future English jobs
        if o["names"]:
            bad = glossary_problem(o["names"])
            if bad:
                return None, f"The names glossary can't be used: {bad}."
            o["names"] = str(Path(o["names"]).expanduser().resolve())
        if self.infolder.isChecked():
            if not o["out_dir"]:
                return None, "Choose the folder the translations go in, or Next to each chapter."
            o["out_dir"] = str(Path(o["out_dir"]).expanduser().resolve())
        return o, None


class Empty(QtWidgets.QWidget):
    """The list before anything is in it: a drop area saying what can be dropped, the same buttons as the toolbar
    (Add files filled), and the three steps from a chapter to its English CBZ."""
    STEPS = ("Add one chapter or many", "Pick Fast or Quality on the left",
             "Translate: each becomes name.en.cbz (.fr.cbz, …)")

    def __init__(self, add_files, add_folder):
        super().__init__()
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(40, 32, 40, 32)
        outer.addStretch(1)
        box = QtWidgets.QWidget()
        box.setMaximumWidth(560)
        v = QtWidgets.QVBoxLayout(box)
        v.setSpacing(8)
        pic = QtWidgets.QLabel()
        pic.setPixmap(QtGui.QIcon(str(ICON)).pixmap(88, 88))
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(pic)
        for text, size, bold, muted in (("Drop chapters here", 1.6, True, False),
                                        ("CBZ or ZIP files, folders of pages, or page images. Images dropped "
                                         "together are one chapter.", 1.0, False, True)):
            lab = label(text, size=size, bold=bold, muted=muted, wrap=True)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.addWidget(lab)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.add_files = QtWidgets.QPushButton("Add files…")
        add_folder_b = QtWidgets.QPushButton(icon("folder-add"), "Add folder…")
        for b, slot in ((self.add_files, add_files), (add_folder_b, add_folder)):
            b.clicked.connect(slot)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(b)
        row.addStretch(1)
        v.addSpacing(6)
        v.addLayout(row)
        v.addSpacing(18)
        steps = QtWidgets.QHBoxLayout()
        steps.setSpacing(16)
        self.numbers = []
        for i, text in enumerate(self.STEPS, 1):
            n = label(str(i), size=0.9, bold=True)
            n.setFixedSize(24, 24)
            n.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.numbers.append(n)
            s = QtWidgets.QHBoxLayout()
            s.setSpacing(8)
            s.addWidget(n, 0, Qt.AlignmentFlag.AlignTop)
            s.addWidget(label(text, size=0.92, wrap=True), 1)
            steps.addLayout(s, 1)
        v.addLayout(steps)
        line = QtWidgets.QHBoxLayout()
        line.addStretch(1)
        line.addWidget(box, 10)
        line.addStretch(1)
        outer.addLayout(line)
        outer.addStretch(2)
        self.retheme()

    def retheme(self):
        t = tones()
        restyle(self.add_files, t.filled())
        for n in self.numbers:
            restyle(n, f"QLabel {{ background: {t.tint.name()}; color: {t.accent_text.name()}; border-radius: 12px; }}")
        self.update()

    def paintEvent(self, e):
        """The drop area: a dashed frame."""
        t = tones()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtGui.QPen(t.border, 2, Qt.PenStyle.DashLine))
        p.setBrush(t.base)
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), 10, 10)
        p.end()


KIND = Qt.ItemDataRole.UserRole  # a page item's state: original, erased, translated, untranslated, working, missing


class PageDelegate(QtWidgets.QStyledItemDelegate):
    """A page in the Pages panel: its thumbnail (a frame until it is loaded), then its number and state, the state
    coloured (translated green, untranslated red, in work in the highlight colour); the page in work is outlined."""
    def __init__(self, view):
        super().__init__(view)
        self.view = view

    def sizeHint(self, option, index):
        return QtCore.QSize(THUMB_W + 24, THUMB_H + 32)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pal, r = option.palette, QtCore.QRectF(option.rect).adjusted(3, 3, -3, -3)
        hl = pal.color(QtGui.QPalette.ColorRole.Highlight)
        selected = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)
        if selected or hover:
            c = QtGui.QColor(hl)
            c.setAlphaF(0.28 if selected else 0.12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(r, 6, 6)
        thumb = QtCore.QRectF(r.x() + (r.width() - THUMB_W) / 2, r.y() + 4, THUMB_W, THUMB_H)
        kind = index.data(KIND)
        ic = index.data(Qt.ItemDataRole.DecorationRole)
        if isinstance(ic, QtGui.QIcon) and index.data(KIND + 1):
            ic.paint(p, thumb.toRect())
        else:  # not loaded yet
            p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.ColorRole.Mid), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(thumb.adjusted(16, 10, -16, -10), 4, 4)
        if kind == "working":
            p.setPen(QtGui.QPen(hl, 2.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(thumb.adjusted(-3, -3, 3, 3), 5, 5)
        number, _, state = index.data(Qt.ItemDataRole.DisplayRole).partition(" · ")
        f = QtGui.QFont(option.font)
        bold = QtGui.QFont(f)
        bold.setBold(True)
        fm, bfm = QtGui.QFontMetrics(f), QtGui.QFontMetrics(bold)
        state = fm.elidedText(state, Qt.TextElideMode.ElideRight, int(r.width()) - bfm.horizontalAdvance(number) - 16)
        w = bfm.horizontalAdvance(number) + fm.horizontalAdvance("  " + state)
        x, y = r.x() + (r.width() - w) / 2, thumb.bottom() + 6 + fm.ascent()
        p.setFont(bold)
        p.setPen(pal.color(QtGui.QPalette.ColorRole.Text))
        p.drawText(QtCore.QPointF(x, y), number)
        p.setFont(f)
        t = tones()
        p.setPen({"translated": t.state["good"][2], "untranslated": t.state["bad"][2], "working": t.accent_text}.get(
            kind, t.muted))
        p.drawText(QtCore.QPointF(x + bfm.horizontalAdvance(number), y), "  " + state)
        p.restore()


class PagesView(QtWidgets.QListWidget):
    """One chapter's pages as thumbnails, each at its newest version, updated as the pipeline writes them; the page
    a lane is working on is outlined. Thumbnails are made off the window's thread and kept by version."""
    def __init__(self):
        super().__init__()
        self.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.setIconSize(QtCore.QSize(THUMB_W, THUMB_H))
        self.setGridSize(QtCore.QSize(THUMB_W + 28, THUMB_H + 36))
        self.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.setMovement(QtWidgets.QListView.Movement.Static)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setItemDelegate(PageDelegate(self))
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.pool = concurrent.futures.ThreadPoolExecutor(2)
        self.cache, self.pending, self.want = {}, {}, {}  # version -> QIcon; version -> Future; row -> version
        self.empty_text = ""

    def set_pages(self, pages, private=True, finished=False):
        """Show these pages; returns the row of the page being worked on (or None)."""
        if self.count() != len(pages):
            self.clear()
            self.want = {}
            for _ in pages:
                self.addItem(QtWidgets.QListWidgetItem(""))
        work = None
        for row, pg in enumerate(pages):
            it = self.item(row)
            kind = ("working" if pg.working else "untranslated" if finished and "translated" not in pg.versions
                    else pg.newest or "missing")
            text = f"{pg.number} · {pg.working or kind}"
            if it.text() != text:
                it.setText(text)
            if it.data(KIND) != kind:
                it.setData(KIND, kind)
            tip = ("" if private else pg.name + "\n") + "Double-click to see it large"
            if it.toolTip() != tip:
                it.setToolTip(tip)
            work = row if pg.working and work is None else work
            src = pg.versions.get(pg.newest) if pg.newest else None
            if src is None or self.want.get(row) == src:
                continue
            self.want[row] = src
            if src in self.cache:
                self.set_icon(row, self.cache[src])
            elif src not in self.pending:
                self.pending[src] = self.pool.submit(thumbnail, src)
        self.collect()
        return work

    def set_icon(self, row, ic):
        it = self.item(row)
        it.setIcon(ic)
        it.setData(KIND + 1, True)  # (the delegate draws a frame until then)

    def collect(self):
        """Thumbnails that are ready go on their pages (a version that couldn't be read is asked for again)."""
        for src, fut in list(self.pending.items()):
            if not fut.done():
                continue
            del self.pending[src]
            img = fut.result() if fut.exception() is None else QtGui.QImage()
            rows = [r for r, k in self.want.items() if k == src]
            if img.isNull():
                for r in rows:
                    del self.want[r]
                continue
            if len(self.cache) > 600:
                self.cache.pop(next(iter(self.cache)))
            self.cache[src] = QtGui.QIcon(QtGui.QPixmap.fromImage(img))
            for r in rows:
                if r < self.count():
                    self.set_icon(r, self.cache[src])

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.count() == 0 and self.empty_text:
            p = QtGui.QPainter(self.viewport())
            p.setPen(self.palette().color(QtGui.QPalette.ColorRole.PlaceholderText))
            p.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.empty_text)


def same_file(a, b):
    return bool(a) and bool(b) and Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


class NamesReview(QtWidgets.QWidget):
    """Review names, in its own window: the names a chapter added to its names glossary (chapters.learned_names),
    each with the lines it came from, its English editable. Save writes the corrections into the glossary
    (chapters.fix_names), so the chapters translated from then on spell them so; this chapter keeps its English
    until it is translated again (Save and translate again)."""
    def __init__(self, main):
        super().__init__(main, Qt.WindowType.Window)
        self.main, self.ch, self.fields, self.glossary = main, None, {}, ""
        self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.resize(640, 720)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(8)
        self.title = label(bold=True, size=1.15)
        self.intro = label(muted=True, wrap=True)
        self.area = QtWidgets.QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.status = label(size=0.9, wrap=True)
        self.save_b = QtWidgets.QPushButton("Save")
        self.save_b.setToolTip("Write the corrections into the names glossary: the chapters translated from now on "
                               "use them")
        self.again_b = QtWidgets.QPushButton(icon("view-refresh"), "Save and translate again")
        self.again_b.setToolTip("Save, then translate this chapter again so it uses them too (the pages read and "
                                "erased are reused while its job is kept)")
        close = QtWidgets.QPushButton("Close")
        self.save_b.clicked.connect(lambda: self.save())
        self.again_b.clicked.connect(lambda: self.save(again=True))
        close.clicked.connect(self.close)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.save_b)
        buttons.addWidget(self.again_b)
        buttons.addStretch(1)
        buttons.addWidget(close)
        v.addWidget(self.title)
        v.addWidget(self.intro)
        v.addWidget(self.area, 1)
        v.addWidget(self.status)
        v.addLayout(buttons)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, activated=self.close)
        restyle(self.save_b, tones().filled())

    def open(self, ch, job, status="", glossary=None):
        """Show the chapter's new names (job: its job folder; glossary: the one shown before, else the chapter's) and
        bring the window up."""
        self.ch, self.fields, self.reviewed_job = ch, {}, job
        self.glossary = glossary = glossary or ch.opts["names"]  # (saved into this one, whatever the chapter has now)
        names = learned_names(job, glossary) if job is not None else None
        self.setWindowTitle(f"Review names · {ch.label} · s-translator")
        self.title.setText("Names this chapter added to the glossary")
        body = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(body)
        form.setContentsMargins(0, 4, 8, 4)
        form.setSpacing(4)
        if names is None:
            self.intro.setText("This chapter's job is gone (Delete the job when done removes it), so the names it "
                               f"added can't be told from the others. The glossary is {tilde(glossary)}.")
        elif not names:
            self.intro.setText("The names glossary has none of the names this chapter added any more (changed or "
                               f"taken out since). The glossary is {tilde(glossary)}.")
        else:
            self.intro.setText(f"In {tilde(glossary)}. A correction here is used by the chapters translated from now "
                               "on; this chapter keeps its English until it is translated again. An empty name is "
                               "taken out of the glossary, and a later chapter learns it again.")
        for n in names or []:
            form.addSpacing(6)
            head = label(f"{n['name']}  ·  {n['uses']} balloon{'s' * (n['uses'] != 1)}", bold=True)
            head.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addWidget(head)
            ed = QtWidgets.QLineEdit(n["english"])
            ed.setAccessibleName(f"English for {n['name']}")
            ed.setPlaceholderText("(taken out of the glossary)")
            form.addWidget(ed)
            for line in n["lines"]:
                lab = label(f"Page {line['page']}: {line['src']}\n→ {line['en'] or '(no English)'}", size=0.9,
                            muted=True, wrap=True)
                lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lab.setContentsMargins(10, 0, 0, 0)
                form.addWidget(lab)
            self.fields[n["name"]] = (n["english"], ed)
        form.addStretch(1)
        self.area.setWidget(body)
        self.status.setText(status)
        for b in (self.save_b, self.again_b):
            b.setVisible(bool(self.fields))
        self.show()
        self.raise_()
        self.activateWindow()

    def save(self, again=False):
        ch = self.ch
        changes = {k: [was, ed.text()] for k, (was, ed) in self.fields.items() if " ".join(ed.text().split()) != was}
        try:
            moved = fix_names(self.glossary, changes) if changes else []
        except (OSError, ValueError) as e:
            self.status.setText(f"Not saved: {getattr(e, 'strerror', None) or e}.")
            return
        job = self.main.job_of(ch)
        if moved:
            self.open(ch, job, f"Not saved: {', '.join(moved[:5])}{'…' if len(moved) > 5 else ''} changed in the "
                               "glossary since this was opened (another chapter, or an edit). Shown again as they are "
                               "now.", self.glossary)
            return
        why = None
        if again:
            if ch not in self.main.chapters:
                why = "it is no longer in the list"
            elif not same_file(ch.opts["names"], self.glossary):
                why = "it uses another names glossary now"
            elif ch.state not in (DONE, EXISTS):
                why = "it is being translated now, or waits to be"
            elif ch.opts["target"] != "en" or job is None or job != self.reviewed_job:
                why = "it uses a different language or job now"
        if again and why is None:
            self.close()
            self.main.on_action(ch, "again")
            return
        if again:
            self.open(ch, job, f"Saved, and not translated again: {why}.", self.glossary)
            return
        self.open(ch, job, ("Saved. " if changes else "Nothing changed. ") + "This chapter keeps its English until it "
                  "is translated again.", self.glossary)


class ProviderWindow(QtWidgets.QWidget):
    """The DeepSeek provider, in its own window: the API's address, the key and the model, in the repo's .env
    (chapters.set_provider; translate.py reads it). The key is never shown: its field is empty, and left empty keeps
    the one there."""
    saved = Signal()

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.setWindowTitle("DeepSeek provider · s-translator")
        self.resize(520, 360)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(6)
        v.addWidget(label("DeepSeek provider", bold=True, size=1.15))
        v.addWidget(label("Where the text to translate goes, and the key that goes with it: DeepSeek's own API, or "
                          "another provider of DeepSeek's models with an OpenAI-style API. Saved in the .env file in "
                          "the repository, readable only by you.", muted=True, wrap=True))
        self.url, self.key, self.model = QtWidgets.QLineEdit(), QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.url.setPlaceholderText("https://api.deepseek.com")
        self.key.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self.model.setPlaceholderText("deepseek-flash")
        for text, w, tip in (("Address", self.url, "The API's address, such as https://host/v1 (/chat/completions "
                                                   "is added); empty for DeepSeek's own"),
                             ("API key", self.key, "The provider's key"),
                             ("Model", self.model, "The model's name at this provider; empty for deepseek-flash")):
            lab = label(text, size=0.95)
            lab.setBuddy(w)
            w.setToolTip(tip)
            w.setClearButtonEnabled(w is not self.key)
            v.addWidget(lab)
            v.addWidget(w)
        self.note = label(size=0.9, muted=True, wrap=True)
        self.status = warning()
        v.addWidget(self.note)
        v.addWidget(self.status)
        v.addStretch(1)
        self.save_b = QtWidgets.QPushButton("Save")
        cancel = QtWidgets.QPushButton("Cancel")
        self.save_b.clicked.connect(self.save)
        cancel.clicked.connect(self.close)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(cancel)
        row.addWidget(self.save_b)
        v.addLayout(row)
        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, activated=self.close)
        restyle(self.save_b, tones().filled())
        restyle(self.status, f"QLabel {{ background: {tones().state['bad'][1].name()}; "
                             f"color: {tones().state['bad'][2].name()}; border-radius: 4px; padding: 6px 8px; }}")

    def open(self):
        p = provider()
        self.url.setText(p["set_url"])
        self.model.setText(p["set_model"])
        self.key.clear()
        self.key.setPlaceholderText("set: leave empty to keep it" if p["key"] else "the provider's key")
        self.note.setText("Set in the environment the app started with, which wins over the file: "
                          + ", ".join(p["from_env"]) if p["from_env"] else "")
        self.note.setVisible(bool(p["from_env"]))
        self.status.hide()
        self.show()
        self.raise_()
        self.activateWindow()

    def save(self):
        try:
            set_provider(self.url.text(), self.key.text() or None, self.model.text())
        except (OSError, ValueError) as e:
            self.status.setText(f"Not saved: {getattr(e, 'strerror', None) or e}.")
            self.status.show()
            return
        self.key.clear()
        self.close()
        self.saved.emit()

