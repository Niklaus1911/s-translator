"""The desktop app's page viewer (Viewer): one page at a time, large, in its own window, in any version it has so
far; and its Edit text panel (Editor), which changes a balloon's English and letters the page again (reletter.py)."""
import json
import time

import cli
import runtime_os
from chapters import into, out_problem
from gui_jobs import DONE, EXISTS, ROOT, STAGE_TEXT, STAGES, job_busy, load_image, side_by_side
from gui_look import GREEN, ICON, ORANGE, Segmented, icon, label, restyle, section, tones
from gui_qt import Qt, QtCore, QtGui, QtWidgets


class Editor(QtWidgets.QFrame):
    """The page viewer's text panel: the balloon picked on the page, its original text as the OCR read it, and its
    English, which the owner can change. Letter again letters the page with it (reletter.py: CPU only, the
    chapter's text size) and keeps it as a fix (edits.py) through resuming and Translate again."""
    KEY = (("fix", "Your fix (kept through Resume and Translate again)"), ("draft", "Changed, not lettered yet"),
           ("warn", "Tight, or the original text kept"))  # what the outlines on the page mean

    def __init__(self, viewer):
        super().__init__()
        self.viewer, self.fields, self.balloon = viewer, [], None
        self.setObjectName("editor")
        self.setFixedWidth(360)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(14, 12, 14, 14)
        v.setSpacing(6)
        head = QtWidgets.QHBoxLayout()
        self.title = label(bold=True, size=1.1)
        head.addWidget(self.title, 1)
        self.prev_b, self.next_b = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        for b, ic, text, d in ((self.prev_b, "go-up", "Previous balloon (Ctrl+Up)", -1),
                               (self.next_b, "go-down", "Next balloon (Ctrl+Down)", 1)):
            b.setObjectName("iconbtn")
            b.setIcon(icon(ic))
            b.setToolTip(text)
            b.setAccessibleName(text.split(" (")[0])
            b.clicked.connect(lambda _=False, d=d: viewer.step_balloon(d))
            head.addWidget(b)
        self.hint = label("Click a balloon on the page to change its English; change as many as you like, then "
                          "Letter again letters them all. Your English is kept as a fix: resuming and Translate "
                          "again keep it.", muted=True, wrap=True)
        self.form = QtWidgets.QVBoxLayout()
        self.form.setSpacing(4)
        self.note = label(size=0.9, wrap=True)
        self.key = QtWidgets.QWidget()
        kv = QtWidgets.QVBoxLayout(self.key)
        kv.setContentsMargins(0, 8, 0, 4)
        kv.setSpacing(5)
        self.swatches = {}
        for kind, text in self.KEY:
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(9)
            self.swatches[kind] = QtWidgets.QLabel()
            row.addWidget(self.swatches[kind])
            row.addWidget(label(text, size=0.9), 1)
            kv.addLayout(row)
        self.status = label(size=0.9, muted=True, wrap=True)
        self.go = QtWidgets.QPushButton("Letter again")
        self.go.setToolTip("Letter this page again with the English you changed on it (Ctrl+Enter)")
        self.go.clicked.connect(lambda: viewer.letter_again())
        self.undo = QtWidgets.QPushButton(icon("edit-undo"), "Back to the machine translation")
        self.undo.setToolTip("Drop your fix for this balloon and letter the page again")
        self.undo.clicked.connect(lambda: viewer.undo_fix())
        v.addLayout(head)
        v.addWidget(self.hint)
        v.addLayout(self.form)
        v.addWidget(self.note)
        v.addStretch(1)
        v.addWidget(self.key)
        v.addWidget(self.status)
        v.addWidget(self.go)
        v.addWidget(self.undo)
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=viewer.letter_again)
        for keys, d in (("Ctrl+Up", -1), ("Ctrl+Down", 1)):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=lambda d=d: viewer.step_balloon(d))
        self.retheme()
        self.show_balloon(None)

    def retheme(self):
        """The panel's colours from the palette: the note, Letter again, the outlines' key, the original's box."""
        t = tones()
        restyle(self, f"#editor {{ background: {t.window.name()}; border-left: 1px solid {t.rule.name()}; }}"
                      f"#src {{ background: {t.base.name()}; border: 1px solid {t.rule.name()}; border-radius: 6px; }}")
        restyle(self.note, f"QLabel {{ background: {t.state['warn'][1].name()}; color: {t.state['warn'][2].name()}; "
                           "border-radius: 4px; padding: 6px 8px; }")
        restyle(self.go, t.filled())
        dpr = self.devicePixelRatioF()
        for kind, (c, style) in {"fix": (QtGui.QColor(GREEN), Qt.PenStyle.SolidLine),
                                 "draft": (t.accent, Qt.PenStyle.DashLine),
                                 "warn": (QtGui.QColor(ORANGE), Qt.PenStyle.SolidLine)}.items():
            pm = QtGui.QPixmap(round(24 * dpr), round(14 * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            p = QtGui.QPainter(pm)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            p.setPen(QtGui.QPen(c, 2, style))
            p.drawRoundedRect(QtCore.QRectF(1, 1, 22, 12), 4, 4)
            p.end()
            self.swatches[kind].setPixmap(pm)

    def show_balloon(self, b, number=0, total=0, drafts=None):
        """The fields for one balloon (None: the hint only); drafts: {key: (block, text)} typed but not lettered."""
        while self.form.count():
            w = self.form.takeAt(0).widget()
            if w is not None:
                w.hide()  # (at once: deleteLater waits for the event loop, and the old fields would show meanwhile)
                w.deleteLater()
        self.fields, self.balloon = [], b
        self.hint.setVisible(b is None)
        self.title.setText(f"Balloon {number} of {total}" if b is not None else "Edit text")
        for w in (self.go, self.undo, self.prev_b, self.next_b):
            w.setVisible(b is not None)
        self.note.setVisible(False)
        ch = self.viewer.ch  # (the language its chapter is translated into names the fields)
        lang = into(ch.opts) if ch is not None else "English"
        self.hint.setText(f"Click a balloon on the page to change its {lang}; change as many as you like, then "
                          f"Letter again letters them all. Your {lang} is kept as a fix: resuming and Translate "
                          "again keep it.")
        if b is None:
            return
        for blk in b["blocks"]:
            box = QtWidgets.QFrame()
            box.setObjectName("src")
            bv = QtWidgets.QVBoxLayout(box)
            bv.setContentsMargins(10, 8, 10, 9)
            bv.setSpacing(3)
            bv.addWidget(section("Original · as read"))
            bv.itemAt(0).widget().setContentsMargins(0, 0, 0, 0)
            src = label(blk["src"] or "(no text read)", size=1.15, wrap=True)
            src.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            bv.addWidget(src)
            if blk["alt"] and blk["alt"] != blk["src"]:
                bv.addWidget(label(f"Other reading: {blk['alt']}", size=0.9, muted=True, wrap=True))
            self.form.addWidget(box)
            self.form.addWidget(section(lang))
            draft = (drafts or {}).get(blk["key"])
            ed = QtWidgets.QPlainTextEdit(draft[1] if draft is not None and draft[1] is not None else
                                          blk["fix"] if blk["fix"] is not None else blk["machine"])
            ed.setMaximumHeight(110)
            ed.textChanged.connect(lambda: self.undo.setEnabled(self.go.isEnabled() and self.can_undo()))
            self.form.addWidget(ed)
            if blk["fix"] is not None:
                machine = blk["machine"] or f"none (the translator gave no {lang})"
                self.form.addWidget(label(f"Machine translation: {machine}", size=0.9, muted=True, wrap=True))
            self.fields.append((blk, ed))
        self.undo.setEnabled(self.can_undo())
        if b.get("kind") == "source-kept" and b.get("why") == "no English":
            self.note.setText(f"The translator gave no {lang} for this balloon, so its original text was put back. "
                              f"Type the {lang} here.")
        elif b.get("kind") == "source-kept" and b.get("why") == "unsupported RTL glyph":
            self.note.setText("This font can’t draw every character right to left, so the original text was kept. "
                              "Replace the unsupported symbol and try again.")
        elif b.get("kind") == "source-kept":
            self.note.setText(f"No {lang} fitted this balloon, so its original text was put back. A shorter line "
                              "may fit.")
        elif b.get("tight") and b.get("size") and b.get("page_size"):
            self.note.setText(f"Tight: lettered at {b['size']} (the chapter's size is {b['page_size']:.0f}). A "
                              "shorter line reads better.")
        self.note.setVisible(b.get("kind") == "source-kept" or bool(b.get("tight")))

    def can_undo(self):
        """A fix, or English typed over the machine's: Back to the machine translation has something to undo."""
        return self.balloon is not None and any(
            blk["fix"] is not None or ed.toPlainText().strip() != blk["machine"].strip() for blk, ed in self.fields)

    def busy(self, on, text=""):
        self.go.setEnabled(not on)
        self.undo.setEnabled(not on and self.can_undo())
        self.status.setText(text)


class Viewer(QtWidgets.QWidget):
    """One page at a time, large, in its own window: any version the page has so far, the newest by default and
    replaced as the pipeline writes the next one; a version chosen by hand stays chosen (also for other pages)."""
    def __init__(self, main):
        super().__init__(main, Qt.WindowType.Window)
        self.main, self.ch, self.index, self.pinned, self.key = main, None, 0, None, None
        self.img, self.drag, self.press = QtGui.QImage(), None, None
        self.balloons, self.balloons_for, self.sel, self.helper, self.scale = [], None, None, None, 1.0
        # a page is (its chapter's job folder, its stem): the viewer serves every chapter, and stems repeat
        # {page: {key: (block, text)}}; {page: (when to look again, delay)}; {job folder: its chapter}
        self.drafts, self.balloons_wait, self.owner = {}, {}, {}
        self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.resize(900, 1000)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        barw = QtWidgets.QFrame()  # (named: the style sheet gives it the toolbar's look)
        barw.setObjectName("bar")
        bar = QtWidgets.QHBoxLayout(barw)
        bar.setContentsMargins(10, 7, 10, 7)
        bar.setSpacing(6)

        def button(ic, text, tip, slot, checkable=False):
            b = QtWidgets.QToolButton()
            if ic:
                b.setIcon(icon(ic))
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.setCheckable(checkable)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text and ic else
                                 Qt.ToolButtonStyle.ToolButtonTextOnly if text else Qt.ToolButtonStyle.ToolButtonIconOnly)
            b.clicked.connect(slot)
            return b
        self.prev = button("go-previous", "", "Previous page (←)", lambda: self.step(-1))
        self.next = button("go-next", "", "Next page (→)", lambda: self.step(1))
        self.where = label(bold=True)
        self.state = label(size=0.9, muted=True)
        bar.addWidget(self.prev)
        bar.addWidget(self.where)
        bar.addWidget(self.next)
        bar.addSpacing(8)
        bar.addWidget(self.state, 1)
        self.versions = {}
        for k, s in enumerate(STAGES, 1):
            b = button(None, STAGE_TEXT[s], f"The page {s} ({k}); Space switches between the original and the newest",
                       lambda _=False, s=s: self.pin(s), checkable=True)
            self.versions[s] = b
        self.seg = Segmented(self.versions.values(), exclusive=False)
        bar.addWidget(self.seg)
        bar.addSpacing(8)
        self.edit = button("document-edit", "Edit text", "Change a balloon's English and letter the page again (E)",
                           lambda: None, checkable=True)
        bar.addWidget(self.edit)
        self.side = button("view-split-left-right", "Side by side", "The original beside the version chosen (S)",
                           lambda: None, checkable=True)
        self.fit = button("zoom-fit-best", "Fit", "Fit the page in the window, or show it at full size (F, or a "
                          "double click on the page; drag a full-size page to move it)", lambda: None, checkable=True)
        self.fit.setChecked(True)
        bar.addWidget(self.side)
        bar.addWidget(self.fit)
        for b in (self.prev, self.next):
            b.setObjectName("iconbtn")
        for b in (self.edit, self.side, self.fit):
            b.setObjectName("btn")
        self.area = QtWidgets.QScrollArea()
        self.area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.area.setBackgroundRole(QtGui.QPalette.ColorRole.Dark)
        self.pic = QtWidgets.QLabel()
        self.area.setWidget(self.pic)
        self.area.viewport().installEventFilter(self)  # fitted to the page area's own size, once it has one
        self.pic.installEventFilter(self)  # double click: fit / full size; drag: move a full-size page; click: a balloon
        self.editor = Editor(self)
        self.editor.hide()
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(self.area, 1)
        body.addWidget(self.editor)
        v.addWidget(barw)
        v.addLayout(body, 1)
        for keys, slot in (("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)),
                           ("PgUp", lambda: self.step(-1)), ("PgDown", lambda: self.step(1)),
                           ("Home", lambda: self.step(-10**6)), ("End", lambda: self.step(10**6)),
                           ("1", lambda: self.pin("original")), ("2", lambda: self.pin("erased")),
                           ("3", lambda: self.pin("translated")), ("Space", self.compare),
                           ("S", self.side.toggle), ("F", self.fit.toggle), ("E", self.edit.toggle),
                           ("Escape", self.escape)):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, activated=slot)
        self.fit.toggled.connect(self.render)
        self.side.toggled.connect(self.side_toggled)
        self.edit.toggled.connect(self.edit_toggled)
        self.retheme()

    def retheme(self):
        """The page on a dark backdrop, the version buttons and Edit text in the theme's colours."""
        t = tones()
        pal = self.area.palette()
        pal.setColor(QtGui.QPalette.ColorRole.Dark, t.backdrop)
        self.area.setPalette(pal)
        self.seg.restyle()
        self.editor.retheme()
        restyle(self.edit, f"QToolButton:checked {{ background: {t.fill.name()}; color: {t.on_fill.name()}; "
                           f"border: 1px solid {t.fill.name()}; border-radius: 6px; padding: 5px 12px; font-weight: 600; }}"
                           f"QToolButton:checked:focus {{ border-color: {t.text.name()}; }}")

    def changeEvent(self, e):
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "seg"):
            self.retheme()
        super().changeEvent(e)

    def escape(self):
        """Escape leaves the English being typed (without closing the window), else closes the viewer."""
        if isinstance(QtWidgets.QApplication.focusWidget(), QtWidgets.QPlainTextEdit):
            self.area.setFocus()
        else:
            self.close()

    # --- editing a balloon's English
    def can_edit(self, pg):
        """(the job folder, None) when this page's text can be changed, else (None, why not)."""
        ch = self.ch
        if ch is None or ch is self.main.current or ch.state not in (DONE, EXISTS):
            return None, "Only a finished chapter's text can be changed"
        job = self.main.job_of(ch)
        if job is None or not (job / "job.json").exists() or not (job / "letter").is_dir():
            return None, ("Its job folder is gone (deleted when done, or after "
                          f"{cli.KEEP_DAYS} days), and lettering again needs it")
        if pg is None or pg.stem is None or "translated" not in pg.versions:
            return None, "This page has no lettered version"
        if (why := out_problem(ch, self.main.chapters)) is not None:  # (another chapter's file, or not one of ours)
            return None, f"Its translation can't be changed here: {why}"
        if not ch.out.is_file():
            return None, f"{ch.out.name} was moved or deleted (Translate again makes it again)"
        return job, None

    def edit_toggled(self, on):
        if not on:
            self.capture()  # (English typed but not lettered stays a draft of its page)
        if on and not self.editor.isVisible():  # the panel beside the page takes its own room
            room = self.screen().availableGeometry().width() - 40 if self.screen() else 1600
            if self.width() + self.editor.width() <= room:
                self.resize(self.width() + self.editor.width(), self.height())
        self.editor.setVisible(on)
        self.side.setEnabled(not on)
        if on:
            self.side.setChecked(False)
        self.balloons, self.balloons_for, self.sel, self.key = [], None, None, None
        self.editor.show_balloon(None)
        self.refresh()

    def run_helper(self, args, done, stdin=None, failed=None):
        """reletter.py in the venv (the letterer needs numpy and OpenCV); done(result) with its JSON, or the panel
        says what went wrong (an error's last line: no page text)."""
        proc = QtCore.QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        if runtime_os.WINDOWS:
            from gui_windows import guard_child
            guard_child(proc)

        def finished(code, status):
            out, err = bytes(proc.readAllStandardOutput()), bytes(proc.readAllStandardError())
            self.helper = None
            proc.deleteLater()
            try:
                result = json.loads(out) if code == 0 and status == QtCore.QProcess.ExitStatus.NormalExit else None
            except ValueError:
                result = None
            if result is None:
                last = [ln for ln in err.decode(errors="replace").splitlines() if ln.strip()][-1:] or ["no output"]
                self.editor.busy(False, f"That didn't work: {last[0][:200]}")
                if failed is not None:
                    failed()
                return
            done(result)

        def error(err):
            if err == QtCore.QProcess.ProcessError.FailedToStart:
                self.helper = None
                self.editor.busy(False, f"That didn't work: {proc.errorString()[:200]}")
                proc.deleteLater()
                if failed is not None:
                    failed()

        proc.finished.connect(finished)
        proc.errorOccurred.connect(error)
        self.helper = proc
        proc.start(str(cli.PY), [*runtime_os.PY_FLAGS, str(ROOT / "reletter.py"), *map(str, args)])
        if stdin is not None:
            proc.write(stdin)
        proc.closeWriteChannel()

    def shown_page(self):
        """The page on show as (its chapter's job folder, its stem), when it can be edited."""
        pg, _ = self.page()
        job = self.can_edit(pg)[0] if pg is not None else None
        return (str(job), pg.stem) if job is not None else None

    def load_balloons(self, job, pg):
        self.balloons_for = pid = (str(job), pg.stem)
        said = self.editor.status.text()  # (e.g. that a page was just lettered again: still true afterwards)
        self.editor.busy(True, "Finding the balloons…")

        def done(result):
            self.editor.busy(False, said)
            self.balloons_wait.pop(pid, None)
            if pid != self.shown_page():  # the viewer moved on: the next refresh asks for that page's
                if self.balloons_for == pid:
                    self.balloons_for = None
                return
            self.balloons = result["balloons"]
            gone = self.prune_drafts(pid, self.balloons)
            if gone:
                self.editor.busy(False, f"{gone} change{'s' if gone > 1 else ''} typed earlier on this page "
                                 f"{'were' if gone > 1 else 'was'} dropped: the page was translated again since.")
            else:
                self.draft_note()
            self.render()

        def failed():  # asked again after 5 s, then 10, 20... up to a minute (this page only)
            delay = min(60, 2 * self.balloons_wait.get(pid, (0, 2.5))[1])
            self.balloons_wait[pid] = (time.time() + delay, delay)
            if self.balloons_for == pid:
                self.balloons_for = None
        self.run_helper(["balloons", job, pg.stem], done, failed=failed)

    def capture(self):
        """The English typed in the panel, kept as a draft of its page until Letter again (so several balloons of
        a page are changed, then lettered in one go: one lettering, one rewrite of the .en.cbz)."""
        pid = self.balloons_for
        if pid is None or not self.editor.fields:
            return
        page = self.drafts.setdefault(pid, {})
        self.owner[pid[0]] = self.ch  # (the chapter whose job it is, while its job is being looked for again)
        for blk, ed in self.editor.fields:
            text = ed.toPlainText().strip()
            if text != (blk["fix"] if blk["fix"] is not None else blk["machine"]).strip():
                page[blk["key"]] = (blk, text)
            else:
                page.pop(blk["key"], None)
        if not page:
            self.drafts.pop(pid, None)

    def prune_drafts(self, pid, balloons):
        """The page's drafts against its balloons as they are now: a draft whose block is gone (the page was read
        again) or whose source or machine English changed (translated again) is dropped; how many were."""
        page = self.drafts.get(pid)
        if not page:
            return 0
        now = {blk["key"]: blk for b in balloons for blk in b["blocks"]}
        gone = 0
        for k, (blk, text) in list(page.items()):
            new = now.get(k)
            if new is None or (new["src"], new["machine"]) != (blk["src"], blk["machine"]):
                del page[k]
                gone += 1
            else:
                page[k] = (new, text)  # (its fix as it is now)
        if not page:
            self.drafts.pop(pid, None)
        return gone

    def has_drafts(self, ch):
        """Whether English typed on a chapter's pages waits to be lettered (the field on show counts too)."""
        self.capture()
        return any(self.owner.get(k[0]) is ch and v for k, v in self.drafts.items())

    def forget(self, ch):
        """The English typed on a chapter's pages goes (the chapter leaves the list, or its options give it another
        job); how many balloons had some."""
        n = 0
        for pid in [k for k in self.drafts if self.owner.get(k[0]) is ch]:
            n += len(self.drafts.pop(pid))
        if ch is self.ch:  # (the panel's balloon was that job's: never captured into it again)
            self.balloons, self.balloons_for, self.sel = [], None, None
            self.editor.show_balloon(None)
        return n

    def draft_where(self):
        """Where the drafts are, for the close question: each chapter with its page numbers."""
        where = []
        for ch in self.main.chapters:
            stems = {k[1] for k in self.drafts if self.owner.get(k[0]) is ch}
            if stems:
                nums = sorted(pg.number for pg in self.main.scan_pages(ch) if pg.stem in stems)
                where.append(f"{ch.label}" + (f" (page{'s' if len(nums) > 1 else ''} "
                                              f"{', '.join(map(str, nums))})" if nums else ""))
        return where

    def draft_note(self):
        n = len(self.drafts.get(self.balloons_for, {}))
        if n and self.helper is None:
            self.editor.busy(False, f"{n} balloon{'s' if n > 1 else ''} changed on this page: Letter again letters "
                             f"{'them all' if n > 1 else 'it'}.")

    def show_selected(self):
        b = self.balloons[self.sel]
        self.editor.show_balloon(b, self.sel + 1, len(self.balloons), self.drafts.get(self.balloons_for))

    def step_balloon(self, d):
        """The next (d=1) or previous (d=-1) balloon of the page, round from the last to the first; what was typed
        stays a draft. A full-size page scrolls to it."""
        if not self.balloons or not self.edit.isChecked():
            return
        self.capture()
        n = len(self.balloons)
        self.sel = (self.sel + d) % n if self.sel is not None else (0 if d > 0 else n - 1)
        self.show_selected()
        self.draft_note()
        self.render()
        x0, y0, x1, y1 = self.outline(self.balloons[self.sel])
        self.area.ensureVisible(int((x0 + x1) / 2 * self.scale), int((y0 + y1) / 2 * self.scale),
                                int((x1 - x0) / 2 * self.scale) + 40, int((y1 - y0) / 2 * self.scale) + 40)
        if self.editor.fields:
            self.editor.fields[0][1].setFocus()

    @staticmethod
    def outline(b):
        """What Edit text outlines for a balloon: the English as the letterer set it. A page lettered before the
        letterer recorded that, and a balloon whose original text was put back, have the source text's box."""
        return b.get("text_box") or b["box"]

    def select_at(self, pos):
        """The balloon under a click on the page: the smallest one whose outline holds the point, else the
        smallest whose original text did (the middle of a balloon the English doesn't fill)."""
        x, y = pos.x() / self.scale, pos.y() / self.scale

        def under(box_of):
            return [(abs((q[2] - q[0]) * (q[3] - q[1])), i) for i, q in enumerate(map(box_of, self.balloons))
                    if q[0] <= x <= q[2] and q[1] <= y <= q[3]]
        hits = under(self.outline) or under(lambda b: b["box"])
        if hits:
            self.capture()
            self.sel = min(hits)[1]
            self.show_selected()
            self.draft_note()
            self.render()

    def letter_again(self, restore=False):
        """Letter the page again with every balloon changed on it (restore: only this balloon, back to the
        machine's English; the page's other changes stay drafts)."""
        b = self.editor.balloon
        pg, _ = self.page()
        job, why = self.can_edit(pg)
        if b is None or self.helper is not None or job is None:
            if why:
                self.editor.busy(False, why)
            return
        pid = (str(job), pg.stem)
        if self.balloons_for != pid:  # (the panel still shows another page's balloon)
            return
        self.capture()
        if restore:
            if all(blk["fix"] is None for blk, _ in self.editor.fields):  # only typed, never lettered: no lettering
                page = self.drafts.get(pid, {})
                for blk, _ in self.editor.fields:
                    page.pop(blk["key"], None)
                if not page:
                    self.drafts.pop(pid, None)
                self.show_selected()
                self.render()
                self.editor.busy(False, "Back to the machine translation (the page didn't change).")
                return
            send = {blk["key"]: (blk, None) for blk, _ in self.editor.fields}
        else:
            send = dict(self.drafts.get(pid, {}))
            if not send:
                self.editor.busy(False, "Nothing changed on this page.")
                return
            empty = {k for k, (_, text) in send.items() if not text}
            if empty:
                i = next((n for n, bal in enumerate(self.balloons) if any(x["key"] in empty for x in bal["blocks"])), 0)
                self.sel = i
                self.show_selected()
                self.render()
                self.editor.busy(False, f"Balloon {i + 1} has no English: write it, or go back to the machine "
                                 "translation.")
                return
        # the changes go to reletter.py, which writes them under the job's lock (never beside a pipeline run)
        changes = {"set": {}, "drop": []}
        for key, (blk, text) in send.items():
            if text is None or text == blk["machine"].strip():
                changes["drop"].append(key)
            else:
                changes["set"][key] = {"text": text, "src": blk["src"]}
        self.editor.busy(True, "Lettering the page again…")
        ch, sel = self.ch, self.sel

        out = ch.out

        def done(result):
            self.key = None
            left = self.drafts.get(pid, {})
            for k in send:  # (what was lettered is no draft any more; the page's other drafts stay)
                left.pop(k, None)
            if not left:
                self.drafts.pop(pid, None)
            if ch.scan is not None:  # the lettered page changed: look again (the last scan bridges the new file's
                ch.scan = (0, ch.scan[1])  # settling time, so the page stays "translated" meanwhile)
            if self.main.job_of(ch) == job:  # (still its job: not other settings meanwhile)
                self.main.fixes_changed(ch, result["fixes"])
            n = len(self.drafts.get(pid, {}))
            self.editor.busy(False, f"Done: the page and {out.name} are updated." + (
                f" {n} balloon{'s' if n > 1 else ''} still changed on this page, not lettered yet." if n else ""))
            if ch is self.ch and pid == self.shown_page():  # (else the viewer moved on: its page's balloons load)
                self.balloons = result["balloons"]
                if sel is not None and sel < len(self.balloons):
                    self.sel = sel
                    self.show_selected()
            self.refresh()
        self.run_helper(["page", job, pg.stem, out], done, json.dumps(changes, ensure_ascii=False).encode())

    def confirm_discard(self):
        """True when the viewer may close: no English typed but not lettered, or the owner lets it go."""
        self.capture()
        n = sum(len(v) for v in self.drafts.values())
        if not n:
            return True
        where = self.draft_where()
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Question, "s-translator",
                                    f"{n} balloon{'s' if n > 1 else ''} changed but not lettered"
                                    + (f": {'; '.join(where)}." if where else "."), parent=self)
        box.setInformativeText("Letter again keeps them. Close anyway and lose the change"
                               f"{'s' if n > 1 else ''}?")
        box.addButton("Keep editing", QtWidgets.QMessageBox.ButtonRole.RejectRole)
        lose = box.addButton("Discard", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        box.exec()
        if box.clickedButton() is lose:
            self.drafts.clear()
            self.editor.show_balloon(None)
            return True
        return False

    def closeEvent(self, e):
        if self.confirm_discard():
            e.accept()
        else:
            e.ignore()

    def undo_fix(self):
        self.letter_again(restore=True)

    def side_toggled(self, on):
        """Side by side wants a landscape window: a portrait one is widened (within the screen)."""
        if on and self.width() < self.height() * 1.2:
            room = self.screen().availableGeometry().width() if self.screen() else 1600
            self.resize(min(room - 40, int(self.height() * 1.4)), self.height())
        self.refresh()

    def open(self, ch, index):
        if ch is not self.ch or not self.isVisible():  # (another chapter, or it was closed: the balloons afresh)
            self.capture()
            self.balloons, self.balloons_for, self.sel = [], None, None
            self.editor.show_balloon(None)
        self.ch, self.index, self.key = ch, index, None
        self.refresh()
        self.show()
        self.raise_()
        self.activateWindow()

    def page(self):
        pages = self.main.scan_pages(self.ch) if self.ch is not None else []
        if not pages:
            return None, 0
        self.index = max(0, min(len(pages) - 1, self.index))
        return pages[self.index], len(pages)

    def step(self, d):
        self.index += d
        self.key = None
        self.refresh()
        self.main.follow_viewer(self.index)

    def pin(self, stage):
        pg, _ = self.page()
        if pg is not None and stage in pg.versions:
            self.pinned = stage
            self.refresh()

    def compare(self):
        pg, _ = self.page()
        if pg is not None:
            shown = self.pinned if self.pinned in pg.versions else pg.newest
            self.pin(pg.newest if shown == "original" else "original")

    def refresh(self):
        if self.ch is None or self.ch not in self.main.chapters:
            if self.ch is not None:
                self.forget(self.ch)
            self.ch, self.balloons, self.balloons_for, self.sel = None, [], None, None
            self.editor.show_balloon(None)
            self.hide()  # (not close(): other chapters' drafts are asked about when the app closes, not now)
            return
        pg, n = self.page()
        if pg is None:
            self.where.setText("No pages yet")
            return
        stage = self.pinned if self.pinned in pg.versions else pg.newest
        job, why = self.can_edit(pg)
        self.edit.setEnabled(job is not None or self.edit.isChecked())
        self.edit.setToolTip("Change a balloon's English and letter the page again (E)" if job is not None else why)
        if self.edit.isChecked():
            if job is None:  # (the chapter started again, or this page has nothing lettered)
                self.capture()
                self.editor.busy(False, why)
                self.balloons, self.balloons_for, self.sel = [], None, None
                self.editor.show_balloon(None)
            else:
                stage = "translated"
                pid = (str(job), pg.stem)
                if self.balloons_for not in (pid, None):  # another page: its balloons, never the last page's
                    self.capture()  # (what was typed on the last page stays a draft there)
                    self.balloons, self.sel, self.balloons_for = [], None, None
                    self.editor.show_balloon(None)
                if self.balloons_for is None and self.helper is None and \
                        time.time() >= self.balloons_wait.get(pid, (0, 0))[0]:
                    if job_busy(job):  # (checked here: a busy job costs no helper process)
                        self.editor.busy(False, "The chapter is being translated (its job is in use): its balloons "
                                         "show once that has finished.")
                    else:
                        self.load_balloons(job, pg)
        side = self.side.isChecked()
        if side and stage == "original" and pg.newest != "original":
            stage = pg.newest  # side by side: the original is already on the left
        editing = self.edit.isChecked() and job is not None
        for s, b in self.versions.items():
            b.setEnabled(s in pg.versions and not (side and s == "original") and not editing)
            b.setChecked(s == stage)
        self.where.setText(f"Page {pg.number} of {n}")
        name = "" if self.ch.opts["private"] else pg.name
        self.state.setText(" · ".join(x for x in (name, pg.working) if x))
        self.setWindowTitle(f"Page {pg.number} · {self.ch.label} — s-translator")
        self.prev.setEnabled(self.index > 0)
        self.next.setEnabled(self.index < n - 1)
        srcs = tuple(pg.versions.get(x) for x in (("original", stage) if side and stage != "original" else (stage,)))
        if None not in srcs and srcs != self.key:
            imgs = [load_image(x) for x in srcs]
            if not any(i.isNull() for i in imgs):  # (else: not readable yet; the next refresh tries again)
                self.img, self.key = side_by_side(imgs), srcs
                self.render()

    def render(self):
        if self.img.isNull():
            return
        dpr = self.devicePixelRatioF()
        if self.fit.isChecked():
            box = self.area.viewport().size() * dpr
            img = self.img if self.img.width() <= box.width() and self.img.height() <= box.height() else \
                self.img.scaled(box, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        else:
            img = self.img
        f = img.width() / max(1, self.img.width())
        self.scale = f / dpr  # a click on the page, in the label's own pixels, to the page's pixels
        if self.edit.isChecked() and self.balloons:
            img = img.convertToFormat(QtGui.QImage.Format.Format_ARGB32_Premultiplied)
            p = QtGui.QPainter(img)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            hl = self.palette().color(QtGui.QPalette.ColorRole.Highlight)
            for i, b in enumerate(self.balloons):
                x0, y0, x1, y1 = (v * f for v in self.outline(b))
                fixed = any(blk["fix"] is not None for blk in b["blocks"])
                c = QtGui.QColor(GREEN if fixed else ORANGE if b.get("tight") or b.get("kind") == "source-kept"
                                 else hl)
                fill = QtGui.QColor(c)
                fill.setAlphaF(0.22 if i == self.sel else 0.0)
                if i != self.sel:  # (light: the page is for reading; the picked balloon stands out)
                    c.setAlphaF(0.55)
                p.setBrush(fill)
                pen = QtGui.QPen(c, (3.0 if i == self.sel else 1.3) * dpr)
                if any(blk["key"] in self.drafts.get(self.balloons_for, {}) for blk in b["blocks"]):
                    pen.setStyle(Qt.PenStyle.DashLine)  # (changed, not lettered yet)
                    pen.setColor(QtGui.QColor(hl))
                    pen.setWidthF(2.4 * dpr)
                p.setPen(pen)
                p.drawRoundedRect(QtCore.QRectF(x0 - 3 * dpr, y0 - 3 * dpr, x1 - x0 + 6 * dpr, y1 - y0 + 6 * dpr),
                                  6 * dpr, 6 * dpr)
            p.end()
        pm = QtGui.QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        self.pic.setPixmap(pm)
        self.pic.resize(pm.size() / dpr)
        self.pic.setCursor(Qt.CursorShape.ArrowCursor if self.fit.isChecked() else Qt.CursorShape.OpenHandCursor)

    def eventFilter(self, obj, ev):
        t = ev.type()
        if obj is self.pic:
            if t == QtCore.QEvent.Type.MouseButtonDblClick:
                self.fit.toggle()
                return True
            bars = (self.area.horizontalScrollBar(), self.area.verticalScrollBar())
            if t == QtCore.QEvent.Type.MouseButtonPress:
                self.press = ev.position()
                if not self.fit.isChecked():
                    self.drag = (ev.globalPosition(), bars[0].value(), bars[1].value())
                    self.pic.setCursor(Qt.CursorShape.ClosedHandCursor)
            elif t == QtCore.QEvent.Type.MouseMove and self.drag is not None:
                d = ev.globalPosition() - self.drag[0]
                bars[0].setValue(int(self.drag[1] - d.x()))
                bars[1].setValue(int(self.drag[2] - d.y()))
            elif t == QtCore.QEvent.Type.MouseButtonRelease:
                if self.drag is not None:
                    self.drag = None
                    self.pic.setCursor(Qt.CursorShape.OpenHandCursor)
                if self.press is not None and self.edit.isChecked() and \
                        (ev.position() - self.press).manhattanLength() < 5:  # a click, not a drag
                    self.select_at(ev.position())
                self.press = None
        elif t == QtCore.QEvent.Type.Resize and self.fit.isChecked():
            self.render()
        return super().eventFilter(obj, ev)
