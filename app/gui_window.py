"""The desktop app's main window (Main): the list of chapters and the one cli.py process that works through it, the
settings beside it, the Pages and Messages panel under it, and the list kept between sessions."""
import concurrent.futures
import json
import os
import secrets
import shutil
import time
from pathlib import Path

import cli
import dml_runtime
import runtime_os
import edits  # (the owner's fixes to a translation; standard library only)
from gui_jobs import (DEFAULT_OPTS, DONE, EXISTS, FAILED, QUEUED, REFUSED, ROOT, RUNNING, STAGES, STATE_TEXT, STOPPED,
                      STOPPING, Chapter, carry, deepseek_key, first_page, input_pages, job_pages, one_pass,
                      out_problem, stamp, tilde, time_left)
from gui_look import ICON, icon, label, restyle, tones
from gui_panels import ACTIONS, Card, Empty, NamesReview, Options, PagesView, shown
from gui_qt import Qt, QtCore, QtDBus, QtGui, QtNetwork, QtWidgets
from gui_viewer import Viewer

DESKTOP_ID = "s-translator.desktop"  # install_menu()'s file: the taskbar entry the progress goes to
STOP_KILL_S = 90  # the command waits up to 30 s for the pipeline after a stop; after this long it is killed
JOB_RETRY_S = 10  # a chapter whose job folder couldn't be found (input unreadable) is looked at again after this


class Main(QtWidgets.QMainWindow):
    def __init__(self, state_file, jobs):
        super().__init__()
        self.state_file, self.jobs = Path(state_file), Path(jobs).expanduser().resolve()
        self.chapters, self.items = [], {}
        self.active = False      # the list is being worked through (Translate pressed, not stopped)
        self.current = self.proc = None
        self.stop_id = self.tray = None
        self.buf, self.quitting, self.loading, self.log_of, self.last_run = b"", False, False, None, None
        self.shown_progress = None  # (title, taskbar fraction) last set
        self.panel_which, self.panel_h, self.pages_of, self.viewer = None, 280, None, None
        self.review = None  # the Review names window, once opened
        self.panel_user = False  # the user has dragged the panel's edge: keep their height
        self.followed = None  # the page in work the Pages panel last scrolled to
        # job folders' checksums, off the window's thread: one worker for the chapters being looked at, and one for
        # the chapter being translated, so its progress never waits behind them
        self.pool = concurrent.futures.ThreadPoolExecutor(1)
        self.run_pool = concurrent.futures.ThreadPoolExecutor(1)
        self.cover_pool = concurrent.futures.ThreadPoolExecutor(1)  # the chapters' first pages, for their rows
        self.covers = {}  # input paths: their first page (a QImage, null if unreadable), or the Future making it
        self.setWindowTitle("s-translator")
        self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.setAcceptDrops(True)
        self.setMinimumSize(780, 560)
        self.build()
        self.load()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.pages_timer = QtCore.QTimer(self)
        self.pages_timer.timeout.connect(self.refresh_pages)
        self.pages_timer.start(1000)
        self.refresh()

    # --- the window
    def build(self):
        tb = self.addToolBar("Main")
        tb.setObjectName("main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.setIconSize(QtCore.QSize(16, 16))
        brand = QtWidgets.QWidget()  # the app's mark and name, as on its icon
        bh = QtWidgets.QHBoxLayout(brand)
        bh.setContentsMargins(2, 0, 14, 0)
        bh.setSpacing(9)
        mark = QtWidgets.QLabel()
        mark.setPixmap(QtGui.QIcon(str(ICON)).pixmap(26, 26))
        bh.addWidget(mark)
        bh.addWidget(label("s-translator", size=1.15, bold=True))
        tb.addWidget(brand)

        def act(ic, text, slot, key=None, tip=None, add=True):
            a = QtGui.QAction(icon(ic), text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QtGui.QKeySequence(key))
            a.setToolTip(f"{tip} ({QtGui.QKeySequence(key).toString(QtGui.QKeySequence.SequenceFormat.NativeText)})"
                         if key else tip)
            if add:
                tb.addAction(a)
                tb.widgetForAction(a).setCursor(Qt.CursorShape.PointingHandCursor)
            return a
        self.a_files = act("file-add", "Add files…", self.pick_files, "Ctrl+O",
                           "Add CBZ/ZIP files, or page images (images chosen together are one chapter)")
        self.a_folder = act("folder-add", "Add folder…", self.pick_folder, "Ctrl+Shift+O",
                            "Add a folder of page images as one chapter")
        tb.addSeparator()
        self.a_start = act("media-playback-start", "Translate", self.start, "Ctrl+Return",
                           "Translate the waiting chapters, one after another")
        self.a_stop = act("media-playback-stop", "Stop", self.stop, None,
                          "Stop the chapter being translated; Resume continues where it stopped")
        for a in (self.a_start, self.a_stop):  # (one of the two shows: Stop while a chapter runs)
            tb.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.a_clear = act("clear", "Clear finished", self.remove_finished, None,
                           "Remove the finished chapters from the list (no file is deleted)", add=False)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        # the running chapter's progress, as in the window title and on the taskbar
        prog = QtWidgets.QWidget()
        ph = QtWidgets.QHBoxLayout(prog)
        ph.setContentsMargins(0, 0, 10, 0)
        ph.setSpacing(8)
        self.prog_name, self.prog_pct, self.prog_left = label(muted=True), label(bold=True), label(muted=True)
        self.prog_bar = QtWidgets.QProgressBar()
        self.prog_bar.setRange(0, 1000)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setFixedSize(120, 6)
        for w in (self.prog_name, self.prog_bar, self.prog_pct, self.prog_left):
            ph.addWidget(w)
        self.a_prog = tb.addWidget(prog)
        self.a_prog.setVisible(False)
        self.toolbar = tb
        quit_ = QtGui.QAction("Quit", self)
        quit_.setShortcut(QtGui.QKeySequence.StandardKey.Quit)
        quit_.triggered.connect(self.close)
        self.addAction(quit_)

        self.options = Options()
        self.options.changed.connect(self.options_changed)
        self.options.apply.clicked.connect(self.apply_selected)
        side = QtWidgets.QScrollArea()
        side.setObjectName("side")
        side.setWidget(self.options)
        side.setWidgetResizable(True)
        side.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setMinimumWidth(320)

        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("chapters")
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setAcceptDrops(False)
        self.list.viewport().setAcceptDrops(False)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.context_menu)
        self.list.itemSelectionChanged.connect(self.selection_changed)
        self.tint()
        self.list.viewport().installEventFilter(self)  # the cards' heights follow the list's width
        self.list.itemDoubleClicked.connect(lambda it: self.on_action(it.data(Qt.ItemDataRole.UserRole), "open"))
        for keys, slot in ((QtGui.QKeySequence.StandardKey.Delete, self.remove_selected),
                           ("Return", self.open_selected), ("Enter", self.open_selected),
                           ("Ctrl+Up", lambda: self.move_selected(-1)), ("Ctrl+Down", lambda: self.move_selected(1))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(keys), self.list)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
        self.stack = QtWidgets.QStackedWidget()
        self.empty = Empty(self.pick_files, self.pick_folder)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.list)
        self.overlay = label("Drop to add the chapters", size=1.4, bold=True)
        self.overlay.setParent(self.stack)
        self.overlay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.overlay.hide()

        # under the list: the selected (or running) chapter's pages, or the command's messages for it
        self.bar = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(self.bar)
        bar.setContentsMargins(6, 5, 6, 5)
        bar.setSpacing(4)

        def tab(text, ic, tip):
            b = QtWidgets.QToolButton()
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setIcon(icon(ic))
            b.setText(text)
            b.setToolTip(tip)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            return b
        self.pages_toggle = tab("Pages", "view-preview", "The selected chapter's pages, as far as they have come")
        self.log_toggle = tab("Messages", "format-justify-left", "The command's messages for the selected chapter")
        self.pages_toggle.toggled.connect(lambda on: self.tab_toggled("pages", on))
        self.log_toggle.toggled.connect(lambda on: self.tab_toggled("messages", on))
        self.panel_title = label(size=0.9, muted=True)
        self.follow = tab("Follow", "go-jump", "Keep the page being worked on in view")
        self.follow.setChecked(True)
        self.full_log = tab("Full log", "text-x-generic", "The pipeline's own messages for this chapter (the job's "
                            "console log)")
        self.full_log.setCheckable(False)
        self.full_log.setObjectName("link")
        self.full_log.clicked.connect(self.open_full_log)
        bar.addWidget(self.pages_toggle)
        bar.addWidget(self.log_toggle)
        bar.addSpacing(8)
        bar.addWidget(self.panel_title, 1)
        bar.addWidget(self.follow)
        bar.addWidget(self.full_log)
        self.pages = PagesView()
        self.pages.setObjectName("pages")
        self.pages.itemActivated.connect(lambda it: self.open_viewer(self.pages.row(it)))
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setPlaceholderText("No messages yet: the command's messages appear here when the chapter runs")
        self.panel = QtWidgets.QStackedWidget()
        self.panel.addWidget(self.pages)
        self.panel.addWidget(self.log)
        self.panel.hide()
        self.tint()

        self.bottom = QtWidgets.QFrame()  # a card: its bar, a line, then Pages or Messages
        self.bottom.setObjectName("panelcard")
        bv = QtWidgets.QVBoxLayout(self.bottom)
        bv.setContentsMargins(1, 1, 1, 1)
        bv.setSpacing(0)
        self.panel_rule = QtWidgets.QFrame()
        self.panel_rule.setObjectName("rule")
        self.panel_rule.setFixedHeight(1)
        self.panel_rule.hide()
        bv.addWidget(self.bar)
        bv.addWidget(self.panel_rule)
        bv.addWidget(self.panel, 1)
        self.vsplit = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self.vsplit.setObjectName("vsplit")
        self.vsplit.setHandleWidth(14)  # (the gap between the two cards)
        self.vsplit.addWidget(self.stack)
        self.vsplit.addWidget(self.bottom)
        self.vsplit.setCollapsible(0, False)
        self.vsplit.setCollapsible(1, False)
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.splitterMoved.connect(self.panel_dragged)
        # the list's heading: Chapters, how many, where they stand, Clear finished
        self.head = QtWidgets.QWidget()
        hh = QtWidgets.QHBoxLayout(self.head)
        hh.setContentsMargins(2, 0, 0, 0)
        hh.setSpacing(10)
        self.count = label(size=0.9)
        self.count.setObjectName("count")
        self.summary = label(size=0.95, muted=True)
        clear = QtWidgets.QToolButton()
        clear.setObjectName("link")
        clear.setDefaultAction(self.a_clear)
        clear.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        clear.setCursor(Qt.CursorShape.PointingHandCursor)
        for w, stretch in ((label("Chapters", size=1.3, bold=True), 0), (self.count, 0), (QtWidgets.QWidget(), 1),
                           (self.summary, 0), (clear, 0)):
            hh.addWidget(w, stretch)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(18, 14, 18, 14)
        rv.setSpacing(12)
        rv.addWidget(self.head)
        rv.addWidget(self.vsplit, 1)
        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        split.setObjectName("hsplit")
        split.setHandleWidth(1)  # (the line between the settings and the list)
        split.addWidget(side)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setCollapsible(0, False)
        split.setSizes([340, 780])
        self.setCentralWidget(split)
        self.resize(1120, 800)

    def tint(self):
        """Colours that follow the theme: selected rows lightly tinted (the cards' coloured states stay readable)
        and the drop highlight."""
        app = QtWidgets.QApplication.palette()
        base, hl = app.color(QtGui.QPalette.ColorRole.Base), app.color(QtGui.QPalette.ColorRole.Highlight)

        def mix(k):
            return QtGui.QColor.fromRgbF(*(a * (1 - k) + b * k for a, b in zip(
                (base.redF(), base.greenF(), base.blueF()), (hl.redF(), hl.greenF(), hl.blueF()))))
        pal = self.list.palette()
        pal.setColor(QtGui.QPalette.ColorRole.Highlight, mix(0.22))
        pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, app.color(QtGui.QPalette.ColorRole.Text))
        self.list.setPalette(pal)
        if hasattr(self, "overlay"):
            self.overlay.setStyleSheet(f"background: {mix(0.12).name()}; color: {hl.name()}; "
                                       f"border: 2px dashed {hl.name()}; border-radius: 8px;")
        t = tones()
        restyle(self, t.css())  # (the viewer, a child window, takes it too)
        tb = self.toolbar
        restyle(tb.widgetForAction(self.a_start), t.filled("QToolButton"))
        bad = t.state["bad"][2].name()
        restyle(tb.widgetForAction(self.a_stop), f"QToolButton {{ color: {bad}; border: 1px solid {bad}; "
                                                 f"background: {t.button.name()}; border-radius: 6px; "
                                                 "padding: 6px 14px; font-weight: 600; }"
                                                 f"QToolButton:hover {{ background: {t.state['bad'][1].name()}; }}"
                                                 f"QToolButton:focus {{ border-color: {t.text.name()}; }}"
                                                 f"QToolButton:disabled {{ color: {t.muted.name()}; "
                                                 f"border-color: {t.border.name()}; }}")
        if hasattr(self, "options"):
            self.options.retheme()
        if hasattr(self, "empty"):
            self.empty.retheme()
        if hasattr(self, "full_log"):  # the panel's tabs: the open one tinted
            tab = (f"QToolButton {{ border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; }}"
                   f"QToolButton:focus {{ border-color: {t.accent.name()}; }}"
                   f"QToolButton:hover {{ background: {t.chip.name()}; }}"
                   f"QToolButton:checked {{ background: {t.tint.name()}; color: {t.accent_text.name()}; "
                   "font-weight: 600; }")
            for b in (self.pages_toggle, self.log_toggle, self.follow):
                restyle(b, tab)
        for _, card in getattr(self, "items", {}).values():
            if card.cover_img is not None:
                card.set_cover(card.cover_img)


    def changeEvent(self, e):
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "list"):
            self.tint()  # the theme changed (light/dark)
            if hasattr(self, "timer"):  # (built: the cards' colours again)
                self.refresh()
        super().changeEvent(e)

    def tab_toggled(self, which, on):
        if on:
            self.set_panel(which)
        elif self.panel_which == which:
            self.set_panel(None)

    def set_panel(self, which):
        """Open the panel under the list on Pages or Messages, or close it to its bar (None)."""
        if self.panel_which is not None and self.panel.isVisible() and self.panel_user:
            self.panel_h = max(140, self.vsplit.sizes()[1])  # the height the user gave it
        self.panel_which = which
        for b, w in ((self.pages_toggle, "pages"), (self.log_toggle, "messages")):
            b.blockSignals(True)
            b.setChecked(which == w)
            b.blockSignals(False)
        self.panel.setVisible(which is not None)
        self.panel_rule.setVisible(which is not None)
        self.follow.setVisible(which == "pages")
        self.full_log.setVisible(which == "messages")
        if which is not None:
            self.panel.setCurrentWidget(self.pages if which == "pages" else self.log)
        self.fit_panel()
        if which == "messages":
            self.log.moveCursor(QtGui.QTextCursor.MoveOperation.End)
            self.update_full_log()
        elif which == "pages":
            self.refresh_pages()
        self.save()

    def panel_dragged(self, *_):
        if self.panel.isVisible():
            self.panel_user, self.panel_h = True, self.vsplit.sizes()[1]

    def fit_panel(self):
        """The panel's height: the user's, once they have dragged its edge; until then what the chapter list doesn't
        need (at least 240 px, at most 70%)."""
        h = self.bar.sizeHint().height() + 2
        if self.panel_which is None:
            self.bottom.setMaximumHeight(h)
            return
        self.bottom.setMaximumHeight(16777215)
        total = sum(self.vsplit.sizes())
        if total <= 300:  # (before the window is laid out, showEvent does it)
            return
        want = self.panel_h
        if not self.panel_user:
            need = sum(self.list.sizeHintForRow(r) for r in range(self.list.count())) + 12
            want = max(240, min(int(total * 0.7), total - max(need, 150)))
        want = min(want, total - 150)
        if abs(self.vsplit.sizes()[1] - want) > 2:
            self.vsplit.setSizes([total - want, want])

    def showEvent(self, e):
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, self.fit_panel)

    def add_card(self, ch, row=None):
        it = QtWidgets.QListWidgetItem()
        it.setData(Qt.ItemDataRole.UserRole, ch)
        card = Card()
        card.action.connect(lambda k, c=ch: self.on_action(c, k))
        img = self.cover_of(ch)
        if img is not None:
            card.set_cover(img)
        if row is None:
            self.list.addItem(it)
        else:
            self.list.insertItem(row, it)
        self.list.setItemWidget(it, card)
        self.items[id(ch)] = (it, card)
        self.show_card(ch)

    def show_card(self, ch):
        it, card = self.items[id(ch)]
        card.show_chapter(ch, self.detail(ch))
        self.size_card(it, card)

    def size_card(self, it, card):
        w = max(240, self.list.viewport().width())
        h = card.heightForWidth(w)
        it.setSizeHint(QtCore.QSize(w, h if h > 0 else card.sizeHint().height()))

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.Resize and obj is self.list.viewport():
            for it, card in self.items.values():
                self.size_card(it, card)
        return super().eventFilter(obj, ev)

    def detail(self, ch):
        return ch.detail(self.active)

    def refresh(self):
        """Everything but the running chapter's progress, which tick() redraws."""
        for ch in self.chapters:
            self.show_card(ch)
        self.stack.setCurrentIndex(1 if self.chapters else 0)
        self.bottom.setVisible(bool(self.chapters))  # (the empty list gets the whole height)
        self.head.setVisible(bool(self.chapters))
        self.count.setText(str(len(self.chapters)))
        n = {s: sum(c.state == s for c in self.chapters) for s in STATE_TEXT}
        self.summary.setText(" · ".join(f"{k} {w}" for k, w in (
            (n[RUNNING] + n[STOPPING], "translating"), (n[QUEUED], "waiting"), (n[DONE] + n[EXISTS], "done"),
            (n[STOPPED], "stopped"), (n[FAILED], "failed"), (n[REFUSED], "refused")) if k))
        self.fit_panel()
        waiting = sum(c.state == QUEUED for c in self.chapters)
        self.a_start.setEnabled(waiting > 0 and not self.active and not self.quitting)
        self.a_stop.setEnabled(self.current is not None and self.current.state == RUNNING)
        self.a_start.setVisible(self.current is None)  # Translate and Stop share one place
        self.a_stop.setVisible(self.current is not None)
        self.a_clear.setEnabled(any(c.state in (DONE, EXISTS, REFUSED) for c in self.chapters))
        self.selection_changed()
        self.status_line()
        self.show_progress()

    def status_line(self):
        n = {s: sum(c.state == s for c in self.chapters) for s in STATE_TEXT}
        done = n[DONE] + n[EXISTS]
        if self.quitting:
            text = "Stopping the translation, then closing…"
        elif self.current is not None:
            text = f"Translating {self.current.label}" + (f" · {n[QUEUED]} waiting" if n[QUEUED] else "")
        elif n[QUEUED]:
            text = f"{n[QUEUED]} chapter{'s' if n[QUEUED] > 1 else ''} waiting · press Translate"
        elif not self.chapters:
            text = "Add chapters with the buttons above, or drop them in the window"
        else:
            text = "Nothing to translate"
        extra = [f"{done} done"] if done else []
        extra += [f"{n[FAILED]} failed"] if n[FAILED] else []
        extra += [f"{n[STOPPED]} stopped"] if n[STOPPED] else []
        self.statusBar().showMessage(text + (f"  ·  {', '.join(extra)}" if extra and self.chapters else ""))

    def show_progress(self):
        """The running chapter's progress in the window title and on the taskbar entry."""
        ch = self.current
        frac = ch.frac if ch is not None and ch.state == RUNNING and ch.st is not None else None
        title = (f"{int(100 * frac)}% · {ch.label} — s-translator" if frac is not None else
                 f"{ch.label} — s-translator" if ch is not None else "s-translator")
        self.a_prog.setVisible(frac is not None)
        if frac is not None:
            self.prog_name.setText(ch.label)
            self.prog_bar.setValue(int(1000 * min(1.0, frac)))
            self.prog_pct.setText(f"{int(100 * frac)}%")
            self.prog_left.setText(f"· {time_left(ch.left)}" if ch.left is not None else "")
        if (title, frac) == self.shown_progress:
            return
        self.shown_progress = (title, frac)
        self.setWindowTitle(title)
        if not runtime_os.WINDOWS and QtDBus is not None:
            msg = QtDBus.QDBusMessage.createSignal("/s_translator", "com.canonical.Unity.LauncherEntry", "Update")
            msg.setArguments([f"application://{DESKTOP_ID}",
                              {"progress": float(frac or 0.0), "progress-visible": frac is not None}])
            QtDBus.QDBusConnection.sessionBus().send(msg)

    def selection_changed(self):
        sel = self.selected()
        self.options.apply.setEnabled(any(c.state not in (RUNNING, STOPPING) for c in sel))
        ch = sel[0] if len(sel) == 1 else self.current or self.last_run
        if ch is not self.log_of:
            self.log_of = ch
            self.log.setPlainText("\n".join(ch.log) if ch else "")
            self.log.moveCursor(QtGui.QTextCursor.MoveOperation.End)
        if ch is not self.pages_of:
            self.pages_of, self.followed = ch, None
            self.pages.clear()
            self.refresh_pages()
        if self.panel_which != "pages":
            self.panel_title.setText(ch.label if ch else "")
        self.update_full_log()

    def update_full_log(self):
        """Full log is there once the job's console log is; looked for only while Messages shows (finding the job
        folder reads the whole input)."""
        ch = self.log_of
        self.full_log.setEnabled(self.panel_which == "messages" and ch is not None
                                 and self.console_log(ch) is not None)

    def selected(self):
        return [it.data(Qt.ItemDataRole.UserRole) for it in self.list.selectedItems()]

    def select(self, ch):
        self.list.clearSelection()
        self.items[id(ch)][0].setSelected(True)
        self.list.scrollToItem(self.items[id(ch)][0])

    # --- adding chapters
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            self.overlay.setGeometry(self.stack.rect().adjusted(8, 8, -8, -8))
            self.overlay.raise_()
            self.overlay.show()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragLeaveEvent(self, e):
        self.overlay.hide()

    def dropEvent(self, e):
        self.overlay.hide()
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            e.acceptProposedAction()
            self.add_inputs(paths)

    def pick_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add chapters", self.last_dir(),
            "Chapters (*.cbz *.zip *.CBZ *.ZIP " + " ".join(f"*{x}" for x in sorted(cli.IMAGE_EXT))
            + ");;All files (*)")
        if files:
            self.add_inputs(files)

    def pick_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Add a folder of pages", self.last_dir())
        if d:
            self.add_inputs([d])

    def last_dir(self):
        return self.chapters[-1].folder if self.chapters else str(Path.home())

    def add_inputs(self, inputs):
        """Add chapters made of these inputs by cli.scan() (the command's rules); returns how many were added."""
        opts, wrong = self.options.get()
        if wrong:
            self.tell(wrong)
            return 0
        todo, skipped, problems = cli.scan(inputs, False)
        msgs, added = skipped + problems, []
        for label_, paths, stem, folder in todo:
            ch = Chapter(label_, paths, stem, folder, dict(opts))
            other = next((c for c in self.chapters if c.out == ch.out), None)
            if other is not None:
                msgs.append(f"{label_}: already in the list" if other.paths == ch.paths else
                            f"{label_}: would be saved as {tilde(ch.out)}, like {other.label} (choose another output "
                            "folder)")
                continue
            if (why := out_problem(ch, self.chapters)) is not None:
                msgs.append(f"{label_}: {why} (one would be written over: choose another output folder)")
                continue
            if ch.out.exists():
                ch.state = EXISTS
            self.chapters.append(ch)
            self.add_card(ch)
            added.append(ch)
        self.save()
        self.refresh()
        if added:
            self.list.scrollToItem(self.items[id(added[-1])][0])
            if any(c.state == EXISTS for c in added):
                self.statusBar().showMessage("Some chapters are already translated: Translate again makes them again",
                                             8000)
        if msgs:
            self.tell("\n".join(msgs))
        self.next()  # while the list is being worked through, a new chapter joins it
        return len(added)

    def tell(self, msg):
        QtWidgets.QMessageBox.information(self, "s-translator", msg)

    def options_changed(self):
        lost = [] if self.loading else self.follow_settings()
        self.save()
        if lost:
            self.tell("\n".join(map(self.dropped_note, lost)))

    def follow_settings(self, keep_typed=False):
        """The settings go to every chapter not started yet (waiting or already translated before it was added,
        and never run here: launch() logs a start line), so what the panel shows is what they run with; chapters
        that have run keep theirs (their job was made with them), unless Use for the selected chapters gives them
        these. The chapters whose English typed in the page viewer went (another job: give_opts)."""
        opts, wrong = self.options.get()
        kept, lost = [], []
        if not wrong:
            with one_pass():  # (each path resolved once: this runs at each keystroke in the settings)
                for ch in self.chapters:
                    if ch.state not in (QUEUED, EXISTS) or ch.log or ch.opts == {**DEFAULT_OPTS, **opts}:
                        continue
                    if keep_typed and self.viewer is not None and self.viewer.has_drafts(ch):
                        continue  # (it keeps its settings, and next() says why it doesn't start)
                    new = Chapter(ch.label, ch.paths, ch.stem, ch.folder, dict(opts))
                    if out_problem(new, [c for c in self.chapters if c is not ch]) is not None:
                        kept.append(ch.label)  # (it keeps its own, and doesn't start with them: next())
                        continue
                    if self.give_opts(ch, new.opts):
                        lost.append(ch.label)
                    if not ch.force:
                        ch.state = EXISTS if ch.output_ready else QUEUED
                self.refresh()
                if kept:
                    self.statusBar().showMessage(f"{', '.join(kept)}: kept {'its' if len(kept) == 1 else 'their'} "
                                                 "settings (the output would clash with another chapter's)", 8000)
        return lost

    def give_opts(self, ch, opts):
        """The chapter takes these settings; when they give it another job (cli.job_dir: mode, FLUX's steps,
        private), the English typed for the old job in the page viewer goes. True if some did."""
        old_out = ch.out
        lost = False
        if any(ch.opts.get(k) != opts.get(k) for k in ("mode", "flux_steps", "private", "target")):
            if self.viewer is not None:
                self.viewer.capture()  # (the field on show counts too: it is said to be dropped, never silently)
            lost = self.viewer is not None and self.viewer.forget(ch) > 0  # (typed for the old job's translation)
            ch.job, ch.job_future, ch.scan = None, None, None
            ch.kept, ch.frac, ch.counts = 0, 0.0, None
            ch.fixes, ch.learned = 0, 0
        names = ch.opts["names"] != opts["names"]
        ch.opts = opts
        ch.reset_output(old_out)
        if names:  # (the names its job added to this glossary: none known until the job is found)
            ch.recount_learned(unknown=0)
        return lost

    @staticmethod
    def dropped_note(label):
        return (f"{label}: the English typed in the page viewer and not lettered was dropped "
                "(the new options give it another job)")

    def apply_selected(self):
        opts, wrong = self.options.get()
        if wrong:
            self.tell(wrong)
            return
        clash, lost = [], []
        for ch in self.selected():
            if ch.state in (RUNNING, STOPPING):
                continue
            new = Chapter(ch.label, ch.paths, ch.stem, ch.folder, dict(opts))
            if (why := out_problem(new, [c for c in self.chapters if c is not ch])) is not None:
                clash.append(f"{ch.label}: {why} (kept its own settings)")
                continue
            if ch.opts != new.opts and self.give_opts(ch, new.opts):
                lost.append(ch.label)
            if ch.state in (DONE, EXISTS, REFUSED):
                ch.state, ch.force, ch.note = (EXISTS, False, "") if ch.output_ready else (QUEUED, False, "")
        self.save()
        self.refresh()
        if clash or lost:
            self.tell("\n".join(clash + [self.dropped_note(x) for x in lost]))

    # --- the list's work: one command at a time
    def start(self):
        self.follow_settings(keep_typed=True)  # (one that couldn't take the settings may now: a clash resolved since;
        self.active = True                    # but never at the cost of English typed and not lettered)
        self.next()
        self.refresh()

    def next(self):
        if not self.active or self.proc is not None or self.quitting:
            return
        ch = next((c for c in self.chapters if c.state == QUEUED), None)
        if ch is None:
            self.active = False
            self.refresh()
            return
        why = None
        opts, wrong = self.options.get()
        typed = not ch.log and self.viewer is not None and self.viewer.has_drafts(ch)
        if not ch.log and wrong:  # (a chapter not started yet follows the settings: never with the last usable ones)
            why = f"{wrong} Nothing was started: change the settings, then Translate."
        elif not ch.log and ch.opts != {**DEFAULT_OPTS, **opts}:  # (it couldn't take them: follow_settings)
            why = (f"{ch.label} keeps its earlier settings: English typed in its page viewer isn't lettered yet. "
                   "Nothing was started: Letter again, or undo it, then Translate again."
                   if typed else
                   f"{ch.label} couldn't take the current settings: its translation would be written over another "
                   "file. Nothing was started: choose another output folder, or remove one of them.")
        elif (problem := out_problem(ch, self.chapters)) is not None:
            why = f"{ch.label}: {problem}. Nothing was started: remove one of them, or choose another output folder."
        elif not ch.opts["offline"] and not deepseek_key():  # (its pages would all be kept untranslated)
            why = ("DeepSeek has no key, so its translations would fail. Add DEEPSEEK_API_KEY=… to the .env file "
                   "in the repository, or give the chapters Hy-MT2 (offline).")
        if why:
            if typed and ch.state == QUEUED and ch.out.exists():  # (Translate again: back to translated, so the
                ch.state, ch.force = EXISTS, False                  # page viewer can letter or undo what was typed)
            self.active = False
            self.refresh()
            self.tell(why)
            return
        self.launch(ch)

    def launch(self, ch):
        cmd = ch.command(self.jobs)
        ch.begin()
        self.job_of(ch, self.run_pool)
        proc = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        proc.setWorkingDirectory(str(ROOT))
        if runtime_os.WINDOWS:
            from gui_windows import guard_child
            guard_child(proc)
            # A venv's python.exe can be a redirector: the PID Qt sees need not be the CLI's.
            self.stop_id = secrets.token_hex(16)
            env = QtCore.QProcessEnvironment.systemEnvironment()
            env.insert("S_TRANSLATOR_STOP_ID", self.stop_id)
            env.insert("S_TRANSLATOR_PARENT_PID", str(os.getpid()))
            proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self.read_output)
        proc.finished.connect(self.finished)
        proc.errorOccurred.connect(self.proc_error)
        self.current, self.proc, self.buf, self.last_run = ch, proc, b"", ch
        self.selection_changed()
        self.on_line(ch, f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} " + ("translating again" if ch.force else "started"))
        setpriv = None if runtime_os.WINDOWS else shutil.which("setpriv")
        if setpriv:  # the command gets SIGTERM (its clean stop) if this app dies
            proc.start(setpriv, ["--pdeathsig", "TERM", "--", *cmd])
        else:
            proc.start(cmd[0], cmd[1:])
        self.save()
        self.refresh()
        self.list.scrollToItem(self.items[id(ch)][0])

    def read_output(self, final=False):
        if self.proc is None:
            return
        self.buf += bytes(self.proc.readAllStandardOutput())
        *lines, self.buf = self.buf.split(b"\n")
        if final and self.buf:
            lines, self.buf = lines + [self.buf], b""
        for raw in lines:
            self.on_line(self.current, raw.decode(errors="replace").rstrip("\r"))

    def on_line(self, ch, line):
        """One message of the command (cli.py's say() lines; on stderr, a usage error)."""
        ch.heard(line)
        if self.log_of is ch:
            self.log.appendPlainText(line)

    def proc_error(self, err):
        if err == QtCore.QProcess.ProcessError.FailedToStart and self.current is not None:
            self.on_line(self.current, f"the command could not start: {self.proc.errorString()}")
            self.finished(-1, QtCore.QProcess.ExitStatus.CrashExit)

    def finished(self, code, status):
        ch, proc = self.current, self.proc
        if ch is None:
            return
        self.read_output(final=True)
        stopped = ch.state == STOPPING
        ch.ended(code, crashed=status == QtCore.QProcess.ExitStatus.CrashExit, stopped=stopped)
        self.on_line(ch, f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {STATE_TEXT[ch.state].lower()}")
        self.current = self.proc = self.stop_id = None
        proc.deleteLater()
        if ch.state in (DONE, FAILED, REFUSED):
            self.notify(ch)
        if stopped or (status == QtCore.QProcess.ExitStatus.NormalExit and code == dml_runtime.FAILED):
            self.active = False  # Fix the device before starting any later chapter.
        self.save()
        self.refresh()
        if self.quitting:
            self.close()
            return
        self.next()

    def tick(self):
        self.update_covers()
        ch = self.current
        if ch is None:
            return
        # Stop may have been pressed before the CLI created its event. Retry only until signalled.
        if ch.state == STOPPING and self.stop_id and runtime_os.request_stop(self.stop_id):
            self.stop_id = None
        if self.job_of(ch, self.run_pool) is not None:
            st = cli.read_status(ch.job, ch.started - 1)  # this run's status.json, not one an earlier run left
            if st is not None:
                ch.progress(st)
        self.show_card(ch)
        self.show_progress()
        if self.log_of is ch:
            self.update_full_log()

    def stop(self):
        self.active = False
        ch, proc = self.current, self.proc
        if proc is not None and ch.state == RUNNING:
            ch.state = STOPPING
            stop_id = self.stop_id
            if runtime_os.WINDOWS:  # QProcess.terminate() sends WM_CLOSE, which a console process ignores
                if runtime_os.request_stop(stop_id):
                    self.stop_id = None
            else:
                proc.terminate()  # SIGTERM: the command stops the pipeline (its servers and workers go with it)

            def force_stop():
                if self.proc is proc:
                    try:
                        if stop_id:  # kill the CLI tree too, not just the venv redirector
                            runtime_os.terminate_job(stop_id)
                    finally:
                        if self.proc is proc:
                            proc.kill()

            QtCore.QTimer.singleShot(STOP_KILL_S * 1000, force_stop)
        self.refresh()

    # --- a chapter's actions
    def on_action(self, ch, key):
        if ch not in self.chapters:  # (a window of its own, Review names, may outlive the chapter's row)
            return
        if key == "open" and ch.output_ready:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(ch.out)))
        elif key == "folder":
            self.show_in_folder(ch.out if ch.out.exists() else Path(ch.folder))
        elif key in ("again", "resume"):
            if key == "again":
                ch.force = True
            ch.state, ch.note = QUEUED, ""
            self.active = True
            self.save()
            self.refresh()
            self.next()
        elif key == "stop":
            self.stop()
        elif key == "names":
            job = self.job_of(ch)
            if job is None:
                self.statusBar().showMessage("Still looking for this chapter's job folder: try again in a moment",
                                             5000)
                return
            if self.review is None:
                self.review = NamesReview(self)
            self.review.open(ch, job)
        elif key in ("log", "pages"):
            self.select(ch)
            self.set_panel("messages" if key == "log" else "pages")
        elif key == "remove" and ch.state not in (RUNNING, STOPPING):
            self.remove(ch)

    def context_menu(self, pos):
        it = self.list.itemAt(pos)
        if it is None:
            return
        if not it.isSelected():
            self.list.clearSelection()
            it.setSelected(True)
        menu = self.chapter_menu(it.data(Qt.ItemDataRole.UserRole))
        menu.exec(self.list.viewport().mapToGlobal(pos))

    def chapter_menu(self, ch):
        """The right-click menu: the chapter's own actions, then moving, its settings and removing (the last ones
        for every selected chapter)."""
        menu = QtWidgets.QMenu(self)
        there = ch.output_ready
        for k in ("open", "names", "folder", "again", "resume", "stop"):
            if shown(ch, k, there):
                ic, text, _ = ACTIONS[k]
                menu.addAction(icon(ic), "Try again" if k == "resume" and ch.state == FAILED else text,
                               lambda k=k: self.on_action(ch, k))
        menu.addSeparator()
        i = self.chapters.index(ch)
        up = menu.addAction(icon("go-up"), "Move up", lambda: self.move_selected(-1))
        down = menu.addAction(icon("go-down"), "Move down", lambda: self.move_selected(1))
        up.setEnabled(i > 0)
        down.setEnabled(i < len(self.chapters) - 1)
        menu.addAction(icon("view-preview"), "Pages", lambda: self.on_action(ch, "pages"))
        menu.addAction(icon("format-justify-left"), "Messages", lambda: self.on_action(ch, "log"))
        sel = self.selected()
        n = len(sel)
        use = menu.addAction(icon("dialog-ok-apply"), "Use the settings on the left", self.apply_selected)
        use.setEnabled(any(c.state not in (RUNNING, STOPPING) for c in sel))
        menu.addSeparator()
        rm = menu.addAction(icon("window-close"), f"Remove {n} chapters" if n > 1 else "Remove", self.remove_selected)
        rm.setEnabled(any(c.state not in (RUNNING, STOPPING) for c in sel))
        return menu

    def show_in_folder(self, path):
        """Select the file in Explorer or the desktop file manager; fall back to opening its folder."""
        if runtime_os.WINDOWS:
            from gui_windows import reveal
            if not (path.is_file() and reveal(path)):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.parent if path.is_file() else path)))
            return
        url = QtCore.QUrl.fromLocalFile(str(path)).toString()
        ok = shutil.which("dbus-send") and QtCore.QProcess.startDetached("dbus-send", [
            "--session", "--type=method_call", "--dest=org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
            "org.freedesktop.FileManager1.ShowItems", f"array:string:{url}", "string:"])
        ok = ok[0] if isinstance(ok, tuple) else ok  # PySide6 returns (ok, pid)
        if not ok:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.parent if path.is_file() else path)))

    def open_selected(self):
        for ch in self.selected():
            if ch.state in (DONE, EXISTS):
                self.on_action(ch, "open")

    def remove_selected(self):
        for ch in self.selected():
            if ch.state not in (RUNNING, STOPPING):
                self.remove(ch)

    def move_selected(self, delta):
        """Move the selected chapters up or down the list (the order they are translated in)."""
        sel = self.selected()
        if not sel:
            return
        order = sorted(sel, key=self.chapters.index, reverse=delta > 0)
        for ch in order:
            i = self.chapters.index(ch)
            j = i + delta
            if 0 <= j < len(self.chapters) and self.chapters[j] not in sel:
                self.chapters[i], self.chapters[j] = self.chapters[j], self.chapters[i]
        self.rebuild(sel)
        self.save()

    def rebuild(self, selected=()):
        """The cards again, in the list's order (a moved item would lose its card)."""
        self.list.blockSignals(True)
        self.list.clear()
        self.items = {}
        for ch in self.chapters:
            self.add_card(ch)
        for ch in selected:
            self.items[id(ch)][0].setSelected(True)
        self.list.blockSignals(False)
        if selected:
            self.list.scrollToItem(self.items[id(selected[0])][0])
        self.refresh()

    def remove(self, ch):
        it, _ = self.items.pop(id(ch))
        self.list.takeItem(self.list.row(it))
        self.chapters.remove(ch)
        if self.log_of is ch:
            self.log_of = None
        if self.last_run is ch:
            self.last_run = None
        if self.viewer is not None:
            self.viewer.forget(ch)  # (what was typed on its pages goes with it)
            if self.viewer.ch is ch:
                self.viewer.refresh()  # (hides it)
        if self.review is not None and self.review.ch is ch:
            self.review.close()
        self.save()
        self.refresh()

    def remove_finished(self):
        for ch in [c for c in self.chapters if c.state in (DONE, EXISTS, REFUSED)]:
            self.remove(ch)

    def job_of(self, ch, pool=None):
        """The chapter's job folder (cli.job_dir: from a checksum of the input, computed off the window's thread),
        or None while it is being computed, or when the input can't be read (tried again after JOB_RETRY_S)."""
        if ch.job is None:
            if ch.job_future is None:
                ch.job_future = (pool or self.pool).submit(cli.job_dir, self.jobs, ch.label,
                                                           [Path(p) for p in ch.paths],
                                                           cli.job_mode(ch.opts["mode"], ch.opts["flux_steps"],
                                                                        ch.opts.get("target", "en")),
                                                           ch.opts["private"])
            elif ch.job_future.done():
                if ch.job_future.exception() is None:
                    ch.job, ch.job_failed = ch.job_future.result(), 0.0
                    ch.scan = None  # (a scan made before held the input's pages: the job's are there now)
                    if ch.state in (DONE, EXISTS):  # the fixes there now (a job deleted, another mode's job)
                        n = edits.count(ch.job) if (ch.job / "job.json").exists() else 0
                        if ch.recount_learned() or n != ch.fixes:  # (and the names its runs added)
                            ch.fixes = n
                            self.save()
                elif not ch.job_failed:
                    ch.job_failed = time.time()
                elif time.time() - ch.job_failed > JOB_RETRY_S:  # the drive may be mounted, the copy finished
                    ch.job_future, ch.job_failed = None, 0.0
        return ch.job

    def cover_of(self, ch):
        """The chapter's first page for its row (made off the window's thread), or None until it is there."""
        key = tuple(ch.paths)
        c = self.covers.get(key)
        if c is None:
            try:
                self.covers[key] = self.cover_pool.submit(first_page, ch.paths)
            except RuntimeError:  # (closing: the pool is shut down)
                pass
            return None
        if isinstance(c, concurrent.futures.Future):
            if not c.done():
                return None
            c = self.covers[key] = c.result() if c.exception() is None else QtGui.QImage()
        return c

    def update_covers(self):
        for ch in self.chapters:
            it = self.items.get(id(ch))
            if it is not None and it[1].cover_img is None and (img := self.cover_of(ch)) is not None:
                it[1].set_cover(img)

    def console_log(self, ch):
        job = self.job_of(ch)
        f = job.parent / f"{job.name}.console.log" if job is not None else None
        return f if f is not None and f.exists() else None

    # --- the pages
    def scan_pages(self, ch, max_age=0.5):
        """The chapter's pages (Page): from its job folder while there is one, else from its input and .en.cbz
        (looked at again every 10 s, or when the .en.cbz changes). Scans are kept for max_age seconds."""
        now = time.time()
        t, pages = ch.scan or (0, None)
        if pages is not None and now - t < max_age:
            return pages
        job = self.job_of(ch)
        running = ch is self.current and ch.state in (RUNNING, STOPPING)
        pages = carry(pages, job_pages(job, running)) if job is not None else None
        if pages is None:
            key = (tuple(ch.paths), str(ch.out), stamp(ch.out))
            t_in, k_in, pages = ch.inputs_seen or (0, None, None)
            if pages is None or k_in != key or now - t_in > 10:
                pages = input_pages(ch.paths, ch.out, ch.opts["target"])
                ch.inputs_seen = (now, key, pages)
        ch.scan = (now, pages)
        return pages

    def refresh_pages(self):
        """The Pages panel and the page viewer, once a second while either shows."""
        if self.panel_which == "pages":
            ch = self.pages_of
            self.pages.empty_text = "Select a chapter to see its pages" if ch is None else "No pages found"
            pages = self.scan_pages(ch) if ch is not None else []
            self.follow.setEnabled(ch is not None and ch is self.current)
            n = {k: sum(pg.newest == k for pg in pages) for k in STAGES}
            self.panel_title.setText(" · ".join([ch.label, f"{len(pages)} pages"] + [
                f"{n[k]} {k}" for k in ("translated", "erased") if n[k] and n[k] < len(pages)] + (
                ["all translated"] if pages and n["translated"] == len(pages) else [])) if ch is not None else "")
            work = self.pages.set_pages(pages, private=ch.opts["private"] if ch else True,
                                        finished=ch is not None and ch.state in (DONE, EXISTS))
            if work is not None and work != self.followed and self.follow.isChecked():
                self.pages.scrollToItem(self.pages.item(work))
            self.followed = work
        else:
            self.pages.collect()
            if self.panel_which == "messages" and not self.full_log.isEnabled():
                self.update_full_log()
        if self.viewer is not None and self.viewer.isVisible():
            self.viewer.refresh()

    def open_viewer(self, row):
        if self.pages_of is None:
            return
        if self.viewer is None:
            self.viewer = Viewer(self)
        self.viewer.open(self.pages_of, row)

    def fixes_changed(self, ch, n):
        ch.fixes = n
        self.save()
        self.refresh()

    def follow_viewer(self, row):
        """The viewer moved to another page: select it in the panel too."""
        if self.viewer is not None and self.viewer.ch is self.pages_of and 0 <= row < self.pages.count():
            self.pages.setCurrentRow(row)

    def open_full_log(self):
        ch = self.log_of
        f = self.console_log(ch) if ch else None
        if f:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(f)))

    def notify(self, ch):
        """A desktop notification when a chapter ends, unless this window is the one being looked at."""
        if QtWidgets.QApplication.activeWindow() is not None:
            return
        title = {DONE: "Chapter translated", FAILED: "Translation failed", REFUSED: "Chapter refused"}[ch.state]
        body = ("A chapter" if ch.opts["private"] else ch.label) + (f": {ch.note}" if ch.state == DONE else "")
        if runtime_os.WINDOWS:
            tray = QtWidgets.QSystemTrayIcon
            if not tray.isSystemTrayAvailable() or not tray.supportsMessages():
                QtWidgets.QApplication.alert(self)
                return
            if self.tray is None:
                self.tray = tray(self.windowIcon(), self)
                self.tray.setToolTip("s-translator")
                self.tray.messageClicked.connect(self.bring_forward)
                self.tray.activated.connect(lambda _: self.bring_forward())
                self.tray.show()
            self.tray.showMessage(title, body)
        elif shutil.which("notify-send"):
            QtCore.QProcess.startDetached("notify-send", ["-a", "s-translator", "-i", str(ICON), title, body])

    # --- one window per list: a second launch hands its chapters over
    def serve(self, name):
        self.server = QtNetwork.QLocalServer(self)
        if runtime_os.WINDOWS:
            self.server.setSocketOptions(QtNetwork.QLocalServer.SocketOption.UserAccessOption)
        else:
            QtNetwork.QLocalServer.removeServer(name)  # a socket left by a crash
        self.server.newConnection.connect(self.handed_over)
        if not self.server.listen(name):
            self.statusBar().showMessage(f"Other launches cannot hand over chapters: {self.server.errorString()}",
                                         15000)

    def handed_over(self):
        """A second launch's chapters: it writes a JSON list of paths and disconnects at once, so each connection is
        read whole here, without Python slots on the socket (two segfaults in tests were traced to its readyRead
        reaching a Python slot)."""
        inputs = []
        while (sock := self.server.nextPendingConnection()) is not None:
            data, deadline = bytearray(), time.time() + 2  # (a client that doesn't hang up costs 2 s at most)
            while time.time() < deadline:
                data += bytes(sock.readAll())
                if sock.state() == QtNetwork.QLocalSocket.LocalSocketState.UnconnectedState:
                    break
                sock.waitForReadyRead(100)
            data += bytes(sock.readAll())
            sock.abort()
            sock.deleteLater()
            try:
                got = json.loads(bytes(data) or b"[]")
            except ValueError:
                got = []
            if isinstance(got, list) and all(isinstance(x, str) for x in got):
                inputs += got
        self.bring_forward()
        if inputs:
            self.add_inputs(inputs)

    def bring_forward(self):
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.raise_()
        self.activateWindow()

    # --- kept between sessions
    def load(self):
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        self.loading = True  # setting the widgets would save a list without its chapters
        self.options.set(data.get("options", DEFAULT_OPTS))
        self.panel_h = int(data.get("panel_h", self.panel_h))
        self.panel_user = bool(data.get("panel_user", False))
        self.set_panel(data.get("panel", "messages" if data.get("messages") else "pages"))
        self.loading = False
        for d in data.get("chapters", []):
            try:
                ch = Chapter.from_json(d)
            except (TypeError, KeyError):
                continue
            if ch.state in (RUNNING, STOPPING):  # the app closed (or crashed) while it was being translated
                ch.state, ch.note = STOPPED, "Stopped when the app closed. Resume continues where it stopped."
            self.chapters.append(ch)
            self.add_card(ch)
        if "size" in data:
            self.resize(*data["size"])
        self.follow_settings()  # (a list saved before chapters followed the settings)
        self.save()

    def save(self):
        if self.loading:
            return
        data = {"options": self.options.raw(), "chapters": [c.to_json() for c in self.chapters],
                "panel": self.panel_which, "size": [self.width(), self.height()],
                "panel_h": max(140, self.vsplit.sizes()[1]) if self.panel.isVisible() else self.panel_h,
                "panel_user": self.panel_user}
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(self.state_file.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            runtime_os.replace(tmp, self.state_file)
        except OSError as e:
            self.statusBar().showMessage(f"The list couldn't be saved: {e}")

    def closeEvent(self, e):
        if self.viewer is not None and not self.viewer.confirm_discard():  # (hidden too: drafts of other chapters)
            e.ignore()  # (English typed in the page viewer, not lettered yet: the owner keeps editing)
            return
        if self.proc is not None:
            if not self.quitting:
                box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Question, "s-translator",
                                            "A chapter is being translated. Stop it and quit?", parent=self)
                box.setInformativeText("Resume continues where it stopped the next time.")
                stop = box.addButton("Stop and quit", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
                box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
                box.exec()
                if box.clickedButton() is not stop:
                    e.ignore()
                    return
                self.quitting = True
                self.stop()
            e.ignore()  # closed by finished() once the command has stopped
            return
        self.timer.stop()
        if self.tray is not None:
            self.tray.hide()
        if getattr(self, "server", None) is not None:
            self.server.close()  # a second launch from now on starts its own window instead of handing over to this
        self.current = None
        self.show_progress()  # the taskbar entry's bar goes
        self.save()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.run_pool.shutdown(wait=False, cancel_futures=True)
        self.pages.pool.shutdown(wait=False, cancel_futures=True)
        self.cover_pool.shutdown(wait=False, cancel_futures=True)
        if self.viewer is not None:
            self.viewer.close()
        e.accept()
