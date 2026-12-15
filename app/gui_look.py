"""The desktop app's look, made from the palette so it follows the desktop's light or dark theme: the colours
(Tones), the window's style sheet (Tones.css), the line icons (GLYPHS, Glyph, icon) and the small widgets the rest
is built from (labels, Tile, Segmented)."""
from pathlib import Path

from gui_qt import Qt, QtCore, QtGui, QtSvg, QtWidgets

ICONS_DIR = Path(__file__).resolve().parent / "icons"
ICON = ICONS_DIR / "s-translator.svg"
GREEN, RED, ORANGE = "#27ae60", "#da4453", "#f67400"  # Breeze's positive, negative and neutral


def _linear(v):
    v /= 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def luminance(c):
    return 0.2126 * _linear(c.red()) + 0.7152 * _linear(c.green()) + 0.0722 * _linear(c.blue())


def contrast(a, b):
    """The WCAG contrast ratio of two colours (text needs 4.5)."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def mix(a, b, t):
    """Colour a moved toward b by t (0 to 1)."""
    a, b = QtGui.QColor(a), QtGui.QColor(b)
    return QtGui.QColor(*(round(x + (y - x) * t) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3])))


def readable(c, bg, ratio=4.5):
    """c, darkened on a light background or lightened on a dark one, just enough for text in it to read on bg."""
    to = QtGui.QColor(0, 0, 0) if luminance(bg) > 0.2 else QtGui.QColor(255, 255, 255)
    for i in range(41):
        x = mix(c, to, i / 40)
        if contrast(x, bg) >= ratio:
            return x
    return to


class Tones:
    """The app's own colours, made from the palette so they follow the desktop (light or dark): Breeze's bright
    state colours for dots, bars and outlines, and shades of them that read as text on their background (4.5:1;
    in a light theme the bright ones don't)."""
    def __init__(self, pal):
        R = QtGui.QPalette.ColorRole
        self.base, self.window, self.text = pal.color(R.Base), pal.color(R.Window), pal.color(R.Text)
        self.dark = luminance(self.window) < 0.2
        hl = self.accent = pal.color(R.Highlight)
        self.muted = readable(pal.color(R.PlaceholderText), self.base)
        self.rule = mix(self.text, self.base, 0.85)  # lines between things
        self.border = mix(self.text, self.base, 0.7)  # the edge of a control
        self.chip = mix(self.text, self.base, 0.88)
        self.chip_text = readable(mix(self.text, self.base, 0.15), self.chip)
        self.tint = mix(hl, self.base, 0.8)
        self.accent_text = readable(hl, self.tint)
        self.track = mix(hl, self.base, 0.72)
        self.frozen, self.frozen_track = mix(self.text, self.base, 0.55), mix(self.text, self.base, 0.85)
        ink = QtGui.QColor("#0b1a22")  # filled buttons: the highlight with dark text where that reads (dark themes)
        if self.dark and contrast(hl, ink) >= 4.5:
            self.fill, self.on_fill = hl, ink
        else:  # else a deeper shade of it with white text
            self.fill, self.on_fill = readable(hl, QtGui.QColor("white")), QtGui.QColor("white")
        self.state = {}  # kind: (dot, background, text)
        for kind, c in (("good", GREEN), ("bad", RED), ("warn", ORANGE)):
            bg = mix(c, self.base, 0.84)
            self.state[kind] = (QtGui.QColor(c), bg, readable(QtGui.QColor(c), bg))
        self.state["idle"] = (self.muted, self.chip, readable(self.muted, self.chip))
        self.state["run"] = (hl, self.tint, self.accent_text)
        self.backdrop = mix(self.base, QtGui.QColor("black"), 0.4) if self.dark else QtGui.QColor("#2b2f33")
        self.button = pal.color(R.Button)
        self.hover, self.down = mix(self.button, self.text, 0.08), mix(self.button, self.text, 0.15)
        self.bar = mix(self.window, self.text, 0.03)  # the toolbar and the status bar

    def css(self):
        """The window's style sheet: buttons, fields, check boxes, scroll bars, the toolbar and the cards in these
        colours (Fusion's own controls look dated beside the rest). Named widgets: #btn a bordered button with text,
        #iconbtn a bordered icon button, #ghost a borderless one, #link a button that reads as a link."""
        n = {k: v.name() for k, v in vars(self).items() if isinstance(v, QtGui.QColor)}
        check = ICONS_DIR / ("check-ink.svg" if self.on_fill.lightness() < 128 else "check-white.svg")
        return f"""
QPushButton {{ background: {n['button']}; color: {n['text']}; border: 1px solid {n['border']}; border-radius: 6px;
    padding: 6px 14px; }}
QPushButton:hover {{ background: {n['hover']}; }}
QPushButton:pressed {{ background: {n['down']}; }}
QPushButton:focus {{ border-color: {n['accent']}; }}
QPushButton:disabled {{ color: {n['muted']}; background: {n['window']}; border-color: {n['rule']}; }}
QToolButton#btn, QToolButton#iconbtn, QToolBar QToolButton {{ background: {n['button']}; color: {n['text']};
    border: 1px solid {n['border']}; border-radius: 6px; padding: 5px 12px; }}
QToolButton#iconbtn {{ padding: 6px; }}
QToolButton#btn:hover, QToolButton#iconbtn:hover, QToolBar QToolButton:hover {{ background: {n['hover']}; }}
QToolButton#btn:pressed, QToolButton#iconbtn:pressed, QToolBar QToolButton:pressed {{ background: {n['down']}; }}
QToolButton#btn:checked {{ background: {n['chip']}; border-color: {n['muted']}; }}
QToolButton#btn:disabled, QToolButton#iconbtn:disabled, QToolBar QToolButton:disabled {{ color: {n['muted']};
    border-color: {n['rule']}; }}
QToolButton#btn:focus, QToolButton#iconbtn:focus, QToolBar QToolButton:focus, QToolButton#ghost:focus,
    QToolButton#link:focus {{ border-color: {n['accent']}; }}
QToolButton#ghost {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 6px;
    color: {n['muted']}; }}
QToolButton#ghost:hover {{ background: {n['chip']}; }}
QToolButton#link {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 8px;
    color: {n['accent_text']}; font-weight: 600; }}
QToolButton#link:hover {{ background: {n['chip']}; }}
QToolButton#link:disabled {{ color: {n['muted']}; }}
QLineEdit, QPlainTextEdit {{ background: {n['base']}; color: {n['text']}; border: 1px solid {n['border']};
    border-radius: 6px; padding: 4px 8px; selection-background-color: {n['accent']}; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {n['accent']}; }}
QLineEdit:disabled {{ color: {n['muted']}; background: {n['window']}; border-color: {n['rule']}; }}
QCheckBox, QRadioButton {{ spacing: 8px; border: 1px solid transparent; border-radius: 5px; padding: 1px 4px 1px 2px; }}
QCheckBox:focus {{ border-color: {n['accent']}; }}  /* (radio buttons: none, the owner's choice) */
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; background: {n['base']};
    border: 1px solid {n['border']}; }}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {n['accent']}; }}
QCheckBox::indicator:checked {{ background: {n['fill']}; border-color: {n['fill']}; image: url("{check.as_posix()}"); }}
QRadioButton::indicator:checked {{ border-color: {n['fill']}; background: qradialgradient(cx: 0.5, cy: 0.5,
    radius: 0.5, fx: 0.5, fy: 0.5, stop: 0 {n['on_fill']}, stop: 0.32 {n['on_fill']}, stop: 0.42 {n['fill']},
    stop: 1 {n['fill']}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ background: {n['window']};
    border-color: {n['rule']}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {n['muted']}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {n['border']}; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 32px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; }}
QScrollBar::handle:hover {{ background: {n['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QAbstractScrollArea::corner {{ background: transparent; border: 0; }}
QProgressBar {{ background: {n['track']}; border: 0; border-radius: 3px; }}
QProgressBar::chunk {{ background: {n['accent']}; border-radius: 3px; }}
QToolBar {{ background: {n['bar']}; border: 0; border-bottom: 1px solid {n['rule']}; padding: 7px 12px; spacing: 6px; }}
QToolBar::separator {{ background: {n['rule']}; width: 1px; margin: 4px 8px; }}
QFrame#bar {{ background: {n['bar']}; border: 0; border-bottom: 1px solid {n['rule']}; }}
QStatusBar {{ background: {n['bar']}; border-top: 1px solid {n['rule']}; color: {n['muted']}; }}
QStatusBar::item {{ border: 0; }}
QScrollArea#side {{ background: transparent; border: 0; }}
QSplitter#hsplit::handle {{ background: {n['rule']}; }}
QSplitter#vsplit::handle {{ background: transparent; }}
QListWidget#chapters {{ background: {n['base']}; border: 1px solid {n['rule']}; border-radius: 10px; padding: 2px; }}
QFrame#panelcard {{ background: {n['base']}; border: 1px solid {n['rule']}; border-radius: 10px; }}
QListWidget#pages {{ background: transparent; border: 0; }}
QPlainTextEdit#log {{ background: transparent; border: 0; border-radius: 0; padding: 4px 8px; }}
QFrame#rule {{ background: {n['rule']}; border: 0; }}
QLabel#count {{ background: {n['chip']}; color: {n['chip_text']}; border-radius: 9px; padding: 1px 8px;
    font-weight: 600; }}
"""

    def filled(self, widget="QPushButton"):
        """The style sheet of a filled (main) button."""
        f, on = self.fill, self.on_fill
        hover, down = mix(f, QtGui.QColor("white"), 0.12), mix(f, QtGui.QColor("black"), 0.12)
        return (f"{widget} {{ background: {f.name()}; color: {on.name()}; border: 1px solid {f.name()}; "
                f"border-radius: 6px; padding: 6px 14px; font-weight: 600; }}"
                f"{widget}:hover {{ background: {hover.name()}; border-color: {hover.name()}; }}"
                f"{widget}:pressed, {widget}:checked {{ background: {down.name()}; border-color: {down.name()}; }}"
                f"{widget}:focus {{ border-color: {self.text.name()}; }}"
                f"{widget}:disabled {{ background: {self.chip.name()}; color: {self.muted.name()}; "
                f"border-color: {self.chip.name()}; }}")


_TONES = [None, None]


def tones():
    """The Tones of the application's palette as it is now."""
    pal = QtWidgets.QApplication.palette()
    if _TONES[0] != pal.cacheKey():
        _TONES[:] = [pal.cacheKey(), Tones(pal)]
    return _TONES[1]


def restyle(w, css):
    """Set a widget's style sheet only when it changes (setting one restyles the widget)."""
    if w.styleSheet() != css:
        w.setStyleSheet(css)


def label(text="", size=1.0, bold=False, muted=False, wrap=False):
    lab = QtWidgets.QLabel(text)
    lab.setTextFormat(Qt.TextFormat.PlainText)
    lab.setWordWrap(wrap)
    f = lab.font()
    if size != 1.0:
        f.setPointSizeF(f.pointSizeF() * size)
    f.setBold(bold)
    lab.setFont(f)
    if muted:
        lab.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
    return lab


# the app's line icons (24x24 SVG paths, drawn with a 2 px round stroke; True: filled), so every button has one
# of the same kind: the icon themes mix coloured icons with line ones, and Qt from PyPI may find none at all
GLYPHS = {
    "file": ("M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5", False),
    "file-add": ("M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5M12 11v7M8.5 14.5h7", False),
    "folder": ("M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z", False),
    "folder-add": ("M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2zM12 10.5v5M9.5 13h5",
                   False),
    "open": ("M4 5.5A1.5 1.5 0 0 1 5.5 4H11v16H5.5A1.5 1.5 0 0 1 4 18.5zM20 5.5A1.5 1.5 0 0 0 18.5 4H13v16h5.5a1.5 "
             "1.5 0 0 0 1.5-1.5z", False),
    "play": ("M7.5 5v14l11-7z", True),
    "stop": ("M7 6h10a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z", True),
    "again": ("M20 11a8 8 0 1 0-2.3 5.7M20 4.5V11h-6.5", False),
    "x": ("M6 6l12 12M18 6L6 18", False),
    "check": ("M5 12.5l4.5 4.5L19 7.5", False),
    "clear": ("M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13", False),
    "messages": ("M5 7h14M5 12h14M5 17h9", False),
    "log": ("M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5M9 13h6M9 17h4", False),
    "pages": ("M5 4h5a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM14 4h5a1 1 0 0 1 1 1v8a1 1 0 0 "
              "1-1 1h-5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM4 18h16M4 21h10", False),
    "follow": ("M12 3v3M12 18v3M3 12h3M18 12h3M12 7.5a4.5 4.5 0 1 1 0 9a4.5 4.5 0 1 1 0-9z", False),
    "up": ("M6 15l6-6 6 6", False),
    "down": ("M6 9l6 6 6-6", False),
    "left": ("M15 6l-6 6 6 6", False),
    "right": ("M9 6l6 6-6 6", False),
    "edit": ("M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4", False),
    "side": ("M5 5h5a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM14 5h5a1 1 0 0 1 1 1v12a1 1 0 "
             "0 1-1 1h-5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z", False),
    "fit": ("M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", False),
    "undo": ("M9 14L4 9l5-5M4 9h10.5a5.5 5.5 0 0 1 0 11H11", False),
}
# the theme icon names the app used, and the line icon each one is now
THEME_GLYPH = {"document-open": "file", "folder-open": "folder", "media-playback-start": "play",
               "media-playback-stop": "stop", "edit-clear-list": "clear", "view-refresh": "again",
               "format-justify-left": "messages", "window-close": "x", "go-previous": "left", "go-next": "right",
               "go-up": "up", "go-down": "down", "document-edit": "edit", "view-split-left-right": "side",
               "zoom-fit-best": "fit", "view-preview": "pages", "go-jump": "follow", "text-x-generic": "log",
               "dialog-ok-apply": "check", "edit-undo": "undo"}


if QtSvg is not None:
    class Glyph(QtGui.QIconEngine):
        """A line icon in the palette's colours, looked up as it is drawn (so it follows the theme): the text
        colour, muted when disabled, the highlight's text shade when checked."""
        def __init__(self, name):
            super().__init__()
            self.name, self.cache = name, {}

        def clone(self):
            return Glyph(self.name)

        def render(self, w, h, mode, state):
            t = tones()
            c = (t.muted if mode == QtGui.QIcon.Mode.Disabled else
                 t.accent_text if state == QtGui.QIcon.State.On else t.text).name()
            key = (w, h, c)
            if key not in self.cache:
                d, filled = GLYPHS[self.name]
                svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{c if filled else "none"}" '
                       f'stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                       f'<path d="{d}"/></svg>')
                img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
                img.fill(Qt.GlobalColor.transparent)
                side = min(w, h)
                p = QtGui.QPainter(img)
                QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode())).render(
                    p, QtCore.QRectF((w - side) / 2, (h - side) / 2, side, side))
                p.end()
                if len(self.cache) > 64:
                    self.cache.clear()
                self.cache[key] = img
            return self.cache[key]

        def pixmap(self, size, mode, state):
            return QtGui.QPixmap.fromImage(self.render(size.width(), size.height(), mode, state))

        def scaledPixmap(self, size, mode, state, scale):
            pm = QtGui.QPixmap.fromImage(self.render(round(size.width() * scale), round(size.height() * scale),
                                                     mode, state))
            pm.setDevicePixelRatio(scale)
            return pm

        def paint(self, painter, rect, mode, state):
            dpr = painter.device().devicePixelRatioF() if painter.device() is not None else 1.0
            img = self.render(round(rect.width() * dpr), round(rect.height() * dpr), mode, state)
            painter.drawImage(QtCore.QRectF(rect), img)


def icon(name):
    """The app's line icon for this name (or a theme icon's name), else the theme's icon."""
    glyph = THEME_GLYPH.get(name, name)
    if QtSvg is not None and glyph in GLYPHS:
        return QtGui.QIcon(Glyph(glyph))
    return QtGui.QIcon.fromTheme(name)


def hint(text):
    """A muted one-liner under a setting, indented like the setting's own text."""
    lab = label(text, size=0.9, muted=True, wrap=True)
    lab.setContentsMargins(27, 0, 0, 2)  # (under the text of a check box: Tones.css)
    return lab


def warning(text=""):
    lab = label(text, size=0.9, wrap=True)
    lab.setStyleSheet(f"color: {RED};")
    lab.hide()
    return lab


def section(text):
    """A settings section's heading: small capitals, muted."""
    lab = label(text, size=0.82, bold=True, muted=True)
    f = lab.font()
    f.setCapitalization(QtGui.QFont.Capitalization.AllUppercase)
    f.setLetterSpacing(QtGui.QFont.SpacingType.PercentageSpacing, 106)
    lab.setFont(f)
    lab.setContentsMargins(0, 7, 0, 1)
    return lab


class Tile(QtWidgets.QFrame):
    """A choice as a card: its radio button and what it means; a click anywhere on it chooses it."""
    def __init__(self, radio, *lines):
        super().__init__()
        self.radio = radio
        self.setObjectName("tile")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        v = QtWidgets.QVBoxLayout(self)
        v.setSpacing(1)
        f = radio.font()
        f.setBold(True)
        radio.setFont(f)
        v.addWidget(radio)
        v.addSpacing(2)
        for text in lines:
            v.addWidget(label(text, size=0.88, muted=True, wrap=True))
        radio.toggled.connect(self.restyle)
        self.restyle()

    def mousePressEvent(self, e):
        self.radio.setChecked(True)
        self.radio.setFocus()

    def restyle(self):
        t, on = tones(), self.radio.isChecked()
        self.layout().setContentsMargins(*((9, 8, 9, 9) if on else (10, 9, 10, 10)))  # (the same size either way)
        # (not chosen: on the window's colour, where the radio button's circle shows)
        restyle(self, f"#tile {{ border: {2 if on else 1}px solid {(t.accent if on else t.border).name()}; "
                      f"border-radius: 6px; background: {t.tint.name() if on else 'transparent'}; }}")


class Segmented(QtWidgets.QFrame):
    """Buttons side by side in one frame, the chosen one tinted (exclusive: one of them is always chosen)."""
    def __init__(self, buttons, exclusive=True):
        super().__init__()
        self.setObjectName("seg")
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(3, 3, 3, 3)
        h.setSpacing(3)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(exclusive)
        for b in buttons:
            b.setCheckable(True)
            b.setAutoRaise(False)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            h.addWidget(b)
            self.group.addButton(b)
        self.restyle()

    def restyle(self):
        t = tones()
        restyle(self, f"#seg {{ border: 1px solid {t.border.name()}; border-radius: 6px; background: {t.base.name()}; }}"
                      f"#seg QToolButton {{ border: 1px solid transparent; border-radius: 4px; padding: 4px 10px; "
                      f"color: {t.text.name()}; "
                      "background: transparent; }"
                      f"#seg QToolButton:hover {{ background: {t.chip.name()}; }}"
                      f"#seg QToolButton:focus {{ border-color: {t.accent.name()}; }}"
                      f"#seg QToolButton:checked {{ background: {t.tint.name()}; color: {t.accent_text.name()}; "
                      "font-weight: 600; }"
                      f"#seg QToolButton:disabled {{ color: {t.muted.name()}; }}"
                      f"#seg QToolButton:checked:disabled {{ background: {t.chip.name()}; }}")
