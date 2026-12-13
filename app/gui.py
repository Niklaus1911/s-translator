"""s-translator's desktop app: drop chapters in, choose fast or quality mode, follow each chapter's progress, stop
and resume, open the translations.

A front end over the s-translator command (cli.py): every chapter runs as one cli.py process, one at a time from
the app's list, so job folders, resuming, reusing a finished job (Translate again), the GPU lock and the clean-up
of old jobs are the command's. The progress comes from the job's status.json (cli.Pace: the share done and the time
left), the command's messages over its output. Stop = SIGTERM to the command (its clean stop, as Ctrl-C), Resume =
the same command again. The list and the settings are kept in ~/s-translator-jobs/gui.json: after a crash or a
reboot, unfinished chapters come back stopped, with Resume; nothing starts on its own. One window per list: a
second launch hands its chapters to the open window. The running chapter's progress also shows in the window
title and on the taskbar entry (the LauncherEntry D-Bus signal Plasma's task manager reads).

Runs in app/.venv on PyQt6 from PyPI (its own Qt, so nothing from the distro: the Fusion style in the desktop's
colours, the desktop's file dialogs through the XDG portal), or on PySide6 or a distro's PyQt6
(S_TRANSLATOR_GUI_PYTHON); it needs nothing else outside the standard library. The pipeline runs in app/.venv, as
with the command.

This file is what the s-translator-gui launcher runs. The app's parts: gui_qt (the Qt binding), gui_look (colours,
style sheet, icons), gui_jobs (the chapters and their pages as the job folder has them, from chapters.py, which the
web app shares; the pages as images), gui_panels (the chapter rows, the settings, the Pages panel), gui_viewer (the
page viewer and Edit text) and gui_window (the main window).

usage: s-translator-gui [INPUT ...]        INPUT: chapters to add to the list (CBZ/ZIP, folders of pages, images)
       s-translator-gui --install-menu     add s-translator to the desktop's application menu
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import gui_jobs  # noqa: E402
import gui_look  # noqa: E402
import gui_panels  # noqa: E402
import gui_qt  # noqa: E402
import gui_viewer  # noqa: E402
import gui_window  # noqa: E402
from gui_jobs import tilde  # noqa: E402
from gui_look import ICON  # noqa: E402
from gui_qt import QtCore, QtGui, QtNetwork, QtWidgets  # noqa: E402
from gui_window import DESKTOP_ID, Main  # noqa: E402

HOME = Path.home() / "s-translator-jobs"
LAUNCHER = ROOT.parent / "s-translator-gui"
ERRORS_LOG = HOME / "gui-errors.log"


def install_error_hook(log=ERRORS_LOG, window=lambda: None):
    """PyQt aborts the whole app on an exception a slot doesn't catch (and a chapter being translated stops with it).
    Instead: the traceback goes to stderr and to `log`, the window's status bar says so, and the app goes on."""
    import traceback

    def hook(kind, exc, tb):
        text = "".join(traceback.format_exception(kind, exc, tb))
        sys.stderr.write(text)
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}")
        except OSError:
            pass
        w = window()
        if w is not None:
            w.statusBar().showMessage(f"Something went wrong ({kind.__name__}); the details are in {tilde(log)}",
                                      15000)
    sys.excepthook = hook


def server_name(state):
    """One window per list (state file): the local socket a second launch hands its chapters to."""
    return f"s-translator-gui-{os.getuid()}-{hashlib.sha1(str(state.resolve()).encode()).hexdigest()[:10]}"


def hand_over(name, inputs):
    """Give these chapters to the window already open for this list; False if none answers."""
    sock = QtNetwork.QLocalSocket()
    sock.connectToServer(name)
    if not sock.waitForConnected(2000):
        return False
    sock.write(json.dumps([str(Path(p).expanduser().resolve()) for p in inputs]).encode())
    sock.waitForBytesWritten(2000)
    sock.disconnectFromServer()
    return True


def install_menu():
    """The application menu's entry (~/.local/share/applications/s-translator.desktop), pointing at this checkout."""
    d = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "applications"
    d.mkdir(parents=True, exist_ok=True)
    f = d / DESKTOP_ID
    f.write_text("[Desktop Entry]\nType=Application\nName=s-translator\nGenericName=Manga translator\n"
                 "Comment=Translate manga chapters (CBZ/ZIP, folders of pages) into English\n"
                 f'Exec="{LAUNCHER}" %F\nIcon={ICON}\nTerminal=false\nCategories=Graphics;Qt;\n'
                 "StartupWMClass=s-translator\nKeywords=manga;manhwa;manhua;comic;translate;cbz;\n")
    print(f"wrote {f}")


def main(argv):
    ap = argparse.ArgumentParser(prog="s-translator-gui", description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="*", metavar="INPUT", help="chapters to add to the list")
    ap.add_argument("--install-menu", action="store_true", help="add s-translator to the application menu")
    ap.add_argument("--state", default=str(HOME / "gui.json"), help="the list and settings (default: %(default)s)")
    ap.add_argument("--jobs-dir", default="~/s-translator-jobs/cli",
                    help="where the jobs are kept, as with s-translator (default: %(default)s)")
    a = ap.parse_args(argv)
    if a.install_menu:
        install_menu()
        return 0
    plugins = Path(QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.PluginsPath))
    if plugins.is_relative_to(Path(QtCore.__file__).resolve().parent):
        # Qt from PyPI can't load the desktop's own Qt plugins (KDE's): the desktop portal gives it the desktop's
        # file dialogs; the colours come from the desktop either way
        os.environ.setdefault("QT_QPA_PLATFORMTHEME", "xdgdesktopportal")
    app = QtWidgets.QApplication([sys.argv[0]])
    app.setApplicationName("s-translator")
    app.setDesktopFileName("s-translator")
    if not QtGui.QIcon.themeName() and Path("/usr/share/icons/breeze").is_dir():
        QtGui.QIcon.setThemeName("breeze")  # Qt without KDE's platform plugin (PySide6 from PyPI, tests)
    state = Path(a.state).expanduser()
    state.parent.mkdir(parents=True, exist_ok=True)
    name = server_name(state)
    lock = open(state.with_name(state.name + ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        if hand_over(name, a.inputs):
            print("s-translator is already open: " + ("the chapters were added to its list" if a.inputs
                                                       else "switch to its window"))
            return 0
        QtWidgets.QMessageBox.information(None, "s-translator", "s-translator is already open: add the chapters "
                                          "in its window.")
        return 1
    win = Main(state, a.jobs_dir)
    install_error_hook(window=lambda: win)
    win.serve(name)
    win.show()
    if a.inputs:
        QtCore.QTimer.singleShot(0, lambda: win.add_inputs(a.inputs))
    rc = app.exec()
    # the window is closed and the list saved: let the next launch have the list at once, and don't stay around
    # until a checksum still being computed in a worker thread finishes
    lock.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


PARTS = (gui_qt, gui_look, gui_jobs, gui_panels, gui_viewer, gui_window)


class Whole(types.ModuleType):
    """This module as the tests and scripts use it, as when the app was one file: gui.NAME is NAME in the part that
    holds it, and setting it (the tests swap deepseek_key and JOB_RETRY_S) sets it in every part that uses it."""
    def __getattr__(self, name):
        for part in PARTS:
            if name in vars(part):
                return vars(part)[name]
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for part in PARTS:
            if name in vars(part):
                setattr(part, name, value)


sys.modules[__name__].__class__ = Whole


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
