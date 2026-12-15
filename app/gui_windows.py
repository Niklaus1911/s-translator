"""Windows-only desktop integration. No shell is ever given a chapter path or user-supplied code."""
import os
import subprocess
from pathlib import Path

import runtime_os
from gui_qt import QtCore, QtGui


def install_shortcut(script, icon, data_dir, programs=None):
    """Add the windowed interpreter to the current account's Start menu, without administrator rights."""
    pythonw = runtime_os.PYTHON.with_name("pythonw.exe")
    if not pythonw.is_file():
        raise FileNotFoundError(f"{pythonw} is missing; run the Windows setup first")
    if programs is None:
        programs = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.ApplicationsLocation)
    if not programs:
        raise OSError("Windows could not locate this account's Start menu")
    link = Path(programs) / "s-translator.lnk"
    link.parent.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    ico = data_dir / "s-translator.ico"
    reader = QtGui.QImageReader(str(icon))
    reader.setScaledSize(QtCore.QSize(128, 128))
    if not reader.read().save(str(ico), "ICO"):
        raise OSError(f"Could not write the Start menu icon to {ico}")
    # Windows PowerShell + WSH are built in. Keep paths (including quotes in the argument string)
    # out of PowerShell syntax. No cmd.exe wrapper, terminal, policy changes or scripts on disk.
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    code = """
        $ErrorActionPreference = 'Stop'
        $ws = New-Object -ComObject WScript.Shell
        $link = $ws.CreateShortcut($env:ST_LINK)
        $link.TargetPath = $env:ST_TARGET
        $link.Arguments = $env:ST_ARGS
        $link.WorkingDirectory = $env:ST_WORKING
        $link.IconLocation = $env:ST_ICON + ',0'
        $link.Description = 'Translate manga chapters'
        $link.Save()
        if (-not (Test-Path -LiteralPath $env:ST_LINK -PathType Leaf)) { throw 'Shortcut not written' }
    """
    args = subprocess.list2cmdline([*runtime_os.PY_FLAGS, str(script)])
    env = {**os.environ, "ST_LINK": str(link), "ST_TARGET": str(pythonw), "ST_ARGS": args,
           "ST_WORKING": str(script.parent), "ST_ICON": str(ico)}
    subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", code], env=env, check=True, timeout=30)
    return link


def reveal(path):
    """Select a file in Explorer via a shell item, without parsing a /select command line."""
    import ctypes as c
    from ctypes import wintypes as w

    shell, ole = c.WinDLL("shell32"), c.WinDLL("ole32")
    shell.ILCreateFromPathW.argtypes = [w.LPCWSTR]
    shell.ILCreateFromPathW.restype = w.LPVOID
    shell.SHOpenFolderAndSelectItems.argtypes = [w.LPVOID, w.UINT, w.LPVOID, w.DWORD]
    ole.CoTaskMemFree.argtypes = [w.LPVOID]
    # The Qt Windows platform plugin normally has COM initialized already.
    hr = ole.CoInitialize(None)
    if hr < 0:
        return False
    try:
        item = shell.ILCreateFromPathW(str(path.absolute()))
        if not item:
            return False
        try:
            return shell.SHOpenFolderAndSelectItems(item, 0, None, 0) >= 0
        finally:
            ole.CoTaskMemFree(item)
    finally:
        ole.CoUninitialize()


def guard_child(proc):
    """Own only this QProcess's descendants, never external apps opened by QDesktopServices."""
    job = None

    def started():
        nonlocal job
        try:
            job = runtime_os.attach_job(proc.processId())
        except OSError:
            # A very short-lived process may be gone. The CLI has its own job and parent watch too.
            pass

    def finished(*_):
        nonlocal job
        handle, job = job, None
        if handle is not None:
            runtime_os.close_job(handle)

    proc.started.connect(started)
    proc.finished.connect(finished)
