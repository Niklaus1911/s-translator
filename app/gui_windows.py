"""Windows-only desktop integration. No shell is ever given a chapter path or user-supplied code."""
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
    args = subprocess.list2cmdline([*runtime_os.PY_FLAGS, str(script)])
    _save_link(link, pythonw, args, script.parent, ico)
    return link


def _save_link(path, target, args, working, icon):
    """Use IShellLinkW, not WScript.Shell: WSH replaces non-ANSI path characters with question marks."""
    import ctypes as c
    from ctypes import wintypes as w
    from uuid import UUID

    ole = c.WinDLL("ole32")

    def guid(prefix):
        raw = UUID(prefix + "-0000-0000-c000-000000000046").bytes_le
        return (c.c_ubyte * 16).from_buffer_copy(raw)

    def check(hr):
        if hr < 0:
            raise c.WinError(hr)

    def call(obj, slot, types=(), *values):
        # Vtable indices from ShObjIdl_core.h (IShellLinkW) and ObjIdl.h (IPersistFile).
        table = c.cast(obj, c.POINTER(c.POINTER(w.LPVOID))).contents
        method = c.WINFUNCTYPE(c.c_long, w.LPVOID, *types)(table[slot])
        check(method(obj, *values))

    link, persist = w.LPVOID(), w.LPVOID()
    check(ole.CoInitialize(None))
    try:
        # CLSID_ShellLink, CLSCTX_INPROC_SERVER, IID_IShellLinkW
        check(ole.CoCreateInstance(guid("00021401"), None, 1, guid("000214f9"), c.byref(link)))
        call(link, 20, (w.LPCWSTR,), str(target))           # SetPath
        call(link, 11, (w.LPCWSTR,), args)                  # SetArguments
        call(link, 9, (w.LPCWSTR,), str(working))           # SetWorkingDirectory
        call(link, 17, (w.LPCWSTR, c.c_int), str(icon), 0)  # SetIconLocation
        call(link, 7, (w.LPCWSTR,), "Translate manga chapters")
        call(link, 0, (w.LPVOID, w.LPVOID), guid("0000010b"), c.byref(persist))  # QueryInterface: IPersistFile
        call(persist, 6, (w.LPCWSTR, w.BOOL), str(path), True)  # Save
    finally:
        if persist:
            call(persist, 2)  # Release
        if link:
            call(link, 2)
        ole.CoUninitialize()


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
