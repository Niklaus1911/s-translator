"""Small platform boundary for all entry points. No model or toolkit imports."""
import contextlib
import errno
import os
import subprocess
import sys
import time
from pathlib import Path

WINDOWS = os.name == "nt"
PYTHON = Path(__file__).resolve().parent / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
PY_FLAGS = ["-X", "utf8", "-I"] if WINDOWS else ["-I"]


def configure_utf8():
    """The launcher uses -X utf8 (-I ignores PYTHONUTF8); cover redirected output on direct invocation too."""
    if WINDOWS:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def name_length(name):
    """NTFS component limits are in UTF-16 code units, not bytes of the UTF-8 filesystem encoding."""
    return len(name.encode("utf-16-le", "surrogatepass")) // 2 if WINDOWS else len(os.fsencode(name))


MAX_PATH = 260  # Windows' path limit, its closing NUL included, where long paths are off
_LONG_PATHS = []


def long_paths():
    """Whether paths may pass MAX_PATH here: always elsewhere; on Windows, the system's LongPathsEnabled (Python
    itself is long-path aware). Read once."""
    if not WINDOWS:
        return True
    if not _LONG_PATHS:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
                _LONG_PATHS.append(winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1)
        except (ImportError, OSError):
            _LONG_PATHS.append(False)
    return _LONG_PATHS[0]


def path_too_long(path):
    """Whether a file can't be made at path because the whole path passes Windows' 260 characters (UTF-16 units,
    as Windows counts them: a character outside the BMP is two)."""
    return not long_paths() and len(str(Path(path).absolute()).encode("utf-16-le", "surrogatepass")) // 2 >= MAX_PATH


def lock(file, blocking=True):
    """Exclusive lock on a dedicated, writable lock file. Closing its handle also releases the lock."""
    if not WINDOWS:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    import msvcrt
    # A range can start beyond EOF, so the file may safely be empty. All handles lock the same byte.
    file.seek(0)
    while True:
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if not blocking:
                raise BlockingIOError(errno.EAGAIN, "lock held by another process") from e
            time.sleep(0.1)  # LK_LOCK itself gives up after ten seconds, even for blocking locks


def unlock(file):
    if WINDOWS:
        import msvcrt
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_UN)


@contextlib.contextmanager
def folder_lock(folder):
    """The protected glossary is replaced whole. Never unlink the shared lock while another writer may wait."""
    if WINDOWS:
        with open(Path(folder) / ".s-translator-glossary.lock", "a+b") as held:
            lock(held)
            yield
    else:
        fd = os.open(folder, os.O_RDONLY)
        try:
            lock(fd)
            yield
        finally:
            os.close(fd)


def replace(src, dst):
    """Replace a whole file. Allow a concurrent Windows preview reader a moment to release its handle."""
    if not WINDOWS:
        return os.replace(src, dst)
    for interval in (0.01, 0.02, 0.04, 0.08, 0.16, None):
        try:
            return win_native.replace(src, dst)
        except PermissionError as e:
            if interval is None or e.winerror not in (5, 32, 33):
                raise
            time.sleep(interval)


def sync_directory(path):
    if WINDOWS:  # CRT can't open directories for fsync. replace() uses MOVEFILE_WRITE_THROUGH.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_files(paths=()):
    """Before a durable mark: Windows lacks sync(2), so commit just the closed files that step produced."""
    if not WINDOWS:
        os.sync()
        return
    for path in paths:
        if path.is_file():
            with path.open("rb+") as f:  # _commit requires a writable handle
                os.fsync(f.fileno())


def protect_children(token=None):
    """Before launching any descendants, put this process in a kill-on-close Windows job."""
    if WINDOWS:
        win_native.protect_children(token)


def popen(args, *, preexec_fn=None, **kw):
    """Keep the Linux parent-death signal. Windows inherits a kernel job, including through venv launchers."""
    if not WINDOWS:
        return subprocess.Popen(args, preexec_fn=preexec_fn, **kw)
    protect_children()
    kw.pop("start_new_session", None)
    flags = kw.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
    if kw.get("stdout") is not None:
        flags |= subprocess.CREATE_NO_WINDOW
    kw["creationflags"] = flags
    return subprocess.Popen(args, **kw)


def request_stop(token):
    return WINDOWS and bool(token) and win_native.request_stop(token)


def terminate_job(token):
    return WINDOWS and bool(token) and win_native.terminate_job(token)


@contextlib.contextmanager
def stop_event():
    """A GUI/web client asks the CLI to stop by token: a venv launcher needn't have the interpreter's PID."""
    token = os.environ.get("S_TRANSLATOR_STOP_ID") if WINDOWS else None
    if token:
        with win_native.stop_event(token) as requested:
            yield requested
    else:
        yield lambda: False


if WINDOWS:
    import win_native
    from win_native import attach_job, close_job  # for Qt's QProcess (which doesn't use Popen)
