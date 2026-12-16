"""Windows-only kernel calls. All handles are pointer-sized, including on 64-bit Python."""
import contextlib
import ctypes as c
from ctypes import wintypes as w
import os

_kernel = c.WinDLL("kernel32", use_last_error=True)


def _api(name, result, *args):
    func = getattr(_kernel, name)
    func.restype, func.argtypes = result, args
    return func


def _check(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


_close = _api("CloseHandle", w.BOOL, w.HANDLE)
_move = _api("MoveFileExW", w.BOOL, w.LPCWSTR, w.LPCWSTR, w.DWORD)
_open_file = _api("CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
_open_process = _api("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
_create_job = _api("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
_open_job = _api("OpenJobObjectW", w.HANDLE, w.DWORD, w.BOOL, w.LPCWSTR)
_terminate_job = _api("TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
_set_job = _api("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
_assign_job = _api("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
_create_event = _api("CreateEventW", w.HANDLE, w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR)
_open_event = _api("OpenEventW", w.HANDLE, w.DWORD, w.BOOL, w.LPCWSTR)
_set_event = _api("SetEvent", w.BOOL, w.HANDLE)
_wait = _api("WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)


def inbox_busy(path):
    """An Explorer copy can pause with a stable size and an old mtime. Don't fail it as a damaged ZIP."""
    # GENERIC_READ, share read and delete but not write, OPEN_EXISTING. Don't modify the file.
    handle = _open_file(os.fspath(path), 0x80000000, 0x1 | 0x4, None, 3, 0, None)
    if handle == w.HANDLE(-1).value:
        return c.get_last_error() in (32, 33)  # sharing / lock violation; ordinary errors go to validation
    _close(handle)
    return False


def replace(src, dst):
    _check(_move(os.fspath(src), os.fspath(dst), 0x1 | 0x8))  # REPLACE_EXISTING | WRITE_THROUGH


class _BasicLimits(c.Structure):
    _fields_ = [("times", c.c_int64 * 2), ("flags", w.DWORD), ("min_ws", c.c_size_t),
                ("max_ws", c.c_size_t), ("active", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class _ExtendedLimits(c.Structure):
    _fields_ = [("basic", _BasicLimits), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]


def _job_name(token):
    return "Local\\s-translator-job-" + str(token)


def attach_job(pid, token=None):
    """Return a non-inherited Job Object handle. Its last close kills the entire assigned tree."""
    child = _check(_open_process(0x100 | 0x1, False, pid))  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    try:
        c.set_last_error(0)
        job = _check(_create_job(None, _job_name(token) if token else None))
        try:
            if token and c.get_last_error() == 183:  # ERROR_ALREADY_EXISTS: never adopt another job
                raise FileExistsError("duplicate CLI stop token")
            info = _ExtendedLimits()
            info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(_set_job(job, 9, c.byref(info), c.sizeof(info)))  # JobObjectExtendedLimitInformation
            _check(_assign_job(job, child))
            return job
        except BaseException:
            _close(job)
            raise
    finally:
        _close(child)


def close_job(handle):
    if handle:
        _check(_close(handle))


_process_job = None


def protect_children(token=None):
    # Keep this handle until process *exit*. Closing it earlier would terminate this process too.
    # Children belong to the job from creation; even a venv redirector cannot outrun assignment.
    global _process_job
    if _process_job is None:
        _process_job = attach_job(os.getpid(), token)


def terminate_job(token):
    """Last resort if the CLI has stopped responding. Killing a venv launcher alone may orphan Python."""
    job = _open_job(0x0008, False, _job_name(token))  # JOB_OBJECT_TERMINATE
    if not job:
        return False
    try:
        return bool(_terminate_job(job, 130))
    finally:
        _close(job)


def _event_name(token):
    return "Local\\s-translator-stop-" + str(token)


def request_stop(token):
    event = _open_event(0x2, False, _event_name(token))  # EVENT_MODIFY_STATE
    if not event:
        return False  # not listening yet, or already gone
    try:
        return bool(_set_event(event))
    finally:
        _close(event)


@contextlib.contextmanager
def stop_event(token):
    event = _check(_create_event(None, True, False, _event_name(token)))
    # An unexpected GUI exit also stops a CLI launched through the venv redirector.
    parent = None
    try:
        if pid := os.environ.get("S_TRANSLATOR_PARENT_PID"):
            parent = _check(_open_process(0x100000, False, int(pid)))  # SYNCHRONIZE
        yield lambda: _wait(event, 0) == 0 or bool(parent and _wait(parent, 0) == 0)
    finally:
        if parent:
            _close(parent)
        _close(event)


def available_gb():
    class MemoryStatus(c.Structure):
        _fields_ = [("size", w.DWORD), ("load", w.DWORD), ("total", c.c_uint64),
                    ("available", c.c_uint64), ("other", c.c_uint64 * 5)]

    status = MemoryStatus()
    status.size = c.sizeof(status)
    _check(_api("GlobalMemoryStatusEx", w.BOOL, w.LPVOID)(c.byref(status)))
    return status.available / 2**30


def peak_rss_gb():
    class MemoryCounters(c.Structure):
        _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak", c.c_size_t),
                    ("other", c.c_size_t * 7)]

    counters = MemoryCounters()
    counters.size = c.sizeof(counters)
    proc = _api("GetCurrentProcess", w.HANDLE)()
    _check(_api("K32GetProcessMemoryInfo", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD)(
        proc, c.byref(counters), counters.size))
    return round(counters.peak / 2**30, 2)


def replace_file(out, stage, previous):
    """Replace in one call, retaining the displaced archive for ownership verification."""
    replace = _api("ReplaceFileW", w.BOOL, w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, w.DWORD, w.LPVOID, w.LPVOID)
    _check(replace(os.fspath(out), os.fspath(stage), os.fspath(previous), 0, None, None))


@contextlib.contextmanager
def publish_lock(key):
    """Serialize publication and recovery without leaving a lock file in a user's library."""
    create = _api("CreateMutexW", w.HANDLE, w.LPVOID, w.BOOL, w.LPCWSTR)
    release = _api("ReleaseMutex", w.BOOL, w.HANDLE)
    mutex = _check(create(None, False, "Local\\s-translator-publish-" + key))
    try:
        if _wait(mutex, 0xFFFFFFFF) not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED after process death
            raise c.WinError(c.get_last_error())
        try:
            yield
        finally:
            _check(release(mutex))
    finally:
        _close(mutex)
