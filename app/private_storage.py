"""Write provider credentials and web access codes atomically, private from the first byte."""
import os
import secrets
from pathlib import Path

import runtime_os


def _windows_create(path):
    """Create a new file with a protected DACL granting just this account full control.

    os.open(..., 0o600) on Windows would still inherit access from the checkout's directory.
    Use the token SID, not a username or an environment variable, and reject volumes without ACLs.
    """
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    adv = c.WinDLL("advapi32", use_last_error=True)

    def check(result):
        if not result:
            raise c.WinError(c.get_last_error())

    class SecurityAttributes(c.Structure):
        _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]

    token = w.HANDLE()
    check(adv.OpenProcessToken(w.HANDLE(-1), 0x0008, c.byref(token)))  # current process, TOKEN_QUERY
    descriptor = w.LPVOID()
    try:
        # TOKEN_USER begins with a PSID. Query its size first; the buffer owns that SID.
        size = w.DWORD()
        adv.GetTokenInformation(token, 1, None, 0, c.byref(size))
        check(size.value)
        user = c.create_string_buffer(size.value)
        check(adv.GetTokenInformation(token, 1, user, size, c.byref(size)))
        sid = w.LPWSTR()
        check(adv.ConvertSidToStringSidW(w.LPVOID.from_buffer(user), c.byref(sid)))
        try:
            sddl = f"D:P(A;;FA;;;{sid.value})"  # protected DACL, allow file all access
            check(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, c.byref(descriptor), None))
        finally:
            kernel.LocalFree(sid)
    finally:
        kernel.CloseHandle(token)

    try:
        attrs = SecurityAttributes(c.sizeof(SecurityAttributes), descriptor, False)
        kernel.CreateFileW.restype = w.HANDLE
        raw = kernel.CreateFileW(str(path), w.DWORD(0xc0000000), 0, c.byref(attrs), 1, 0x80, None)  # CREATE_NEW
        if raw == w.HANDLE(-1).value:
            raise c.WinError(c.get_last_error())
    finally:
        kernel.LocalFree(descriptor)
    try:
        flags = w.DWORD()
        check(kernel.GetVolumeInformationByHandleW(w.HANDLE(raw), None, 0, None, None, c.byref(flags), None, 0))
        if not flags.value & 8:  # FILE_PERSISTENT_ACLS
            raise PermissionError("Saving credentials requires a filesystem with Windows access control, e.g. NTFS")
        return msvcrt.open_osfhandle(raw, os.O_WRONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(w.HANDLE(raw))
        path.unlink(missing_ok=True)
        raise


def write_private(path, text):
    """Write UTF-8 through a fresh, owner-only file in the same directory as the destination."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(12)}.tmp")
    fd = (_windows_create(tmp) if os.name == "nt" else
          os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        runtime_os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
