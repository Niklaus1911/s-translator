"""Recoverable Windows replacement of marked CBZs. No Windows imports in the state machine."""
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

import languages
import runtime_os


def _identity(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    if not s.st_ino or not stat.S_ISREG(s.st_mode) or getattr(s, "st_file_attributes", 0) & 0x400:
        raise FileExistsError("cannot safely identify the archive; use another output folder")
    # ReplaceFileW keeps the incoming file ID but can change creation time and ACLs.
    return [s.st_dev, s.st_ino, s.st_size]


def _journal(out):
    key = hashlib.sha256(os.fsencode(os.path.normcase(out.name))).hexdigest()[:20]
    return out.with_name(f".st-{key}.txn")


def _write(journal, record):
    # Never expose an empty/partial journal as a transaction. All names fit the
    # existing MAX_PATH budget for .s-translator-00000000.previous.
    pending = journal.with_name(f".st-{secrets.token_hex(6)}.new")
    with pending.open("x", encoding="ascii") as f:
        json.dump(record, f)
        f.flush()
        os.fsync(f.fileno())
    try:
        languages._noreplace(pending, journal)
    finally:
        pending.unlink(missing_ok=True)


def _recover(out, code, journal):
    """Finish or roll back the previous ReplaceFileW attempt, including errors 1175–1177.

    A partially failed replacement can leave *no* canonical name. Restore the backup
    before doing anything with the incoming file. If the restore itself is locked,
    keep the journal and both files for the next invocation.
    """
    try:
        record = json.loads(journal.read_text(encoding="ascii"))
    except FileNotFoundError:
        return
    token = record["token"]
    if (not isinstance(token, str) or len(token) != 8 or any(c not in "0123456789abcdef" for c in token)
            or record["code"] != code):
        raise FileExistsError("unexpected archive recovery record; check the output folder")
    stage = out.with_name(f".s-translator-{token}.incoming")
    previous = stage.with_suffix(".previous")
    old, new = record["old"], record["new"]
    active, backup = _identity(out), _identity(previous)
    if backup is not None:
        if active is None:
            languages._noreplace(previous, out)
        elif active != new:
            raise FileExistsError(f"output changed during publication; inspect {previous.name} before retrying")
        elif backup == old and languages.owns_output(previous, code) and languages.owns_output(out, code):
            previous.unlink()  # only a known, marked previous translation may be discarded
        else:
            # A raw replaced the old translation between check and replacement or the
            # backup is unreadable. Don't delete it. Both moves refuse a late arrival.
            languages._noreplace(out, stage)
            languages._noreplace(previous, out)
    elif active is None:
        raise FileExistsError(f"previous archive unavailable; check {stage.name} before retrying")
    journal.unlink()


def publish(tmp, out, code, shown, kept):
    """Hold one named mutex across both recovery and the next publication attempt."""
    tmp = Path(tmp)
    journal = _journal(out)
    native = runtime_os.win_native
    with native.publish_lock(journal.stem):
        _recover(out, code, journal)
        try:
            languages._noreplace(tmp, out)
            return
        except OSError as e:
            if e.errno in languages.UNSUPPORTED:
                raise FileExistsError(f"the output folder can't take {shown} safely{kept}") from e
            if e.errno != errno.EEXIST:
                raise
        token = secrets.token_hex(4)
        stage = out.with_name(f".s-translator-{token}.incoming")
        previous = stage.with_suffix(".previous")
        if _identity(previous) is not None:
            raise FileExistsError("archive staging name occupied; retry")
        languages._noreplace(tmp, stage)
        try:
            old, new = _identity(out), _identity(stage)
            if (old is None or old == new or not languages.owns_output(stage, code)
                    or not languages.owns_output(out, code)):
                raise FileExistsError(f"{shown} isn't one of our translations; it was left as it is{kept}")
            _write(journal, {"token": token, "code": code, "old": old, "new": new})
            try:
                native.replace_file(out, stage, previous)
            except OSError:
                _recover(out, code, journal)
                raise
            _recover(out, code, journal)
            if _identity(out) != new:
                raise FileExistsError(f"{shown} changed during publication; it was left as it is{kept}")
        except Exception:
            # A failed recovery must keep the recorded file IDs and names intact.
            if not journal.exists() and _identity(stage) is not None:
                languages._noreplace(stage, tmp)
            raise
