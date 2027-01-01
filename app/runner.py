"""Job runner: translates every CBZ dropped in an inbox folder, one job at a time, with nobody watching.

  <root>/inbox/     drop a .cbz or .zip here; optional settings for one job in <name>.json beside it
  <root>/outbox/    <name>.en.cbz and <name>.report.txt when its job finishes (<name>.fr.cbz and
                    <name>.fr.report.txt with "to": "fr")
  <root>/done/      the original (and its .json), moved here once its job finished
  <root>/failed/    the original, when its job couldn't finish after MAX_ATTEMPTS starts (see the report)
  <root>/work/      one folder per job (pipeline.py --job), kept so a stopped job can resume
  <root>/runner.json  default settings for every job; <root>/runner.log  what the runner did

A job stopped by a crash, a kill, a reboot or a hang resumes where it stopped the next time the runner starts
(pipeline.py --resume; a page that stopped the job twice in the same step is left out by the pipeline). The
runner and CLI share a lock. On Linux the runner also waits while another program holds the GPU's memory
and writes a system log (sys_log.sh) beside every job so a hang leaves evidence.

Settings (runner.json, then <name>.json; every key optional):
  {"mode": "fast" | "quality", "flux_steps": 4 | 3, "translator": "deepseek" | "hymt",
   "about": "one line about the series", "names": "/path/to/glossary.json", "private": true, "workers": 6, "vram": 10,
   "to": "en"}
to: the language to translate into (languages.py; default English). The names glossary is used only for English.
Settings that can't be used (bad JSON, a language not offered, Kazakh or Mongolian with hymt) never get better by
trying again: the chapter goes to failed/ with a report in outbox/; a runner.json that can't be used stops the runner.
flux_steps (quality mode only): 3 is about a sixth quicker; a small drawing beside the text can smear (pipeline.py).
private (default true): page names and text stay out of the console and the report (see pipeline.py).

Usage: .venv/bin/python -I runner.py [--root DIR] [--once]     (--once: stop when the inbox is empty)
"""
import argparse
import contextlib
import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pipeline import InputRefused, check_inputs  # noqa: E402  (stdlib-only at import time)
import languages  # noqa: E402
import runtime_os  # noqa: E402

PY = runtime_os.PYTHON
MAX_ATTEMPTS = 5            # starts per job before it is given up (resumes after crashes or reboots count)
GPU_BUSY_MB = 3000          # VRAM held by other programs above which a job waits (the desktop needs ~1 GB)
DEFAULTS = {"mode": "fast", "flux_steps": 4, "translator": "deepseek", "about": "", "names": None, "private": True,
            "workers": None, "vram": 10, "to": "en"}
STOP = {"now": False, "child": None}
VALID = {"mode": lambda v: v in ("fast", "quality"), "flux_steps": lambda v: type(v) is int and v in (3, 4),
         "translator": lambda v: v in ("deepseek", "hymt"), "about": lambda v: isinstance(v, str),
         "names": lambda v: v is None or isinstance(v, str), "private": lambda v: isinstance(v, bool),
         "workers": lambda v: v is None or (type(v) is int and v > 0),
         "vram": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0,
         "to": lambda v: isinstance(v, str)}


def log(root, msg):
    msg = msg.encode("utf-8", "backslashreplace").decode("utf-8")
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(root / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def die_with_parent():
    if runtime_os.WINDOWS:  # no preexec_fn: runtime_os.popen uses a kernel job instead
        return
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


@contextlib.contextmanager
def system_log(folder):
    """Linux-only sensors. Native Windows runs do not depend on bash or a /proc mount."""
    if runtime_os.WINDOWS:
        yield
        return
    logger = subprocess.Popen(["bash", str(ROOT / "sys_log.sh"), str(folder)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=die_with_parent)
    try:
        yield
    finally:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "stop").touch()
        try:
            logger.wait(10)
        except subprocess.TimeoutExpired:
            logger.kill()
            logger.wait()


def write_whole(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as f:  # (an inbox name that isn't UTF-8 is written as it is)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    runtime_os.replace(tmp, path)


def ready_inputs(inbox, seen):
    """CBZ/ZIP files in the inbox that have stopped growing (still being copied otherwise), oldest first.
    seen: {path: (size, mtime)} from the last look; a file counts once it is unchanged since then."""
    out = []
    for f in inbox.iterdir():
        try:
            if f.suffix.lower() not in (".cbz", ".zip") or not f.is_file():
                continue
            st = f.stat()
        except OSError:
            continue
        sig = (st.st_size, st.st_mtime)
        if seen.get(f) == sig and time.time() - st.st_mtime > 5:
            if not (runtime_os.WINDOWS and runtime_os.win_native.inbox_busy(f)):
                out.append((st.st_mtime, f))
        seen[f] = sig
    return [f for _, f in sorted(out, key=lambda item: item[0])]


def gpu_used_mb():
    if runtime_os.WINDOWS:
        return 0  # no Linux DRM telemetry; still serialize the CLI and runner through GpuLock
    for f in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            return int(f.read_text(encoding="utf-8-sig")) // 2**20
        except (OSError, ValueError):
            pass
    return 0


class Stopped(Exception):
    pass


class GpuLock:
    """One translation on the GPU at a time, for the runner and the s-translator command (cli.py): a lock file
    shared by both, then a wait while another program holds the GPU's memory. stopped(): give up waiting."""
    def __init__(self, say, stopped=lambda: False):
        self.f, self.say, self.stopped = None, say, stopped

    def __enter__(self):
        d = Path.home() / "s-translator-jobs"
        d.mkdir(parents=True, exist_ok=True)
        self.f = open(d / "gpu.lock", "a+b")
        try:
            return self.acquire()
        except BaseException:
            self.f.close()
            raise

    def acquire(self):
        told = False
        while True:
            try:
                runtime_os.lock(self.f, blocking=False)
                break
            except BlockingIOError:
                if not told:
                    self.say("waiting: another translation (the runner or s-translator) is using the GPU")
                    told = True
                self.wait()
        told = False
        while (used := gpu_used_mb()) > GPU_BUSY_MB:
            if not told:
                self.say(f"waiting: another program holds {used / 1024:.1f} GB of the GPU's memory")
                told = True
            self.wait()
        return self

    def wait(self):
        if self.stopped():
            raise Stopped()
        time.sleep(2)

    def __exit__(self, *e):
        self.f.close()  # releases the lock on both platforms


def settings(root, cbz=None):
    """runner.json's settings, then the chapter's own <name>.json (cbz None: runner.json's alone); ValueError for
    settings that can't be used."""
    s = dict(DEFAULTS)
    defaults = root / "runner.json"
    sidecar = cbz.with_suffix(".json") if cbz is not None else None
    for f in (defaults, sidecar):
        if f is not None:
            if f == sidecar and runtime_os.name_length(f.name) > 255:
                continue
            try:
                got = json.loads(f.read_text(encoding="utf-8-sig"))
            except FileNotFoundError:
                continue
            except OSError as e:
                if f == sidecar and e.errno == errno.ENAMETOOLONG:
                    continue  # a valid archive may have no representable .json sidecar name
                raise ValueError(f"{f.name} can't be read ({e.strerror or e})") from e
            except (ValueError, RecursionError) as e:
                raise ValueError(f"{f.name} is not valid JSON ({e})")
            if not isinstance(got, dict):
                raise ValueError(f"{f.name} is not a JSON object of settings")
            s.update(got)
    for k, ok in VALID.items():  # (they go into a command, a file name and the report)
        if not ok(s[k]):
            raise ValueError(f"{k!r}: {s[k]!r} can't be used")
    if s["to"] not in languages.LANGS:
        raise ValueError(f'"to": {s["to"]!r} is not a language offered (languages.py)')
    if (why := languages.LANGS[s["to"]].problem(s["translator"] == "hymt")):  # (offline, its font, FriBiDi)
        raise ValueError(why)
    return s


def last_refusal(path):
    """The reason in the pipeline's "REFUSED: " line in a console log's last run (after its last "--- " line),
    or None."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        if ln.startswith("--- "):
            return None
        if ln.startswith("REFUSED: "):
            return ln.removeprefix("REFUSED: ")
    return None


def job_id(cbz, private, to="en"):
    """The job's folder name: the file's checksum (and, unless private, its name), so a re-added file resumes; and
    the language for another than English (each its own job: its attempts, its output, its report)."""
    h = hashlib.sha256()
    with open(cbz, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    lang = "" if to == "en" else f"-{to}"
    if private:
        return f"job-{h.hexdigest()[:12]}{lang}"
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in cbz.stem)[:40]
    return f"{stem}-{h.hexdigest()[:10]}{lang}"


def move_aside(src, folder):
    """An archive and its optional settings keep the same basename, even when renamed after a collision. The
    basename is new to the folder for every archive and settings name, so no file there takes another's settings;
    settings that another archive in the inbox still shares are copied, not moved."""
    folder.mkdir(exist_ok=True)

    def there(f, kind=Path.exists):  # (a name too long to exist: not there)
        try:
            return kind(f)
        except OSError:
            return False
    side = src.with_suffix(".json") if src.suffix.lower() in (".cbz", ".zip") else None
    paired = side is not None and there(side, Path.is_file)

    def fits(d):
        return all(runtime_os.name_length(f.name) <= 255 and not runtime_os.path_too_long(f)
                   for f in (d, d.with_suffix(".json")))

    def taken(d):
        return there(d) or any(there(d.with_suffix(x)) for x in (".cbz", ".zip", ".CBZ", ".ZIP", ".json"))

    dst, k = folder / src.name, 2
    while not fits(dst) or taken(dst):
        dst = folder / f"{src.stem} ({k}){src.suffix}"
        if not fits(dst):
            dst = folder / f"inbox file ({k}){src.suffix}"
            if not fits(dst):
                raise OSError(errno.ENAMETOOLONG, "destination path too long for the archive and its settings")
        k += 1
    shared = paired and any(f != src and os.path.normcase(f.stem) == os.path.normcase(src.stem)
                            and f.suffix.lower() in (".cbz", ".zip") and f.is_file() for f in src.parent.iterdir())
    # shutil.move retries *any* failed rename as copy+delete. Sharing violations on an
    # open Windows archive then make a duplicate on every poll. Never copy on Windows,
    # including when a junction points done/ or failed/ at a different volume.
    move = os.rename if runtime_os.WINDOWS else shutil.move
    move(str(src), str(dst))
    if paired:
        try:
            (shutil.copy2 if shared else move)(str(side), str(dst.with_suffix(".json")))
        except OSError:  # (settings that can't be read or moved stay where they are: the archive has gone on)
            pass
    return dst


def report(root, cbz, work, out, code, s, attempts):
    """A plain-text report next to the output: what happened, per page by number, no page content."""
    mode = s["mode"] + (", FLUX in 3 steps" if s["mode"] == "quality" and s["flux_steps"] == 3 else "")
    lines = [f"{cbz.name}", f"settings: mode {mode}, translator {s['translator']}, private {s['private']}"
                            + (f", into {languages.lang(s['to']).name}" if s["to"] != "en" else "")]
    t = work / "timing.json"
    if t.exists() and isinstance(code, int):
        sm = json.loads(t.read_text(encoding="utf-8-sig"))["summary"]
        pages = json.loads((work / "job.json").read_text(encoding="utf-8-sig"))["pages"]
        num = {p["stem"]: i for i, p in enumerate(pages, 1)}
        lines += [f"pages: {sm['pages']}, translated: {sm['pages'] - sm['kept_untranslated']}, "
                  f"kept untranslated: {sm['kept_untranslated']}",
                  f"time of the last run: {sm['total_s'] / 60:.1f} min" + (" (resumed)" if sm.get("resumed") else ""),
                  f"starts of this job: {attempts}"]
        for stem, why in sorted(sm["failed"].items(), key=lambda kv: num.get(kv[0], 0)):
            why = ": ".join(why.split(": ")[:2]) if s["private"] else why
            lines.append(f"  page {num.get(stem, '?')}: kept untranslated ({why})")
    if isinstance(code, str) and (code.startswith("refused") or code == "gave up"):
        # An output at the reserved path may belong to a prior attempt.
        lines.append(f"no output ({code})")
    else:
        lines.append(f"output: {out.name}" if out.exists() else f"no output ({code})" if isinstance(code, str) else
                     f"no output (pipeline exit {code})")
    lines.append(f"job: {work.parent.name}")  # (as its reservation had it: a job run again keeps its names)
    rep = report_of(out, s["to"])
    write_whole(rep, "\n".join(lines) + "\n")
    return rep


def report_of(out, to):
    """The report beside an output: <name>.report.txt for <name>.en.cbz, <name>.fr.report.txt for <name>.fr.cbz."""
    return out.with_name((out.name[:-len(".en.cbz")] if to == "en" else out.name[:-len(".cbz")]) + ".report.txt")



def output_stamp(path):
    """Publication atomically replaces the CBZ; a pre-existing archive isn't proof of this run's success."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def receipt_path(root, cbz):
    # Independent of defaults and sidecars: changing them must not resubmit an already
    # published input. A different file dropped under the same name is a new job.
    identity = os.fsencode(os.path.normcase(cbz.name)) + b"\0" + str(output_stamp(cbz)).encode()
    return root / "work" / (hashlib.sha256(identity).hexdigest()[:24] + ".published")


def finish_published(root, cbz, receipt, jid=None):
    """Retry report and inbox disposition only. A lock here is not a failed translation."""
    try:
        done = json.loads(receipt.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    s = done["settings"]
    if s["to"] not in languages.LANGS:
        raise OSError("invalid publication receipt")
    jid = jid or job_id(cbz, s["private"], s["to"])
    name = done["name"]
    if (jid != done["job"] or Path(name).name != name or not name.endswith(languages.suffix(s["to"]) + ".cbz")
            or receipt != receipt_path(root, cbz)):
        raise OSError("published job changed; check the input and its receipt before archiving")
    out = root / "outbox" / name
    rep = report_of(out, s["to"])
    code = done["code"]
    if not done.get("reported"):  # (once reported, both are the owner's: they may be out of outbox/ already)
        if (output_stamp(out) != tuple(done["stamp"]) or
                f"job: {jid}" not in rep.read_text(encoding="utf-8", errors="surrogateescape").splitlines()):
            raise OSError("published output or reservation changed; check outbox before archiving")
        report(root, cbz, root / "work" / jid / "job", out, code, s, done["attempts"])
        done["reported"] = True
        write_whole(receipt, json.dumps(done))
    if receipt != receipt_path(root, cbz):
        raise OSError("inbox file changed before archiving")
    move_aside(cbz, root / "done")
    receipt.unlink()
    log(root, f"{jid}: finished (exit {code})" + ("" if s["private"] else f" -> {out.name}, {rep.name}"))
    return True


def run_job(root, cbz):
    receipt = receipt_path(root, cbz)
    if finish_published(root, cbz, receipt):
        return
    s = settings(root, cbz)
    jid = job_id(cbz, s["private"], s["to"])
    work = root / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    att_f = work / "runner_attempts"
    attempts = (int(att_f.read_text(encoding="utf-8-sig") or 0) if att_f.exists() else 0) + 1
    write_whole(att_f, str(attempts))
    out_f = work / "output_name"  # chosen once, so a resumed job writes the same file
    end = languages.suffix(s["to"]) + ".cbz"
    # (with another "to" since, the job starts over, named anew)
    name = out_f.read_text(encoding="utf-8", errors="surrogateescape") if out_f.exists() else ""
    out = root / "outbox" / name if name.endswith(end) else None
    if out is not None:  # (resumed: the names are still this job's if its reservation names it)
        rep = report_of(out, s["to"])
        try:
            mine = rep.exists() and f"job: {jid}" in rep.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
        except (OSError, ValueError):  # (unreadable, or not text: someone else's)
            mine = False
        if not mine and (rep.exists() or out.exists()):  # (another job's, or from before reservations: named anew)
            out = None
        elif not mine:  # (a job from before reservations, nothing in the way: its names taken now)
            write_whole(rep, f"{cbz.name}\nnot finished yet\njob: {jid}\n")
    if out is None:
        def fits(name):  # (its .part file and its report's temp file within the file system's limits)
            part, tmp = name + ".part", report_of(Path(name), s["to"]).name + ".tmp"
            return (max(runtime_os.name_length(part), runtime_os.name_length(tmp)) <= 255
                    and not any(runtime_os.path_too_long(root / "outbox" / f) for f in (part, tmp)))

        def name_for(k):  # (numbered from 2; a name too long for that gets a short one)
            name = f"{cbz.stem}{end}" if k == 1 else f"{cbz.stem} ({k}){end}"
            return name if fits(name) else f"inbox file ({k}){end}"
        out, k = root / "outbox" / name_for(1), 2
        while out.exists() or report_of(out, s["to"]).exists():  # an earlier job's output, or report, stays
            out, k = root / "outbox" / name_for(k), k + 1
        (root / "outbox").mkdir(exist_ok=True)
        # (its report is written now, so the name is taken: a later job never picks it, even while this one waits
        # to resume; report() writes the outcome over it)
        write_whole(report_of(out, s["to"]),
                    f"{cbz.name}\nnot finished yet (started {time.strftime('%Y-%m-%d %H:%M')})\njob: {jid}\n")
        write_whole(out_f, out.name)
    if attempts > MAX_ATTEMPTS:
        log(root, f"{jid}: started {MAX_ATTEMPTS} times without finishing; given up")
        report(root, cbz, work / "job", out, "gave up", s, attempts - 1)
        move_aside(cbz, root / "failed")
        return
    cmd = [str(PY), *runtime_os.PY_FLAGS, str(ROOT / "pipeline.py"), str(cbz), "--job", str(work / "job"), "--resume",
           "-o", str(out), "--mode", s["mode"], "--translator", s["translator"], "--vram", str(s["vram"])]
    if s["mode"] == "quality" and s["flux_steps"] != 4:  # (ignored in fast mode: LaMa has no steps)
        cmd += ["--flux-steps", str(s["flux_steps"])]
    if s["about"]:
        cmd += [f"--about={s['about']}"]  # (as one argument: the text may start with -)
    if s["names"]:
        cmd += ["--names", s["names"]]
    if s["private"]:
        cmd += ["--private"]
    if s["to"] != "en":
        cmd += ["--to", s["to"]]
    if s["workers"]:
        cmd += ["--workers", str(s["workers"])]
    before = output_stamp(out)
    log(root, f"{jid}: start {attempts} ({s['mode']}, {s['translator']})")

    def run(args):
        p = runtime_os.popen(args, cwd=ROOT, stdout=con, stderr=subprocess.STDOUT, preexec_fn=die_with_parent)
        STOP["child"] = p
        try:
            if STOP["now"]:
                p.terminate()
            # An indefinite WaitForSingleObject doesn't dispatch Python signal handlers on Windows.
            while True:
                try:
                    return p.wait(0.25) if runtime_os.WINDOWS else p.wait()
                except subprocess.TimeoutExpired:
                    pass
        finally:
            STOP["child"] = None

    with system_log(work / f"sys{attempts}"):
        with open(work / "console.log", "a", encoding="utf-8") as con:
            con.write(f"--- start {attempts} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            con.flush()
            code = run(cmd)
            if code == 3 and not STOP["now"]:  # the job folder holds other settings (the .json changed)
                log(root, f"{jid}: settings changed since the job started; starting over")
                code = run([c for c in cmd if c != "--resume"])
    if STOP["now"]:
        log(root, f"{jid}: stopped (exit {code}); it resumes on the next start")
        return
    if code == 6:  # adapter failure is global, not an issue with this input or a retryable crash
        from dml_runtime import recovery
        write_whole(att_f, str(attempts - 1))
        log(root, f"{jid}: {recovery()}")
        raise Stopped()
    published = output_stamp(out) if code in (0, 1) else None
    if published is not None and published != before:
        # Record publication before *either* operation that can hit a sharing violation.
        # Store just what the report needs, not glossary paths or chapter context.
        options = {k: s[k] for k in ("private", "to", "mode", "flux_steps", "translator")}
        write_whole(receipt, json.dumps({"job": jid, "name": out.name, "stamp": published, "code": code,
                                         "attempts": attempts, "settings": options}))
        finish_published(root, cbz, receipt, jid)
    elif code in (2, 5):  # over pipeline.LIMITS, or refused (a raw where the translation would go): retrying won't help
        why = last_refusal(work / "console.log") if code == 2 else "over the size limits"
        report(root, cbz, work / "job", out, f"refused: {why}" if why else
               f"refused: see work/{jid}/console.log", s, attempts)
        log(root, f"{jid}: refused (exit {code}); moved to failed/")
        move_aside(cbz, root / "failed")
    else:
        reason = "no new archive published" if code in (0, 1) else "stopped"
        log(root, f"{jid}: {reason} (exit {code}); next attempt resumes it")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path.home() / "s-translator-jobs"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser().resolve()
    for d in ("inbox", "outbox", "done", "failed", "work"):
        (root / d).mkdir(parents=True, exist_ok=True)
    lock = open(root / "runner.lock", "a+b")
    try:
        runtime_os.lock(lock, blocking=False)
    except BlockingIOError:
        lock.close()
        sys.exit(f"another runner is already using {root}")

    def stop(signum, frame):  # Ctrl-C or SIGTERM: end the current job cleanly; it resumes next time
        STOP["now"] = True
        if STOP["child"] is not None:
            STOP["child"].terminate()
    signal.signal(signal.SIGTERM, stop)
    if runtime_os.WINDOWS:
        signal.signal(signal.SIGBREAK, stop)
    signal.signal(signal.SIGINT, stop)
    log(root, f"runner started on {root}")
    seen, waiting, skipped, later = {}, False, set(), {}

    def aside(cbz, folder):  # (one that can't be moved stays in the inbox, skipped until the runner starts again)
        try:
            move_aside(cbz, root / folder)
        except OSError as e:
            log(root, f"an inbox file can't be moved to {folder}/ ({e.strerror or e}): skipped until the runner "
                      "starts again")
            skipped.add(cbz)
    while not STOP["now"]:
        todo = [f for f in ready_inputs(root / "inbox", seen)
                if f not in skipped and later.get(f, 0) <= time.monotonic()]
        if not todo:
            if a.once and not any(f.suffix.lower() in (".cbz", ".zip") and f.is_file() and f not in skipped
                                  for f in (root / "inbox").iterdir()):
                break
            time.sleep(3)
            continue
        used = gpu_used_mb()
        if used > GPU_BUSY_MB:
            if not waiting:
                log(root, f"waiting: another program holds {used} MB of VRAM")
                waiting = True
            time.sleep(30)
            continue
        waiting = False
        cbz = todo[0]
        try:  # before settings validation: the chapter was already translated
            if finish_published(root, cbz, receipt_path(root, cbz)):
                continue
        except PermissionError as e:  # open in a reader: the other chapters go on meanwhile
            log(root, f"published job awaits archiving ({e}); close open files")
            later[cbz] = time.monotonic() + 30
            continue
        except (OSError, ValueError, KeyError, TypeError) as e:  # (waiting won't change these)
            log(root, f"an inbox file is translated but can't be moved to done/ ({e}): skipped until the runner "
                      "starts again; you can move it yourself")
            skipped.add(cbz)
            continue
        try:
            # the sizes first: testzip() would unpack a ZIP bomb in full (slowly, in small pieces)
            ok = zipfile.is_zipfile(cbz) and check_inputs([cbz]) is None
            if ok:
                with zipfile.ZipFile(cbz) as archive:
                    ok = archive.testzip() is None
        except InputRefused as e:
            log(root, f"an inbox file was refused ({e}); moved to failed/")
            aside(cbz, "failed")
            continue
        except (OSError, zipfile.BadZipFile):
            ok = False
        if not ok:
            log(root, "an inbox file is not a readable CBZ/ZIP; moved to failed/")
            aside(cbz, "failed")
            continue
        try:  # (settings that can't be used never get better by trying again: not a job's attempt)
            settings(root)
        except ValueError as e:
            log(root, f"runner.json can't be used ({e}); the runner stops: fix it, then start it again")
            break
        try:
            settings(root, cbz)
        except (ValueError, OSError) as e:  # (OSError: a name too long for even its settings file's)
            try:
                rep, k = root / "outbox" / f"{cbz.stem}.report.txt", 2
                while rep.exists():
                    rep, k = root / "outbox" / f"{cbz.stem} ({k}).report.txt", k + 1
                (root / "outbox").mkdir(exist_ok=True)
                write_whole(rep, f"{cbz.name}\nnot translated: its settings can't be used: {e}\n")
                where = "see its report in outbox/"
            except Exception:  # (a name too long even for that: the log says it)
                where = "no report: its name is too long"
            log(root, f"an inbox file's settings can't be used; moved to failed/ ({where})")
            aside(cbz, "failed")
            continue
        try:
            # an s-translator command may be translating right now
            with GpuLock(lambda m: log(root, m), stopped=lambda: STOP["now"]):
                run_job(root, cbz)
        except Stopped:
            break
        except Exception as e:  # the runner keeps going; the job is tried again on the next pass
            log(root, f"runner error {type(e).__name__}: {e}")
            time.sleep(30)
    log(root, "runner stopped")


if __name__ == "__main__":
    runtime_os.configure_utf8()
    runtime_os.protect_children()
    main(sys.argv[1:])
