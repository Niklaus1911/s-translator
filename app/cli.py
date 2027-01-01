"""s-translator: translate manga, manhwa and manhua chapters into English (or another language: --to).

Each .cbz/.zip file and each folder of page images is one chapter; image files given together are one
chapter. The chapters are translated one after another, and each translation is saved next to its input as
<name>.en.cbz (<name>.fr.cbz with --to fr). The source language (Japanese, Korean, Chinese) is detected per balloon.

A stopped run (Ctrl-C, a crash, a reboot) continues where it stopped when the same command is run again
(within 30 days: a job that hasn't moved for longer is deleted). A finished chapter's job is kept for 14 days: translating it again (--force, or -o another file) with other
translation settings (--offline, --think, --about, --names) reuses the pages already read and erased, so only
translating and lettering run (in quality mode, minutes instead of most of the time). Fast and quality jobs
are kept apart, and so are quality jobs with --flux-steps 3 and jobs into each language. Inputs named *.en.cbz
(or *.fr.cbz, ...: any language but those it reads from) are taken for earlier outputs and skipped."""
import argparse
import contextlib
import glob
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
from pipeline import IMAGE_EXT, sha256_of  # noqa: E402
import dml_runtime  # noqa: E402
import languages  # noqa: E402
import runtime_os  # noqa: E402
from runner import GpuLock, Stopped, die_with_parent, last_refusal, output_stamp, system_log  # noqa: E402

PY = runtime_os.PYTHON
# tests: a stand-in for pipeline.py that needs no GPU (tests/fake_pipeline.py, used by tests/gui_test.py)
PIPELINE = Path(os.environ.get("S_TRANSLATOR_PIPELINE") or ROOT / "pipeline.py")
EXAMPLES = """examples:
  s-translator chapter.cbz                    fast mode, DeepSeek: chapter.en.cbz next to it
  s-translator -q Vol01/*.cbz                 quality mode, every chapter of a volume in turn
  s-translator -q --flux-steps 3 ch5.cbz      quality mode, about a sixth quicker (see --flux-steps)
  s-translator --offline scans/ch12/          a folder of pages, translated without internet
  s-translator ch5.cbz --about "fantasy; Pepper is a young witch" --names names.json
  s-translator -q --force --think ch5.cbz     again with DeepSeek thinking: reading and erasing are reused

The first time, DeepSeek needs its key in the repository's .env (DEEPSEEK_API_KEY=...).
Linux ROCm time per 50 black-and-white pages: about 7 min in fast mode, 15-25 min in quality mode."""
# for the time-left estimate: an erased page costs this many read pages (measured, 2026-11-07), and the
# lettering after the GPU's last page takes about this long per page
ERASE_PER_READ = {"fast": 0.4, "quality": 4.0}
TAIL_S_PER_PAGE = 1.2
HYMT_S_PER_PAGE = 4.6  # the local translator runs after the GPU work
DS_S_PER_PAGE = {False: 1.6, True: 8.0}  # DeepSeek per page, without and with thinking
KEEP_DAYS = 14         # a finished job is kept this long (for translating it again without reading and erasing)
KEEP_GB = 20           # ...and finished jobs together at most this much (the oldest go first)
STALE_DAYS = 30        # a job that never finished is kept this long since it last moved (to be resumed)


class Stop(Exception):
    pass


def parse(argv):
    ap = argparse.ArgumentParser(prog="s-translator", description=__doc__.split("\n\n", 1)[1],
                                 epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", metavar="INPUT",
                    help="a .cbz or .zip file, a folder of page images, or image files")
    g = ap.add_argument_group("quality and translation")
    g.add_argument("-q", "--quality", action="store_true",
                   help="quality mode: text over artwork is removed with FLUX.2-klein, the best result, several "
                        "times slower. Default: fast mode (LaMa); text in balloons is removed the same way in both")
    g.add_argument("--flux-steps", type=int, choices=[3, 4], default=4, metavar="N",
                   help="with -q: FLUX's steps per region, 4 (default) or 3. 3 takes a fifth less time per region "
                        "(about a sixth of a long chapter); a small drawing right beside the text can come out "
                        "smeared")
    g.add_argument("--offline", action="store_true",
                   help="translate with the local Hy-MT2-7B instead of DeepSeek: no internet needed, slower, "
                        "weaker on damaged text")
    g.add_argument("--think", action="store_true",
                   help="DeepSeek's thinking mode: repairs more damaged OCR text, about 5 times slower to translate "
                        "(not with --offline)")
    g.add_argument("--about", metavar="TEXT", default="",
                   help="one line about the series for the translator (genre, who is who)")
    g.add_argument("--to", metavar="CODE", default="en", choices=list(languages.LANGS),
                   help="the language to translate into (default en): " + ", ".join(
                       f"{c} {x.name}" for c, x in languages.LANGS.items()))
    g.add_argument("--names", metavar="FILE",
                   help='a JSON glossary {"source name": "English name"} so names stay the same in every '
                        "chapter; each chapter adds the names it used that the glossary lacks (not to the examples "
                        "in app/glossaries/)")
    o = ap.add_argument_group("output")
    o.add_argument("-o", "--out", metavar="FILE", help="the output file (only with one chapter)")
    o.add_argument("--out-dir", metavar="DIR", help="save the translations in DIR instead of next to the inputs")
    o.add_argument("--force", action="store_true",
                   help="translate again even if the output exists (and take *.en.cbz inputs too)")
    p = ap.add_argument_group("privacy and housekeeping")
    p.add_argument("--private", action="store_true",
                   help="keep page names and text off the screen: page numbers and counts only (the stages' "
                        "own output goes to the job's private.log)")
    p.add_argument("--discard-job", action="store_true",
                   help=f"delete the job folder (the pages as read and erased) as soon as the chapter is done; by "
                        f"default it is kept for {KEEP_DAYS} days")
    p.add_argument("--verbose", action="store_true", help="show the pipeline's own output instead of the progress line")
    a = ap.add_argument_group("advanced")
    a.add_argument("--workers", type=int, help="lettering processes (default: from free RAM)")
    a.add_argument("--vram", type=float, default=10.0, help="PyTorch's VRAM ceiling in GB (default: 10)")
    a.add_argument("--jobs-dir", metavar="DIR", default="~/s-translator-jobs/cli",
                   help="where the jobs are kept (default: ~/s-translator-jobs/cli)")
    args = ap.parse_args(argv)
    if runtime_os.WINDOWS:  # cmd.exe and PowerShell pass wildcards to native programs verbatim
        expanded = []
        for x in args.inputs:
            if "*" in x or "?" in x:
                matches = glob.glob(os.path.expanduser(x).replace("[", "[[]"))
                expanded.extend(sorted(matches, key=os.path.normcase) or [x])
            else:
                expanded.append(x)
        args.inputs = expanded
    if args.out and args.out_dir:
        ap.error("use -o or --out-dir, not both")
    if args.think and args.offline:
        ap.error("--think is DeepSeek's thinking mode; it doesn't apply to --offline")
    if (why := languages.LANGS[args.to].problem(args.offline)):  # (offline, its font, FriBiDi: before any work)
        ap.error(why)
    if args.flux_steps != 4 and not args.quality:
        ap.error("--flux-steps is quality mode's setting; use it with -q")
    return args


def scan(inputs, force, private=False):
    """(chapters, skipped, problems). chapters: [(label, [paths], output name stem, folder the output goes in)], one
    per archive or folder and one for the loose image files, in the order given; skipped: a message for each input
    that looks like a translation; problems: one for each unusable input. Also used by the desktop app (gui.py)."""
    out, loose, at, skipped, problems = [], [], None, [], []
    for k, x in enumerate(inputs, 1):
        p = Path(x).expanduser().resolve()
        x = f"input {k}" if private else x  # private: no file or folder names on screen
        if not p.exists():
            problems.append(f"{x}: not found")
        elif p.is_dir():
            if not any(f.suffix.lower() in IMAGE_EXT for f in p.iterdir() if f.is_file()):
                problems.append(f"{x}: no page images in this folder")
            else:
                out.append((p.name, [p], p.name, p.parent))
        elif p.suffix.lower() in (".cbz", ".zip"):
            if (code := languages.own_code(p)) and not force:
                skipped.append(f"skipped {x if private else p.name}: it looks like a translation (*.{code}.cbz; "
                               "--force translates it anyway)")
                continue
            if not zipfile.is_zipfile(p):
                problems.append(f"{x}: not a readable CBZ/ZIP")
            else:
                out.append((p.name, [p], p.stem, p.parent))
        elif p.suffix.lower() in IMAGE_EXT:
            at = len(out) if at is None else at
            loose.append(p)
        elif p.suffix.lower() == ".pdf":
            problems.append(f"{x}: PDF isn't supported yet (convert it to images or a CBZ)")
        else:
            problems.append(f"{x}: not a CBZ/ZIP, a folder or an image ({', '.join(sorted(IMAGE_EXT))})")
    if loose:
        d = loose[0].parent
        out.insert(at, (f"{len(loose)} image{'s' if len(loose) > 1 else ''} in {d.name}", loose, d.name, d))
    return out, skipped, problems


def chapters(inputs, force, private=False):
    """scan() for the command: what it skipped is printed, and unusable inputs end the run before anything starts."""
    out, skipped, problems = scan(inputs, force, private)
    for msg in skipped:
        print(msg)
    if problems:
        sys.exit("s-translator: " + "\n  ".join(["nothing was started:"] + problems))
    return out


def output_path(stem, folder, out=None, out_dir=None, target="en"):
    """Where a chapter's translation is saved: -o FILE, else <stem>.<target>.cbz (<stem>.en.cbz, <stem>.fr.cbz) in
    --out-dir or next to the input."""
    if out:
        return Path(out).expanduser().resolve()
    return (Path(out_dir).expanduser().resolve() if out_dir else folder) / f"{stem}{languages.suffix(target)}.cbz"


def job_mode(mode, flux_steps=4, target="en"):
    """The mode as a job folder is named for it: fast, quality, or quality3 (quality with FLUX in 3 steps: its
    erased pages are not the 4-step job's, so each keeps its own folder); another language than English adds its
    code (fast-fr): a job holds one language's translation, fixes and names."""
    base = f"quality{flux_steps}" if mode == "quality" and flux_steps not in (4, None) else mode
    return base if (target or "en") == "en" else f"{base}-{target}"


def job_dir(jobs, label, paths, mode, private):
    """A chapter's job folder: <name>-<checksum of the input>-<mode> (job_mode: fast and quality jobs of a chapter
    are kept apart; private: no name)."""
    tag = "job" if private else "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]
    return Path(jobs) / f"{tag}-{sha256_of(paths)[:12]}-{mode}"


def read_status(job, since):
    """The pipeline's status.json for this run (written after `since`), or None (not written yet, or left by an
    earlier run of the same job)."""
    try:
        st = json.loads((job / "status.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return st if st.get("t0", 0) >= since else None


def fmt_min(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


GPU_PHASES = ("starting", "reading", "reading Korean/Chinese", "erasing", "reading and erasing")


class Pace:
    """The share of a chapter done and an estimate of the time left, from the pipeline's status.json and this run's
    own pace on the GPU, which does most of the work. For the progress line and the desktop app (gui.py)."""
    def __init__(self, mode, offline, think=False):
        self.mode, self.offline = mode, offline
        self.mt_s = HYMT_S_PER_PAGE if offline else DS_S_PER_PAGE[think]
        self.start, self.gpu_end = None, None

    def update(self, st, now=None):
        """(fraction done, seconds left or None) for one reading of status.json."""
        now = time.time() if now is None else now
        n, phase = max(1, st["pages"]), st["phase"]
        live = max(1, n - st["failed"])  # a failed page gets no more marks
        k = ERASE_PER_READ[self.mode]
        gpu = min(st["read"], live) + k * min(st["erase"], live)
        total = live * (1 + k)
        if self.start is None:
            self.start = (gpu, now)  # resumed work doesn't count towards this run's pace
        frac = 0.75 * gpu / total + 0.1 * min(1, st["translate"] / live) + 0.15 * min(1, st["lettered"] / live)
        left = None
        if phase not in GPU_PHASES:  # translating (with reused pages, or the local translator), lettering, writing
            self.gpu_end = self.gpu_end or now
            tail = TAIL_S_PER_PAGE * live + self.mt_s * max(0, live - st["translate"])
            left = max(0.0, tail - (now - self.gpu_end))
        elif gpu - self.start[0] >= max(2, 0.05 * total):
            pace = (now - self.start[1]) / (gpu - self.start[0])
            left = pace * (total - gpu) + TAIL_S_PER_PAGE * live + (HYMT_S_PER_PAGE * live if self.offline else 0)
        if phase == "done":
            frac, left = 1.0, None
        return frac, left


class ProgressLine:
    """One line, redrawn in place: a bar, the phase, the pages done per step, the time so far and an estimate of
    the time left (Pace). Everything comes from the pipeline's status.json."""
    def __init__(self, label, job, mode, offline, think=False):
        self.label, self.job = label, job
        self.pace = Pace(mode, offline, think)
        self.t0 = time.time()
        self.tty = sys.stdout.isatty()
        self.last_plain = None

    def draw(self, final=False):
        el = time.time() - self.t0
        st = read_status(self.job, self.t0 - 1)
        if st is None:
            phase, text, frac = "starting", f"starting  {fmt_min(el)}", 0.0
        else:
            n, phase = max(1, st["pages"]), st["phase"]
            frac, left = self.pace.update(st)
            text = (f"{phase}  read {st['read']}/{n}  erased {st['erase']}/{n}  translated {st['translate']}/{n}  "
                    f"lettered {st['lettered']}/{n}" + (f"  {st['failed']} failed" if st["failed"] else "")
                    + f"  {fmt_min(el)}"
                    + (f"  ~{max(1, round(left / 60))} min left" if left is not None and not final else "")
                    + ("  (loading the models)" if phase == "starting" else ""))
        if not self.tty:  # a log file gets one line per phase, not a bar
            if phase != self.last_plain:
                print(f"  {self.label}: {text}", flush=True)
                self.last_plain = phase
            return
        width = shutil.get_terminal_size((100, 20)).columns
        bar = int(round(16 * min(1.0, frac)))
        line = f"  {'█' * bar}{'░' * (16 - bar)} {int(100 * min(1.0, frac)):3d}%  {text}"
        line = line[:width - 1]
        line = line.ljust(width - 1) if runtime_os.WINDOWS else line + "\x1b[K"
        print("\r" + line, end="" if not final else "\n", flush=True)

    def newline(self):  # before a message, so it doesn't land on the progress line
        if self.tty:
            print()


def names_line(n):
    """What a chapter says when it added names to its glossary (a count: the names are page text; chapters.py reads
    it for the desktop and web apps)."""
    return f"{n} new name{'s' if n > 1 else ''} added to the names glossary"


def summary(job):
    try:
        sm = json.loads((job / "timing.json").read_text(encoding="utf-8-sig"))["summary"]
        pages = json.loads((job / "job.json").read_text(encoding="utf-8-sig"))["pages"]
    except (OSError, ValueError, KeyError):
        return None, []
    num = {p["stem"]: i for i, p in enumerate(pages, 1)}
    fails = [f"page {num.get(s, '?')}: kept untranslated ({why})"
             for s, why in sorted(sm.get("failed", {}).items(), key=lambda kv: num.get(kv[0], 0))]
    return sm, fails


def run_chapter(i, total, label, paths, out, args, say):
    cancelled = getattr(args, "cancelled", lambda: False)
    mode = "quality" if args.quality else "fast"
    translator = "hymt" if args.offline else "deepseek"
    jobs = Path(args.jobs_dir).expanduser().resolve()  # the pipeline runs in app/: never a relative path
    job = job_dir(jobs, label, paths, job_mode(mode, args.flux_steps, args.to), args.private)
    shown = f"chapter {i}" if args.private else label  # private: no file or folder names on screen
    how = "Hy-MT2, offline" if args.offline else "DeepSeek, thinking" if args.think else "DeepSeek"
    say(f"[{i}/{total}] {shown} ({mode} mode{', FLUX in 3 steps' if args.flux_steps == 3 else ''}, {how})")
    cmd = [str(PY), *runtime_os.PY_FLAGS, str(PIPELINE), *map(str, paths), "--job", str(job), "-o", str(out),
           "--mode", mode, "--translator", translator, "--vram", str(args.vram)]
    cmd += ["--flux-steps", str(args.flux_steps)] if args.flux_steps != 4 else []
    cmd += ["--think"] if args.think else []
    cmd += ["--to", args.to] if args.to != "en" else []
    cmd += [f"--about={args.about}"] if args.about else []  # (as one argument: the text may start with -)
    cmd += ["--names", str(Path(args.names).expanduser().resolve())] if args.names else []
    cmd += ["--private"] if args.private else []
    cmd += ["--workers", str(args.workers)] if args.workers else []
    jobs.mkdir(parents=True, exist_ok=True)
    log = jobs / f"{job.name}.console.log"

    def run(c):
        """The pipeline in its own session (Ctrl-C reaches only this command, which then stops it; its servers
        and workers die with it), watched until it exits. It makes, or without --resume clears, its folder."""
        if cancelled():
            raise Stop()
        with open(log, "a", encoding="utf-8") as con:
            con.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(x for x in c if x.startswith('--re'))}\n")
            con.flush()
            kw = {} if args.verbose else {"stdout": con, "stderr": subprocess.STDOUT}
            proc = runtime_os.popen(c, cwd=ROOT, preexec_fn=die_with_parent, start_new_session=True, **kw)
            bar = None if args.verbose else ProgressLine(shown, job, mode, args.offline, args.think)
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise Stop()
                    if bar:
                        bar.draw()
                    time.sleep(0.5)
            except Stop:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if bar:
                    bar.newline()
                raise
            if bar:
                bar.draw(final=True)
            return proc.returncode

    with GpuLock(say, stopped=cancelled):
        # decided only now: while this command waited for the GPU, another may have made or finished this job
        resume = (job / "job.json").exists()
        finished = (job / "progress" / "_complete").exists()
        if finished:
            when = time.strftime("%Y-%m-%d", time.localtime((job / "progress" / "_complete").stat().st_mtime))
            say(f"  reusing the pages read and erased on {when}; translating again")
        elif resume:
            say("  resuming where it stopped")
        # A Windows reader can deny replacement. An uncaught exception also returns 1 (like a partial
        # translation), so don't report an old file as newly written or discard a recoverable cache.
        try:
            before = output_stamp(out)
        except OSError:
            say("  FAILED: cannot inspect the existing output. Close it in other programs and retry.")
            return 2
        with system_log(jobs / f"{job.name}.sys"):
            # a finished chapter run again gets a new translation (--retranslate)
            code = run(cmd + (["--resume"] if resume else []) + (["--retranslate"] if finished else []))
            if code == 3:  # the job folder holds another eraser or private setting: this chapter starts over
                say("  the job folder holds other settings: starting this chapter over")
                code = run(cmd)
        try:
            published = output_stamp(out) if code in (0, 1) else None
        except OSError:
            published = None
    sm, fails = summary(job)
    if published is not None and published != before:
        kept = sm["kept_untranslated"] if sm else 0
        where = shown if args.private else str(out)
        details = (f"  ({sm['pages']} page{'s' if sm['pages'] != 1 else ''}, {sm['total_s'] / 60:.1f} min"
                   + (f", {kept} kept untranslated" if kept else "") + ")") if sm else ""
        say(f"  done: {where}{details}")
        for f in fails:
            say(f"    {f}")
        if sm and sm.get("names_added"):
            say(f"    {names_line(sm['names_added'])}")
        if args.discard_job and not discard(job):
            say("  the job folder is busy or could not be removed; it was kept")
        return 1 if kept or code == 1 else 0
    if code == dml_runtime.FAILED:
        say(f"  FAILED: {dml_runtime.recovery()}")
        return code
    if code == 5:  # over pipeline.LIMITS (a ZIP bomb, a giant page...): retrying won't help
        reason = next((ln for ln in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines())
                       if ln.startswith("INPUT REFUSED")), "INPUT REFUSED") if log.exists() else "INPUT REFUSED"
        say(f"  REFUSED: {reason.removeprefix('INPUT REFUSED: ')}. Nothing was translated.")
        return 2
    if code == 2 and (why := last_refusal(log)):  # (a raw where the translation goes, a folder that can't take it)
        say(f"  REFUSED: {why}" + ("" if why.endswith(".") else "."))
        return 2
    reason = "no new archive published; close any open copy" if code in (0, 1) else f"pipeline exit {code}"
    say(f"  FAILED ({reason}); run the same command again to retry from where it stopped. Log: {log}")
    if not args.private and log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]:
            say(f"    | {line}")
    return 2


def discard(job):
    """Pruning precedes the GPU lock; never tear down another pipeline's or editor's live cache."""
    lock_path = job.with_name(job.name + ".lock")
    try:
        with lock_path.open("a+b") as f:
            runtime_os.lock(f, blocking=False)
            lock_path.touch()  # defer orphan cleanup in case another process is already waiting
            shutil.rmtree(job, ignore_errors=True)
            if job.exists():
                return False
            shutil.rmtree(job.with_name(job.name + ".sys"), ignore_errors=True)
            with contextlib.suppress(PermissionError):  # another Windows reader may still hold the log
                job.with_name(job.name + ".console.log").unlink(missing_ok=True)
    except OSError:
        return False
    # Don't unlink a lock while another process could already be waiting on its handle. Orphan cleanup
    # below removes yesterday's unused locks and logs.
    return True


def du(d):
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def prune(jobs):
    """Finished jobs not used for KEEP_DAYS go, then the oldest until the rest fit in KEEP_GB; jobs that never
    finished go after STALE_DAYS without moving; sensor logs and console logs whose job is gone go after a day.
    Returns how many job folders were deleted."""
    if not jobs.is_dir():
        return 0
    now, done, gone = time.time(), [], 0
    for d in jobs.iterdir():
        if not d.is_dir() or d.name.endswith(".sys") or not (d / ".pipeline-job").exists():
            continue
        mark = d / "progress" / "_complete"
        if mark.exists():
            if now - mark.stat().st_mtime > KEEP_DAYS * 86400:
                gone += int(discard(d))
            else:
                done.append((mark.stat().st_mtime, d))
        else:
            moved = max((f.stat().st_mtime for f in (d, d / "progress", d / "status.json") if f.exists()))
            if now - moved > STALE_DAYS * 86400:
                gone += int(discard(d))
    sizes = {d: du(d) for _, d in done}
    total = sum(sizes.values())
    for _, d in sorted(done):
        if total <= KEEP_GB * 2**30:
            break
        if discard(d):
            total -= sizes[d]
            gone += 1
    for f in jobs.iterdir():  # logs left by jobs that are gone (or never got a folder)
        base = next((f.name[:-len(x)] for x in (".sys", ".console.log", ".lock") if f.name.endswith(x)), None)
        if base and not (jobs / base).exists() and now - f.stat().st_mtime > 86400:
            with contextlib.suppress(PermissionError):  # open Windows handles cannot be unlinked
                shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink(missing_ok=True)
    return gone


def main(argv):
    try:
        with runtime_os.stop_event() as cancelled:
            return _main(argv, cancelled)
    except (Stop, Stopped):
        print("stopped. Run the same command again to continue where it stopped.", flush=True)
        return 130


def _main(argv, cancelled):
    args = parse(argv)
    args.cancelled = cancelled
    gone = prune(Path(args.jobs_dir).expanduser().resolve())
    if gone:
        print(f"removed {gone} old job folder{'s' if gone > 1 else ''} (finished more than {KEEP_DAYS} days ago, "
              f"or stopped more than {STALE_DAYS} days ago)")
    todo = chapters(args.inputs, args.force, args.private)
    if args.out and len(todo) > 1:
        sys.exit("s-translator: -o names one output file; with several chapters use --out-dir")
    plan, outs, clash, over = [], {}, [], []
    # Only a marked output of another chapter may be ignored in a forced batch. A suffix alone (including
    # legacy unmarked English outputs) isn't proof that an explicitly supplied input can be replaced.
    made = {}
    for i, (_, _, stem, folder) in enumerate(todo):
        out = output_path(stem, folder, args.out, args.out_dir, args.to).resolve()
        made.setdefault(out, set()).add(i)
    kept = []
    for i, c in enumerate(todo):
        label, paths, _, _ = c
        source = Path(paths[0]).resolve() if len(paths) == 1 else None
        if source is not None and made.get(source, set()) - {i} and languages.owns_output(source, args.to):
            print(f"skipped {'an input' if args.private else label}: it is the translation of another chapter given")
        else:
            kept.append(c)
    todo = kept
    given = {Path(p).resolve(): k for k, (_, paths, _, _) in enumerate(todo, 1) for p in paths}
    for k, (label, paths, stem, folder) in enumerate(todo, 1):
        name = f"chapter {k}" if args.private else label
        out = output_path(stem, folder, args.out, args.out_dir, args.to)
        if (why := languages.too_long(out)):
            over.append(f"{name}'s translation's {why} (-o names it)")
            continue
        if out.resolve() in given:  # (a raw named ch.ja.cbz beside ch.cbz going into Japanese: never written over)
            over.append(f"{name}'s translation would be written over " + (
                f"chapter {given[out.resolve()]}'s input" if args.private else str(out))
                        + " (--out-dir puts it in another folder, -o names it)")
            continue
        if out in outs:
            if outs[out][1] == paths:
                continue  # the same chapter given twice
            clash.append(f"{outs[out][0]} and {name} would both be saved as "
                         + (f"chapter {outs[out][2]}'s output" if args.private else str(out)))
            continue
        outs[out] = (name, paths, k)
        if languages.stranger(out, args.to):  # (a raw named like the translation: never written over, --force or not)
            print(f"skipped {name}: " + ("its translation's file" if args.private else out.name) + " is there and "
                  "isn't one of our translations (a chapter of its own?): --out-dir or -o puts the translation elsewhere")
            continue
        if out.exists() and not args.force:
            print(f"skipped {name}: " + ("its output exists" if args.private else f"{out.name} exists")
                  + " (--force translates it again, reusing the pages already read and erased)")
            continue
        plan.append((label, paths, out))
    if clash or over:
        sys.exit("s-translator: nothing was started:\n  " + "\n  ".join(over + clash)
                 + ("\n  (translate them in separate runs, or with --out-dir to different folders)" if clash else ""))
    if not plan:
        return 0

    def say(msg):
        print(msg, flush=True)

    def stop(signum, frame):
        raise Stop()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if runtime_os.WINDOWS:
        signal.signal(signal.SIGBREAK, stop)
    worst = 0
    for i, (label, paths, out) in enumerate(plan, 1):
        if cancelled():
            raise Stop()
        out.parent.mkdir(parents=True, exist_ok=True)
        code = run_chapter(i, len(plan), label, paths, out, args, say)
        if code == dml_runtime.FAILED:  # Later chapters need the same device.
            return code
        worst = max(worst, code)
    if len(plan) > 1:
        say(f"{len(plan)} chapters: " + ("all translated" if worst == 0 else
                                         "some pages kept untranslated" if worst == 1 else "some chapters failed"))
    return worst


if __name__ == "__main__":
    runtime_os.configure_utf8()
    runtime_os.protect_children(os.environ.get("S_TRANSLATOR_STOP_ID"))
    sys.exit(main(sys.argv[1:]))
