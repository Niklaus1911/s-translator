"""Offline OS-boundary checks (run with app's venv Python, -X utf8 -I). No GPU, models, keys or network."""
import contextlib
import io
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cli  # noqa: E402
import languages  # noqa: E402
import pipeline  # noqa: E402
import runner  # noqa: E402
import runtime_os  # noqa: E402

PY = [sys.executable, "-X", "utf8", "-I"]
FAKE = ROOT / "tests" / "fake_pipeline.py"


def archive(path, names=("章/01.png",), code=None):
    with zipfile.ZipFile(path, "w") as z:
        for i, name in enumerate(names):
            buf = io.BytesIO()
            Image.new("RGB", (120, 80), (i, 128, 99)).save(buf, "PNG")
            z.writestr(name, buf.getvalue())
        z.writestr("ComicInfo.xml", b"metadata")
        if code:
            z.comment = languages.MARK + b" " + code.encode()


def locks(root):
    path = root / "共同.lock"
    script = """import sys
sys.path.insert(0,sys.argv[1])
import runtime_os
with open(sys.argv[2], 'a+b') as f:
    try:
        runtime_os.lock(f, blocking=False)
    except BlockingIOError:
        sys.exit(7)
    runtime_os.unlock(f)
"""

    def contender():
        return subprocess.run([*PY, "-c", script, str(ROOT), str(path)], timeout=15).returncode

    with path.open("a+b") as owner:
        runtime_os.lock(owner)
        assert contender() == 7
        runtime_os.unlock(owner)
        assert contender() == 0
        runtime_os.lock(owner)
    assert contender() == 0  # also released on close
    print("ok: a second interpreter cannot enter the lock until unlock or close")


def busy_files(root):
    jobs = root / "old jobs"
    job = jobs / "ancient"
    (job / "progress").mkdir(parents=True)
    (job / ".pipeline-job").touch()
    mark = job / "progress" / "_complete"
    mark.touch()
    then = time.time() - 86400 * (cli.KEEP_DAYS + 2)
    os.utime(mark, (then, then))
    with job.with_suffix(".lock").open("a+b") as held:
        runtime_os.lock(held)
        assert cli.prune(jobs) == 0 and mark.exists()
    assert cli.prune(jobs) == 1 and not job.exists()
    if runtime_os.WINDOWS:
        inbox = root / "copying"
        inbox.mkdir()
        upload = inbox / "drawing.cbz"
        archive(upload)
        with upload.open("ab"), patch.object(runner.time, "time", return_value=time.time() + 100):
            seen = {}
            assert runner.ready_inputs(inbox, seen) == []
            assert runner.ready_inputs(inbox, seen) == [], "an in-progress upload was considered ready"
        with patch.object(runner.time, "time", return_value=time.time() + 100):
            runner.ready_inputs(inbox, seen)  # mtime may have changed on close
            assert runner.ready_inputs(inbox, seen) == [upload]
        print("ok: Windows copy handles defer inbox validation")
    print("ok: housekeeping respects live job locks")


def outputs(root):
    tmp, out = root / "発行.cbz.part", root / "発行.cbz"
    assert languages.probe(root) is None
    archive(tmp, code="ja")
    new = tmp.read_bytes()
    for code in (None, "ko"):
        archive(out, code=code)
        raw = out.read_bytes()
        try:
            languages.publish(tmp, out, "ja")
        except FileExistsError:
            pass
        else:
            raise AssertionError("an unowned file was replaced")
        assert out.read_bytes() == raw and tmp.read_bytes() == new
    archive(out, ("old.png",), code="ja")
    languages.publish(tmp, out, "ja")
    assert out.read_bytes() == new and not tmp.exists()
    assert not list(root.glob(".s-translator-*"))
    target = root / "状態.json"
    pipeline.durable_write(target, "before")
    pipeline.durable_write(target, "私の章")
    assert target.read_bytes() == "私の章".encode()
    print("ok: durable replacement, no clobber of raws or other-language outputs, and exact-marker overwrite")


def staging(root):
    source, dest = root / "[巻 1] Ä.cbz", root / "cache" / "pages"
    names = ["CON.png", "LPT2.png", "A.png", "a.png", "nested/頁.png", "た" * 160 + ".png", "q" * 300 + ".png"]
    archive(source, names)
    with patch.object(runtime_os, "WINDOWS", True):  # also exercise cache naming on case-sensitive Linux
        assert runtime_os.name_length("😀中") == 3
        with patch.object(runtime_os, "long_paths", return_value=True):
            assert not languages.too_long("中" * 246 + ".cbz")
            assert "file name" in languages.too_long("中" * 247 + ".cbz")
        # Without long paths the whole path counts: refused before any work, not when the CBZ is written
        with patch.object(runtime_os, "long_paths", return_value=False):
            deep = root / ("d" * (runtime_os.MAX_PATH - len(str(root.absolute())) - 12)) / "ch.ja.cbz"
            assert "260" in languages.too_long(deep) and not languages.too_long(root / "ch.ja.cbz")
            # Windows counts UTF-16 units: a character outside the BMP is two
            fits = root / ("d" * (runtime_os.MAX_PATH - len(str(root.absolute())) - 2))
            assert not runtime_os.path_too_long(fits) and runtime_os.path_too_long(fits.with_name(fits.name[:-1] + "😀"))
            # a short name in a deep folder: the staging names (31 characters) must fit too, not just its own
            folder = root / ("f" * (runtime_os.MAX_PATH - len(str(root.absolute())) - 32))
            assert len(str((folder / "a.ja.cbz.part").absolute())) < runtime_os.MAX_PATH and languages.too_long(folder / "a.ja.cbz")
        pages, metadata = pipeline.unpack([source], dest)
        assert metadata == pipeline.unpack_others([source]) == [("ComicInfo.xml", b"metadata")]
        assert len({p["file"].lower() for p in pages}) == len(names)
        assert all(p["stem"].upper() not in ("CON", "LPT2") and len(p["stem"]) <= 85 for p in pages)
        assert cli.parse([str(root / "[巻 1] *.cbz")]).inputs == [str(source)]
    with zipfile.ZipFile(source) as z:
        assert {p["name"] for p in pages} == set(names)
        for p in pages:
            assert (dest / p["file"]).read_bytes() == z.read(p["name"])
    source.rename(root / "closed.cbz")  # no open ZIP handles
    nested = root / "images" / "第 1 章"
    nested.mkdir(parents=True)
    (nested / "01.png").write_bytes((dest / pages[0]["file"]).read_bytes())
    folder_pages, _ = pipeline.unpack([nested.parent], root / "staged")
    assert folder_pages[0]["name"] == "第 1 章/01.png"
    print("ok: NTFS name lengths, DOS devices, case aliases, wildcard expansion and original ZIP names")


def queue(root):
    inbox = root / "inbox"
    inbox.mkdir()
    cbz = inbox / "第 9 章.cbz"
    archive(cbz)
    sidecar = cbz.with_suffix(".json")
    sidecar.write_text('{"about": "Città di 雪"}', encoding="utf-8-sig")
    assert runner.settings(root, cbz)["about"] == "Città di 雪"
    # Replace inference only; the runner starts and waits for a real isolated Python child.
    start = runtime_os.popen

    def fake(cmd, **kwargs):
        cmd = list(cmd)
        cmd[cmd.index(str(ROOT / "pipeline.py"))] = str(FAKE)
        return start(cmd, **kwargs)

    log = contextlib.nullcontext() if runtime_os.WINDOWS else patch.object(
        runner, "system_log", return_value=contextlib.nullcontext())
    with patch.object(runner, "PY", Path(sys.executable)), patch.object(runtime_os, "popen", fake), log, \
            patch.dict(os.environ, {"FAKE_S": "0"}):
        runner.run_job(root, cbz)
    assert not cbz.exists() and (root / "done" / cbz.name).exists()
    assert (root / "done" / sidecar.name).exists()
    assert (root / "outbox" / "第 9 章.report.txt").read_text(encoding="utf-8").startswith(cbz.name)
    with zipfile.ZipFile(root / "outbox" / "第 9 章.en.cbz") as z:
        assert "章/01.png" in z.namelist()
    print("ok: real queue child, Unicode output/report and BOM sidecar paired on completion")


def stale_cli(root):
    # A reader holding a Windows CBZ open can prevent atomic replacement. A Python exception is also exit 1,
    # just like success with kept pages; a pre-existing archive alone must not trigger --discard-job.
    source, out, jobs = root / "rerun.cbz", root / "rerun.en.cbz", root / "reruns"
    archive(source)
    archive(out, ["old.png"])
    previous = out.read_bytes()
    args = cli.parse([str(source), "--jobs-dir", str(jobs), "--force", "--discard-job", "--offline"])
    env = dict(HOME=str(root), USERPROFILE=str(root), FAKE_S="0", FAKE_CRASH="1")
    messages = []
    with patch.object(cli, "PY", Path(sys.executable)), patch.object(cli, "PIPELINE", FAKE), \
            patch.object(cli, "system_log", return_value=contextlib.nullcontext()), \
            patch.object(runner, "gpu_used_mb", return_value=0), patch.dict(os.environ, env), \
            contextlib.redirect_stdout(io.StringIO()):
        code = cli.run_chapter(1, 1, source.name, [source], out, args, messages.append)
        assert code == 2 and not any("done:" in msg for msg in messages), (code, messages)
        assert previous == out.read_bytes() and list(jobs.glob("*/job.json")), "lost previous CBZ or resume cache"
        # A real exit 1 with a newly published archive is still a partial success.
        os.environ.update(FAKE_CRASH="", FAKE_FAIL="1")
        code = cli.run_chapter(1, 1, source.name, [source], out, args, messages.append)
        assert code == 1 and any("done:" in msg for msg in messages), (code, messages)
        assert previous != out.read_bytes() and not list(jobs.glob("*/job.json"))
    print("ok: failed rerun keeps the previous CBZ and cache; a new partial archive still counts")


def windows_stop(root):
    assert runtime_os.win_native.available_gb() >= 0 and pipeline._rss_gb() > 0
    # Hold a real parent-process handle so the check also works after its numeric PID becomes reusable.
    with subprocess.Popen([*PY, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as parent:
        with patch.dict(os.environ, S_TRANSLATOR_PARENT_PID=str(parent.pid), S_TRANSLATOR_STOP_ID=secrets.token_hex(16)):
            with runtime_os.stop_event() as cancelled:
                assert not cancelled()
                parent.communicate(timeout=10)
                assert cancelled()
    source, jobs = root / "停止.cbz", root / "cli jobs"
    archive(source)
    cmd = [*PY, str(ROOT / "cli.py"), "--jobs-dir", str(jobs), "--private", "--offline", str(source)]
    env = dict(os.environ, HOME=str(root), USERPROFILE=str(root), S_TRANSLATOR_PIPELINE=str(FAKE),
               S_TRANSLATOR_PARENT_PID=str(os.getpid()), FAKE_S="30")
    # Exercise cancellation both while blocked on the GPU lock and during inference, then an unresponsive
    # interpreter. PIDs are intentionally not used: a venv launcher may own the nominal child PID.
    for how in ("waiting", "running", "forced"):
        token = secrets.token_hex(16)
        env["S_TRANSLATOR_STOP_ID"] = token
        transcript = root / f"cli-{how}.log"
        with contextlib.ExitStack() as stack:
            if how == "waiting":
                d = root / "s-translator-jobs"
                d.mkdir(exist_ok=True)
                runtime_os.lock(stack.enter_context((d / "gpu.lock").open("a+b")))
            elif how == "forced":
                next(jobs.glob("*/progress/_current.gpu")).unlink()
            stream = stack.enter_context(transcript.open("wb"))
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and p.poll() is None:
                    if how == "waiting":
                        if b"waiting: another translation" in transcript.read_bytes() and runtime_os.request_stop(token):
                            break
                    elif any(jobs.glob("*/progress/_current.gpu")):
                        assert (runtime_os.terminate_job if how == "forced" else runtime_os.request_stop)(token)
                        break
                    time.sleep(0.05)
                p.wait(timeout=10)
                stdout = transcript.read_text(encoding="utf-8")
                assert p.returncode == 130, (how, p.returncode, stdout)
                assert "停止.cbz" not in stdout and not (root / "停止.en.cbz").exists()
            finally:
                if p.poll() is None:
                    runtime_os.terminate_job(token)
                    p.kill()
                    p.wait(timeout=10)
        assert not runtime_os.request_stop(token)
    env.update(FAKE_S="0", S_TRANSLATOR_STOP_ID=secrets.token_hex(16))
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0 and "resuming" in result.stdout, (result.stdout, result.stderr)
    assert (root / "停止.en.cbz").exists()
    print("ok: native CLI stop while waiting/working, forced tree shutdown, private output and successful resume")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="s-translator 雪 ") as tmp:
        base = Path(tmp)
        locks(base)
        busy_files(base)
        outputs(base)
        staging(base)
        queue(base)
        stale_cli(base)
        if runtime_os.WINDOWS:
            windows_stop(base)
    print("all passed")
