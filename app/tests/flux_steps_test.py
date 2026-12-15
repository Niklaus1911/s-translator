"""Quality mode's quicker setting, --flux-steps 3 (FLUX in 3 steps instead of 4): the command and the pipeline take it
only with FLUX, it reaches the eraser, a 3-step job has its own folder, and a job made with one step count is never
resumed with the other (exit 3), while jobs from before the option resume as 4-step jobs. No GPU job: the pipeline
is stopped right after it has compared the options. Run from app/:
  .venv/bin/python -I tests/flux_steps_test.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cli  # noqa: E402
import pipeline  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


class Reached(Exception):
    """The pipeline got past the options check (it would now load the models)."""


def exit_of(fn, *args):
    """What fn ends with: an exit status, "reached" or None."""
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            fn(*args)
    except SystemExit as e:
        return e.code
    except Reached:
        return "reached"
    return None


def main():
    # the command
    expect("the command refuses --flux-steps without -q", exit_of(cli.parse, ["ch.cbz", "--flux-steps", "3"]) == 2)
    expect("the command takes -q --flux-steps 3", cli.parse(["-q", "--flux-steps", "3", "ch.cbz"]).flux_steps == 3)
    expect("the command's default is 4 steps", cli.parse(["-q", "ch.cbz"]).flux_steps == 4)
    modes = (cli.job_mode("quality", 3), cli.job_mode("quality"), cli.job_mode("fast", 3))
    expect("job folders: quality3 apart from quality, fast unchanged", modes == ("quality3", "quality", "fast"))
    # the eraser
    import erase
    expect("the eraser gets the steps", (erase.art_eraser("flux", 3).steps, erase.art_eraser("flux").steps) == (3, 4))
    expect("LaMa has none", erase.art_eraser("lama", 3) is None)
    # the pipeline: stopped where it would start the job's clock, after the options are compared
    def stop():
        raise Reached
    pipeline.Clock = stop
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pages = tmp / "ch"
        pages.mkdir()
        Image.new("RGB", (64, 64), "white").save(pages / "001.png")
        sha = pipeline.sha256_of([str(pages)])

        def job(name, options):
            j = tmp / name
            (j / "progress").mkdir(parents=True)
            (j / ".pipeline-job").touch()
            base = {"translator": "deepseek", "think": False, "about": "", "format": "same", "private": False,
                    "names": None, "script": None}
            page = {"stem": "001", "name": "001.png", "ext": ".png", "file": "001.png"}
            (j / "job.json").write_text(json.dumps({"sha256": sha, "options": base | options,
                                                     "revs": pipeline.STEP_REVS, "pages": [page]}))
            return ["--job", str(j), "--resume", str(pages)]

        run = lambda *a: exit_of(pipeline.main, list(a))
        expect("the pipeline refuses --flux-steps in fast mode",
               run(str(pages), "--job", str(tmp / "x"), "--flux-steps", "3") == 2)
        old_q = job("old_quality", {"art": "flux"})      # made before the option: FLUX ran 4 steps
        expect("a job from before the option resumes as a 4-step job", run(*old_q, "--mode", "quality") == "reached")
        expect("...and isn't resumed with 3 steps (exit 3)", run(*old_q, "--mode", "quality", "--flux-steps", "3") == 3)
        q3 = job("quality3", {"art": "flux", "flux_steps": 3})
        expect("a 3-step job resumes with 3 steps", run(*q3, "--mode", "quality", "--flux-steps", "3") == "reached")
        expect("...and isn't resumed with 4 (exit 3)", run(*q3, "--mode", "quality") == 3)
        old_f = job("old_fast", {"art": "lama"})
        expect("a fast job from before the option resumes", run(*old_f) == "reached")
        new_f = job("fast", {"art": "lama", "flux_steps": None})
        expect("a fast job resumes", run(*new_f) == "reached")
        # A change of glyph backend invalidates the read step in place (see dml_runtime_test).
        from unittest.mock import patch
        with patch.object(pipeline.dml_runtime, "requested", return_value=True):
            expect("a CPU job can switch to DirectML without starting over", run(*new_f) == "reached")
            dml = job("fast_dml", {"art": "lama", "flux_steps": None, "glyph": "directml"})
            expect("a DirectML job resumes with DirectML", run(*dml) == "reached")
        with patch.object(pipeline.dml_runtime, "requested", return_value=False):
            expect("a DirectML job can switch back to CPU without starting over", run(*dml) == "reached")
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
