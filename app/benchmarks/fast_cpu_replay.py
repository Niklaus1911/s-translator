"""Replay just Fast's CPU path on the four public pages. No model inference or provider calls.
From app/: .venv/bin/python -I benchmarks/fast_cpu_replay.py --capture JOB --before OLD/app --after NEW/app
See results/fast_cpu_replay.md for the capture layout, limits and comparison procedure.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STEMS = ("pc_e06p01", "pc_e06p02", "pc_e06p04", "pc_e37p02")
INFO = b"<ComicInfo/>"


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(capture, dest):
    """Take only the public sample's stage files, never the job's script, edits or settings."""
    import numpy as np
    from PIL import Image

    source, script = read(ROOT / "sample_script.json"), {}
    for d in ("detect", "erase", "crops"):
        (dest / d).mkdir()
    with zipfile.ZipFile(dest / "input.cbz", "w") as z:
        for stem in STEMS:
            name = stem + ".jpg"
            sample = "zh" if stem.startswith("pc_e06") else "color"
            data = (capture / "pages" / name).read_bytes()
            if data != (ROOT.parent / "samples" / sample / "pages" / name).read_bytes():
                raise ValueError(f"not the bundled page: {name}")
            z.writestr(zipfile.ZipInfo(name), data)  # fixed timestamps for the input hash
            for ext in ("json", "masks.npz", "glyphs.png"):
                f = Path("detect") / f"{stem}.{ext}"
                shutil.copyfile(capture / f, dest / f)
            det = read(dest / "detect" / (stem + ".json"))
            f = Path("erase") / (stem + ".regions.json")
            shutil.copyfile(capture / f, dest / f)
            with Image.open(capture / "erase" / (stem + ".ours.png")) as im:
                if (det["page"] != name or det["size"] != [2481, 3503]
                        or list(im.size) != det["size"] or im.mode != "RGB"):
                    raise ValueError(f"incompatible detection or erasure: {name}")
                np.save(dest / "erase" / (stem + ".npy"), np.asarray(im), allow_pickle=False)

            src, dst = capture / "crops" / stem, dest / "crops" / stem
            dst.mkdir()
            for file in ("boxes.json", "ocr_routed.json"):
                shutil.copyfile(src / file, dst / file)
            ocr = read(dst / "ocr_routed.json")
            files = {b["file"] for b in read(dst / "boxes.json")}
            for file in files:
                if not re.fullmatch(r"[0-9]+\.png", file):
                    raise ValueError(f"unexpected crop name for {stem}")
                shutil.copyfile(src / file, dst / file)
            blocks = []
            for block in source[stem]["blocks"]:
                if not set(block["files"]) <= (files & ocr.keys()):
                    raise ValueError(f"capture doesn't match the sample script: {stem}")
                text = " ".join(ocr[f].get("text", "") for f in block["files"])
                blocks.append({"src": text, **block})
            script[stem] = {"lang": "en", "blocks": blocks, "skipped": source[stem].get("skipped", [])}
        z.writestr(zipfile.ZipInfo("ComicInfo.xml"), INFO)
    (dest / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=1))


def fingerprint(dest):
    files = [(str(p.relative_to(dest)), sha(p.read_bytes())) for p in sorted(dest.rglob("*")) if p.is_file()]
    return sha(json.dumps(files).encode())


def verify(job, src, workers, resume):
    import numpy as np
    from PIL import Image

    timing = read(job / "timing.json")
    s = timing["summary"]
    assert s["resumed"] == resume and s["workers"] == workers and s["pages"] == len(STEMS)
    assert not (s["failed"] or s["retried"] or s["kept_untranslated"] or s["usage"]["requests"])
    assert (job / "progress/_complete").is_file()
    script = read(src / "script.json")
    assert read(job / "translation.json") == script
    for step in ("letter measure", "letter final"):
        assert sum(t["step"] == step for t in timing["spans"]) == len(STEMS), step

    # Ignore ZIP timestamps and PNG compression, not archive order, bytes or erased pixels.
    with zipfile.ZipFile(job.parent / "test.en.cbz") as z:
        assert z.namelist() == [stem + ".jpg" for stem in STEMS] + ["ComicInfo.xml"]
        assert z.read("ComicInfo.xml") == INFO
        results = [("comment", sha(z.comment))] + [(f.filename, sha(z.read(f))) for f in z.infolist()]
    layouts = [job / "letter" / (stem + ".layout.json") for stem in STEMS]
    assert sorted((job / "letter").glob("*.layout.json")) == layouts
    for stem, p in zip(STEMS, layouts):
        assert len(read(p)) == len(script[stem]["blocks"]), stem
    for f in layouts + sorted(job.glob("translation*.json")):
        results.append((f.name, sha(f.read_bytes())))
    erased = 0
    for stem in STEMS:
        f = job / "erase" / (stem + ".ours.png")
        erased += f.stat().st_size
        with Image.open(f) as im:
            rgb = np.load(src / "erase" / (stem + ".npy"), mmap_mode="r", allow_pickle=False)
            assert im.mode == "RGB" and np.array_equal(np.asarray(im), rgb), stem
    return sha(json.dumps(results).encode()), erased


def row(app, src, pair, workers, resume):
    job = pair / "job"
    assert job.exists() == resume
    os.environ.update(BENCH_OUT=str(job), PAGES_DIR=str(job / "pages"))
    sys.path.insert(0, str(app))
    import pipeline

    if not resume:
        import erase
        import numpy as np
        from PIL import Image
        options = getattr(erase, "cache_png_options", lambda frame: {})  # before the cache change

    class Replay:
        def __init__(self, art, job, *args):
            assert not resume and art == "lama"
            self.job, self.flux = job, None
            self.prof, self.vram, self.vram_step = {}, {}, {}

        def read(self, clock, stem, path, **kwargs):
            (self.job / "detect").mkdir(exist_ok=True)
            for f in (src / "detect").glob(stem + ".*"):
                shutil.copyfile(f, self.job / "detect" / f.name)
            shutil.copytree(src / "crops" / stem, self.job / "crops" / stem)

        def erase_one(self, clock, stem, **kwargs):
            dest = self.job / "erase"
            dest.mkdir(exist_ok=True)
            frame = np.load(src / "erase" / (stem + ".npy"), allow_pickle=False)
            Image.fromarray(frame).save(dest / (stem + ".ours.png"), **options(frame))
            shutil.copyfile(src / "erase" / (stem + ".regions.json"), dest / (stem + ".regions.json"))

        def drop_server(self):
            pass

        def close(self):
            pass

    pipeline.GpuLane = Replay
    args = [str(src / "input.cbz"), "--mode", "fast", "--workers", str(workers), "--script",
            str(src / "script.json"), "--format", "same", "--job", str(job), "-o", str(pair / "test.en.cbz")]
    with contextlib.redirect_stdout(io.StringIO()) as log:
        start = time.perf_counter()
        code = pipeline.main(args + (["--resume"] if resume else []))
        wall = time.perf_counter() - start
    if code:
        raise RuntimeError(log.getvalue()[-1500:])
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024  # Linux KiB
    digest, size = verify(job, src, workers, resume)
    print(json.dumps([wall, rss, size, digest]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True, type=Path, help="trusted sample job (read only)")
    ap.add_argument("--before", required=True, type=Path, help="A: trusted baseline app directory")
    ap.add_argument("--after", required=True, type=Path, help="B: trusted candidate app directory")
    ap.add_argument("--smoke", action="store_true", help="A then B with one worker; no benchmark medians")
    a = ap.parse_args()
    apps = {"A": a.before.resolve(), "B": a.after.resolve()}
    if not all((app / "pipeline.py").is_file() for app in apps.values()):
        ap.error("both app directories must contain pipeline.py")
    os.environ.pop("PIPELINE_KILL_AT", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    (ROOT / "out").mkdir(exist_ok=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    walls, expected, n = {}, None, 0
    workers = [1] if a.smoke else [1, 2]
    with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
        src = Path(tmp)
        snapshot(a.capture, src)
        fixture = fingerprint(src)
        print("fixture SHA-256:", fixture, file=sys.stderr)
        writer.writerow(["run", "arm", "workers", "pass", "wall_s", "largest_worker_rss_mib", "erased_png_bytes"])
        for i, arm in enumerate("AB" if a.smoke else "ABBA" * 3):
            for w in (workers if i % 2 == 0 else reversed(workers)):
                with tempfile.TemporaryDirectory(dir=src) as pair:
                    for mode in ("fresh", "resume"):
                        cmd = [sys.executable, "-IB", __file__, "--row", apps[arm], src, pair, str(w), mode]
                        result = subprocess.check_output(cmd, text=True)
                        wall, rss, size, digest = json.loads(result.splitlines()[-1])
                        expected = expected or digest
                        if expected != digest:
                            raise ValueError(f"{arm}/{w}/{mode} changed output: {digest} != {expected}")
                        n += 1
                        walls.setdefault((arm, w, mode), []).append(wall)
                        writer.writerow([n, arm, w, mode, f"{wall:.6f}", f"{rss:.4f}", size])
                        sys.stdout.flush()
        if fixture != fingerprint(src):
            raise ValueError("replay inputs changed")
    print(f"{n} rows matched, output SHA-256: {expected}", file=sys.stderr)
    if not a.smoke:
        for key, values in walls.items():
            print("median", *key, f"{statistics.median(values):.3f}s", file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--row"]:
        row(*map(Path, sys.argv[2:5]), int(sys.argv[5]), sys.argv[6] == "resume")
    else:
        main()
