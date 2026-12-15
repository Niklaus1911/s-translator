"""Download the models s-translator runs on into app/models, exactly as app/models.json lists them: Hugging Face
repos at a fixed revision, LaMa from its release, one git repo at a fixed commit. Every file is checked by its
SHA-256 before it takes its place. Standard library only (setup.sh runs it on the venv's Python).

Safe to run again: a file already there with the right size is kept, a download cut off resumes where it stopped.

  fetch_models.py                      base, quality and offline: everything the app and the command use (~20 GB)
  fetch_models.py base quality         only these groups (all: every group)
  fetch_models.py --check              base must be there; quality and offline are reported if they aren't
  fetch_models.py --check GROUP...     these groups must be there (exit 1 if a file is missing)
  fetch_models.py --verify [GROUP...]  also re-hash the files that are there (reads every file)
  fetch_models.py --list               what each folder is for, its size, source and licence

HF_ENDPOINT=URL downloads from a Hugging Face mirror instead of huggingface.co.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "models.json"
GROUPS = {
    "base": "detection, OCR and LaMa: fast mode",
    "quality": "FLUX.2-klein on sd-server: quality mode",
    "offline": "Hy-MT2-7B: translating offline (--offline)",
    "fonts": "Noto fonts: lettering in other languages than English (--to)",
    "osor": "OSOR-SDXL: the eraser ERASE_ART=osor",
    "bench": "only the benchmarks",
}
DEFAULT = ["base", "quality", "offline", "fonts"]
UA = "s-translator-setup"
CHUNK = 1 << 20


class Fail(Exception):
    pass


def gb(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def load(groups):
    items = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [i for i in items if i["group"] in groups]


def source_url(item, name):
    if "hf" in item:
        ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        return f"{ep}/{item['hf']}/resolve/{item['rev']}/{urllib.parse.quote(name)}"
    return item["url"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          encoding="utf-8", errors="replace").stdout.strip()


def git_head(dest):
    try:
        return git("rev-parse", "HEAD", cwd=dest)
    except (OSError, subprocess.CalledProcessError):
        return None


def state(root, item, verify):
    """[(file, size, problem or None)] for one manifest item; problem is 'missing', 'partial', 'size', 'checksum'
    or, for a git source, 'missing' / 'at another commit'."""
    d = root / item["dir"]
    if "git" in item:
        if not d.exists():
            return [(item["dir"], 0, "missing")]
        head = git_head(d) if (d / ".git").exists() else None  # not the enclosing repo's HEAD
        problem = None if head == item["rev"] else "not a git checkout" if head is None else f"at {head[:7]}, not {item['rev'][:7]}"
        return [(item["dir"], 0, problem)]
    out = []
    for name, f in item["files"].items():
        p = d / name
        if not p.exists():
            part = p.with_name(p.name + ".part")
            out.append((f"{item['dir']}/{name}", f["size"], "partial" if part.exists() else "missing"))
        elif p.stat().st_size != f["size"]:
            out.append((f"{item['dir']}/{name}", f["size"], "size"))
        elif verify and sha256(p) != f["sha256"]:
            out.append((f"{item['dir']}/{name}", f["size"], "checksum"))
        else:
            out.append((f"{item['dir']}/{name}", f["size"], None))
    return out


class Progress:
    def __init__(self, label, total, have):
        self.label, self.total, self.t0, self.start = label, total, time.time(), have
        self.tty = sys.stdout.isatty()
        self.last = self.t0

    def __call__(self, have, done=False):
        now = time.time()
        if not done and now - self.last < (0.5 if self.tty else 30):
            return
        self.last = now
        rate = (have - self.start) / max(now - self.t0, 1e-3)
        line = f"  {self.label}  {100 * have / max(self.total, 1):3.0f}%  {gb(have)} of {gb(self.total)}"
        if not done:
            line += f"  {rate / 1e6:.0f} MB/s"
        if self.tty:
            print("\r" + line.ljust(100), end="\n" if done else "", flush=True)
        else:
            print(line, flush=True)


def download(url, dest, size, digest, label):
    """URL into DEST through DEST.part (resumed with a Range request), checked by size and SHA-256."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fresh = 0  # starts from scratch after a checksum mismatch
    stalls = 0  # network errors in a row without a byte of progress
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        h = hashlib.sha256()
        if have:
            with open(part, "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
        prog = Progress(label, size, have)
        before = have
        try:
            if have < size:
                headers = {"User-Agent": UA}
                if have:
                    headers["Range"] = f"bytes={have}-"
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    mode = "ab"
                    if have and r.status != 206:  # the server ignored the range: start over
                        have, h, mode = 0, hashlib.sha256(), "wb"
                    with open(part, mode) as f:
                        while chunk := r.read(CHUNK):
                            f.write(chunk)
                            h.update(chunk)
                            have += len(chunk)
                            prog(have)
                if have < size:  # a dropped connection can end the body early without an error: resume it
                    raise ConnectionError(f"the connection closed at {gb(have)} of {gb(size)}")
        except (urllib.error.HTTPError, OSError) as e:  # HTTP errors, URLError, timeouts, a dropped connection
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                raise Fail(f"{label}: {url} answered {e.code} {e.reason}")
            stalls = 0 if have > before else stalls + 1
            if stalls > 6:
                raise Fail(f"{label}: gave up after {stalls} network errors in a row ({e}); run it again to resume")
            print(f"\n  {label}: {e} (retrying)", flush=True)
            time.sleep(min(60, 2 ** stalls))
            continue
        prog(have, done=True)
        if have == size and h.hexdigest() == digest:
            os.replace(part, dest)
            return
        part.unlink()
        fresh += 1
        if fresh > 1:
            raise Fail(f"{label}: the download doesn't match its checksum twice in a row ({url})")
        print(f"  {label}: wrong size or checksum, downloading it again", flush=True)


def git_fetch(dest, repo, rev):
    """A shallow checkout of REPO at commit REV in DEST (through DEST.part)."""
    if dest.exists():
        raise Fail(f"{dest} is there but not at {rev[:7]}: move it away and run again")
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  {dest.name}: {repo} at {rev[:7]}", flush=True)
    try:
        git("init", "-q", str(tmp))
        git("remote", "add", "origin", repo, cwd=tmp)
        git("fetch", "-q", "--depth", "1", "origin", rev, cwd=tmp)
        git("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD", cwd=tmp)
    except OSError:
        raise Fail("git is needed to fetch " + repo)
    except subprocess.CalledProcessError as e:
        raise Fail(f"git {' '.join(e.cmd[1:3])} failed for {repo}: {e.stderr.strip()}")
    os.replace(tmp, dest)


def fetch(root, groups, verify):
    items = load(groups)
    todo = []
    for it in items:
        for label, size, problem in state(root, it, verify):
            if problem:
                todo.append((it, label, size, problem))
    if not todo:
        print(f"models ({', '.join(groups)}): all there")
        return
    need = 0
    for it, label, size, problem in todo:
        if "git" in it:
            continue
        p = root / label
        part = p.with_name(p.name + ".part")
        need += size - (part.stat().st_size if part.exists() and problem == "partial" else 0)
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    print(f"models ({', '.join(groups)}): {len(todo)} to fetch, {gb(need)} to download, {gb(free)} free")
    if need + 1e9 > free:
        raise Fail(f"not enough disk space in {root}: {gb(need)} to download (and 1 GB to spare), {gb(free)} free")
    for it, label, size, problem in todo:
        if "git" in it:
            git_fetch(root / it["dir"], it["git"], it["rev"])
            continue
        name = label[len(it["dir"]) + 1:]
        dest = root / label
        if problem in ("size", "checksum"):
            print(f"  {label}: {problem} wrong, downloading it again", flush=True)
            dest.unlink()
        download(source_url(it, name), dest, size, it["files"][name]["sha256"], label)
    print("models: done")


def check(root, groups, required, verify):
    """setup.sh's check lines; returns the number of problems."""
    problems = 0
    for g in groups:
        rows = [r for it in load([g]) for r in state(root, it, verify)]
        bad = [r for r in rows if r[2]]
        total = sum(r[1] for r in rows)
        if not bad:
            print(f"  ok       models: {g} ({gb(total)}; {GROUPS[g]})")
        elif g not in required and all(r[2] == "missing" for r in bad) and len(bad) == len(rows):
            setup = "setup.cmd" if os.name == "nt" else "./setup.sh"
            print(f"  note     models: {g} not downloaded ({gb(total)}; {GROUPS[g]}): {setup} --models={g}")
        else:
            problems += 1
            shown = ", ".join(f"{r[0]} ({r[2]})" for r in bad[:3]) + (f" and {len(bad) - 3} more" if len(bad) > 3 else "")
            print(f"  MISSING  models: {g}: {shown}")
    return problems


def listing():
    items = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for g in GROUPS:
        rows = [i for i in items if i["group"] == g]
        total = sum(f["size"] for i in rows for f in i.get("files", {}).values())
        print(f"{g} ({gb(total)}): {GROUPS[g]}")
        for i in rows:
            size = sum(f["size"] for f in i.get("files", {}).values())
            src = f"{i['hf']} @ {i['rev'][:7]}" if "hf" in i else f"{i['git']} @ {i['rev'][:7]}" if "git" in i else i["url"]
            print(f"  {i['dir']:<46} {gb(size) if size else '':>8}  {i['for']}")
            print(f"  {'':<46} {'':>8}  from {src}; licence: {i['license']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="groups: " + "; ".join(f"{k}: {v}" for k, v in GROUPS.items()))
    ap.add_argument("groups", nargs="*", help="base, quality, offline, fonts, osor, bench or all (default: base quality offline fonts)")
    ap.add_argument("--check", action="store_true", help="only check, download nothing")
    ap.add_argument("--verify", action="store_true", help="also re-hash the files that are there")
    ap.add_argument("--list", action="store_true", help="what each folder is for, its size, source and licence")
    ap.add_argument("--dir", type=Path, default=HERE / "models", help="the models folder (default app/models)")
    a = ap.parse_args()
    if a.list:
        return listing()
    groups = list(GROUPS) if a.groups == ["all"] else a.groups or DEFAULT
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        ap.error(f"unknown group {', '.join(unknown)}; groups: {', '.join(GROUPS)}, all")
    try:
        if a.check:
            required = set(groups) if a.groups else {"base"}
            sys.exit(1 if check(a.dir, groups, required, a.verify) else 0)
        fetch(a.dir, groups, a.verify)
    except Fail as e:
        print(f"\nFAILED: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nstopped: run it again to resume", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
