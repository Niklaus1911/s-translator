"""Install/check Windows x64 runtime files and model groups. Run via setup.cmd."""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))  # -I drops the script's directory
import fetch_models as models  # noqa: E402

TOOLS = APP / ".tools"
UV = TOOLS / "uv.exe"
CPT = APP / "models" / "_src_manga-ocr-CPT"
# CPU releases from the same commits as build_servers.sh, not the Linux HIP binaries.
SERVERS = {
    "llama-server": (
        "https://github.com/ggml-org/llama.cpp/releases/download/b11429/llama-b11429-bin-win-cpu-x64.zip",
        19398918, "1283323272b04cd07905816a597a0da810918102de958f4ff6f7bbaa70ed2efe"),
    "sd-server": (
        "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1052-f5df5f8/"
        "sd-master-f5df5f8-bin-win-cpu-x64.zip",
        18106014, "e270ea153b46229aca3db951ea96fd8f8aa3dbdf9bb3c58faa7cf4454263732a"),
}
FRIBIDI = (
    "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-fribidi-1.0.18-1-any.pkg.tar.zst",
    85961, "4837d3626349c617aaa2db3d116f9b7ea208b11644f507a6a83eab36bb3ac920")
GROUPS = tuple(models.DEFAULT)


def archive(spec, check):
    """Keep the original small, pinned archives for offline validation and repair."""
    url, size, digest = spec
    path = TOOLS / "downloads" / url.rsplit("/", 1)[-1]
    if not path.is_file() or path.stat().st_size != size or models.sha256(path) != digest:
        if check:
            raise models.Fail(f"missing or damaged {path}; rerun setup.cmd")
        models.download(url, path, size, digest, path.name)
    return path


def put(path, data, check):
    """Only materialize known members, verify existing files, never run a partially extracted binary."""
    if path.is_file() and models.sha256(path) == hashlib.sha256(data).hexdigest():
        return
    if check:
        raise models.Fail(f"missing or damaged {path}; rerun setup.cmd")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        os.replace(staged, path)


def server(name, spec, check):
    target = TOOLS / "servers" / name
    exe = name + ".exe"
    with zipfile.ZipFile(archive(spec, check)) as z:
        if exe not in z.namelist():
            raise models.Fail(f"{exe} not in {z.filename}")
        for member in z.namelist():
            if PureWindowsPath(member).name != member or ":" in member:
                raise models.Fail(f"unexpected archive path: {member!r}")
            if member == exe or member.endswith((".dll", ".txt")) or member.startswith("LICENSE"):
                put(target / member, z.read(member), check)
    return target / exe


def fribidi(check):
    """Private UCRT64 build for Pillow's RAQM; no global installation or PATH change."""
    import zstandard
    wanted = {"ucrt64/bin/libfribidi-0.dll": "fribidi.dll",
              "ucrt64/share/licenses/fribidi/COPYING": "COPYING"}
    with open(archive(FRIBIDI, check), "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for entry in tar:
                if entry.name in wanted and entry.isfile():
                    put(TOOLS / "fribidi" / wanted.pop(entry.name), tar.extractfile(entry).read(), check)
    if wanted:
        raise models.Fail("incomplete FriBiDi archive")


def prepare_environment(app):
    """Before --inexact sync: never overlay the old CPU wheel with the DirectML wheel.

    The first Windows preview shipped one other ORT wheel. Preserve its two directories without
    following its RECORD or deleting any files. Both wheels install the same console entry point.
    This runs in an isolated managed Python, not the environment being inspected.
    """
    env = app / ".venv"
    site = env / "Lib" / "site-packages"
    package = site / "onnxruntime"
    old = site / "onnxruntime-1.31.1.dist-info"
    for path in (env, env / "Scripts", env / "Lib", site, package, package / "capi", old):
        if path.is_symlink() or path.is_junction():
            raise models.Fail(f"refusing to update a linked environment ({path}); use a local checkout")
    wheels = set(site.glob("onnxruntime*.dist-info"))
    if not wheels and not package.exists():
        return
    if len(wheels) == 1 and next(iter(wheels)).name.startswith("onnxruntime_directml-"):
        return
    # METADATA and native module of the pinned cp312-win_amd64 CPU wheel, not arbitrary package names.
    meta = old / "METADATA"
    dll = package / "capi" / "onnxruntime_pybind11_state.pyd"
    installer = old / "INSTALLER"
    config = env / "pyvenv.cfg"
    if (wheels != {old} or not meta.is_file() or not dll.is_file()
            or not installer.is_file() or installer.read_bytes().strip() != b"uv"
            or not config.is_file() or b"uv = 0.13.7" not in config.read_bytes().splitlines()
            or models.sha256(meta) != "2f3c9b07cbbb008caa43327723e11875e3a595eadfb30c9c1abd92163afe878e"
            or models.sha256(dll) != "64ee794ec6b432c5b81c0bd1a2a1112f96d70c5aa1fdbb71e71a3f95b2a0ce87"):
        raise models.Fail(r"unrecognized ONNX install; close the app, move app\.venv aside and rerun setup.cmd")
    backup = Path(tempfile.mkdtemp(prefix="previous-ort-", dir=app / ".tools"))
    package.rename(backup / package.name)
    try:
        old.rename(backup / old.name)
    except OSError:
        (backup / package.name).rename(package)
        raise
    print(f"Previous ONNX CPU wheel preserved in {backup}")


def check_onnx():
    """Prove the Windows wheel works on a CPU-only host. Listing providers isn't execution."""
    from importlib.metadata import packages_distributions
    runtimes = set(packages_distributions().get("onnxruntime", ()))
    if runtimes != {"onnxruntime-directml"}:
        raise models.Fail("conflicting ONNX Runtime packages; use a fresh checkout and run setup.cmd")
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper
    ort.disable_telemetry_events()
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Add", ["x", "x"], ["y"])], "cpu", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    try:
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        result = session.run(["y"], {"x": np.array([3], dtype=np.float32)})
    except Exception as e:
        raise models.Fail(f"ONNX Runtime CPU probe failed: {e}") from e
    if session.get_providers() != ["CPUExecutionProvider"] or result[0].tolist() != [6.0]:
        raise models.Fail("ONNX Runtime CPU probe returned the wrong provider or result")


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--check", action="store_true", help="check the installation without downloading anything")
    ap.add_argument("--verify", action="store_true", help="also hash existing model files")
    ap.add_argument("--models", metavar="GROUPS", help="comma-separated base,quality,offline,fonts, or none")
    ap.add_argument("--backend", choices=["cpu", "directml"], help="Windows GPU opt-in; default: keep current or CPU")
    ap.add_argument("--adapter", type=int, help="DXGI adapter index for --backend=directml")
    ap.add_argument("--test-page", action="store_true", help="run a public sample through vision and lettering, no API")
    args = ap.parse_args(argv)
    if args.adapter is not None and (args.adapter < 0 or args.backend != "directml"):
        ap.error("--adapter needs a nonnegative DXGI index and --backend=directml")
    groups = GROUPS if args.models is None else () if args.models == "none" else tuple(args.models.split(","))
    if set(groups) - set(GROUPS):
        ap.error("expected a comma-separated subset of base,quality,offline,fonts, or none")
    if args.backend == "directml" and "base" not in groups:
        ap.error("--backend=directml needs the base models; include base in --models")
    if args.test_page and "base" not in groups:
        ap.error("--test-page needs the base models; include base in --models")
    return args, list(dict.fromkeys(groups))


def test_page(directml):
    """Check the selected path with one public fixture, never a user's pages or provider."""
    subprocess.run([sys.executable, "-I", "-X", "utf8", APP / "tests" / "windows_vision_smoke.py",
                    "--expect-device", "directml" if directml else "cpu"], cwd=APP, check=True)


def main(argv=None):
    args, groups = parse(argv)
    if sys.platform != "win32" or sys.maxsize < 2**32 or sys.version_info[:2] != (3, 12):
        raise models.Fail("run setup.cmd on 64-bit Windows with its managed Python 3.12")
    if not UV.is_file() or models.sha256(UV) != os.environ.get("ST_UV_SHA256"):
        raise models.Fail("uv missing or damaged; run setup.cmd")
    if args.check:
        subprocess.run([UV, "sync", "--check", "--frozen", "--offline", "--inexact", "--no-python-downloads",
                        "--python", sys.executable], cwd=APP, check=True)
    if "base" in groups and not shutil.which("git"):
        raise models.Fail("install Git for Windows, reopen your terminal and run setup.cmd again")

    # Run version probes before multi-GB downloads. An absent MSVC runtime is easy to fix.
    for name, spec in SERVERS.items():
        exe = server(name, spec, args.check)
        subprocess.run([exe, "--version"], cwd=exe.parent, check=True, timeout=60)
    fribidi(args.check)
    os.environ["HF_HUB_OFFLINE"] = "1"  # runtime probes should never fetch weights
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import languages
    if not languages.raqm():
        raise models.Fail("Pillow cannot load FriBiDi; close the app and rerun setup.cmd")
    import torch
    import torchvision
    import cv2  # noqa: F401
    check_onnx()
    from PyQt6 import QtWidgets  # noqa: F401
    print(f"  ok       Python {sys.version.split()[0]}, torch {torch.__version__}, "
          f"torchvision {torchvision.__version__}, OpenCV, ONNX Runtime (CPU inference), Qt and FriBiDi")

    import dml_runtime
    if args.backend == "directml" and not args.check:
        dml_runtime.preflight(args.adapter)
    if groups and not args.check:
        models.fetch(APP / "models", groups, args.verify)
        if "base" in groups:
            subprocess.run([UV, "pip", "install", "--python", sys.executable, "--no-deps", "-e", CPT],
                           cwd=APP, check=True)
    required = {"base"} if args.check and args.models is None else set(groups)
    if models.check(APP / "models", groups, required, args.check and args.verify):
        raise models.Fail("requested models incomplete; run setup.cmd with the matching --models option")
    if "base" in groups:
        # A newly installed editable package isn't in this process's sys.path yet.
        subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", "-c",
                        "from manga_ocr_cpt import MangaOcrCPT"], cwd=APP, check=True)
    dml_runtime.setup_backend(args.backend, check=args.check, base="base" in groups, adapter=args.adapter)
    if args.test_page:
        test_page(dml_runtime.requested())
    print("Windows runtime checks passed." if "base" in groups else
          "Runtime checks passed; base models not checked. Install base before translating.")


if __name__ == "__main__":
    try:
        if sys.flags.no_site and sys.argv[1:] == ["--prepare-environment"]:
            prepare_environment(APP)
        else:
            main()
    except (models.Fail, RuntimeError, ImportError, OSError, subprocess.SubprocessError, zipfile.BadZipFile, tarfile.TarError) as e:
        print(f"Setup failed: {e}", file=sys.stderr)
        print("For DLL load errors, check the x64 Visual C++ Redistributable. See docs/windows.md.",
              file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Stopped; run setup.cmd again to resume.", file=sys.stderr)
        sys.exit(130)
