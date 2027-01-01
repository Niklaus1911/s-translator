"""The ROCm libraries for the HIP builds of llama-server and sd-server: PyTorch's own, from the venv.

The servers need libamdhip64.so.7, libhipblas.so.3 and librocblas.so.5. PyTorch's ROCm wheel ships those libraries
and everything they load (hsa-runtime, comgr, libdrm, libnuma, libgomp...) in torch/lib, but under their bare names
(libamdhip64.so), so the dynamic loader can't find them by soname and takes the distro's ROCm instead, if there is
one. server_env() keeps a folder of links named by soname in the venv (<venv>/rocm-lib) and gives a server the
environment to start with: that folder, torch/lib and the server's own folder (llama.cpp's libraries) first on
LD_LIBRARY_PATH, and rocBLAS pointed at torch's kernels. So the servers need no ROCm from the distro, and not the
RUNPATH they were built with (a path under ~/s-translator). Standard library only (pipeline.py is imported by the
desktop app's cli.py).

PyTorch's ROCm must be the one the servers were built for, 7.2: on 7.1's runtime both abort at start-up in flash
attention (GGML_ASSERT(max_blocks_per_sm > 0); FINDINGS, "Independent of the distro").
"""
import importlib.util
import os
import shutil
import struct
import sys
from pathlib import Path

LINKS = Path(sys.prefix) / "rocm-lib"


def soname(path):
    """A 64-bit ELF shared library's DT_SONAME, read from its section headers (no readelf); None without one."""
    with open(path, "rb") as f:
        h = f.read(64)
        if len(h) < 64 or h[:4] != b"\x7fELF" or h[4] != 2 or h[5] != 1:  # ELF64, little-endian
            return None
        shoff, = struct.unpack_from("<Q", h, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", h, 0x3A)
        if not shoff or shentsize < 64:
            return None
        f.seek(shoff)
        raw = f.read(shentsize * shnum)
        secs = [struct.unpack_from("<IIQQQQIIQQ", raw, i * shentsize) for i in range(len(raw) // shentsize)]
        for _, typ, _, _, off, size, link, _, _, _ in secs:
            if typ != 6 or link >= len(secs):  # SHT_DYNAMIC, whose sh_link is its string table
                continue
            f.seek(off)
            dyn = f.read(size)
            for i in range(0, len(dyn) - 15, 16):
                tag, val = struct.unpack_from("<qQ", dyn, i)
                if tag == 0:  # DT_NULL
                    break
                if tag == 14:  # DT_SONAME
                    f.seek(secs[link][4] + val)
                    return f.read(256).split(b"\0", 1)[0].decode()
    return None


def torch_lib():
    """torch/lib of this Python's PyTorch, if it is a ROCm build (found without importing torch); else None."""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
    return lib if (lib / "libamdhip64.so").is_file() else None


def links(lib):
    """<venv>/rocm-lib: a link named by soname to each library in torch/lib whose file name isn't its soname.
    Made again when torch/lib changed (another PyTorch) or the venv moved."""
    stamp = f"{lib} {lib.stat().st_mtime_ns}\n"
    try:
        if (LINKS / ".stamp").read_text() == stamp:
            return LINKS
    except OSError:
        pass
    tmp = LINKS.with_name(f"{LINKS.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for f in sorted(lib.glob("lib*.so*")):
        s = soname(f)
        if s and s != f.name and "/" not in s and not (tmp / s).exists():
            (tmp / s).symlink_to(f)
    (tmp / ".stamp").write_text(stamp)
    old = LINKS.with_name(f"{LINKS.name}.old{os.getpid()}")
    try:
        if LINKS.exists():
            LINKS.rename(old)
        tmp.rename(LINKS)
    except OSError:  # another process made it at the same moment: use theirs
        pass
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    return LINKS


def server_env(binary):
    """The environment to start a HIP server binary with: PyTorch's ROCm and the binary's own folder first. Without
    a ROCm PyTorch in this Python, the environment as it is (the distro's ROCm, as before)."""
    env = dict(os.environ)
    if os.name == "nt":  # Native Windows servers load DLLs alongside their .exe, not Linux ROCm .so links.
        import cuda_runtime
        return cuda_runtime.server_env(env) if cuda_runtime.requested() else env
    lib = torch_lib()
    if lib is None:
        return env
    exe = shutil.which(binary) or binary
    paths = [str(links(lib)), str(lib), str(Path(exe).resolve().parent)]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(paths)
    # rocBLAS looks for its kernels beside the library's path as loaded, which is the link's folder: point it at torch's
    env.setdefault("ROCBLAS_TENSILE_LIBPATH", str(lib / "rocblas" / "library"))
    if (lib / "hipblaslt" / "library").is_dir():
        env.setdefault("HIPBLASLT_TENSILE_LIBPATH", str(lib / "hipblaslt" / "library"))
    return env


if __name__ == "__main__":  # `eval "$(python rocm_env.py BINARY)"`: the environment to start a server by hand
    import shlex
    e = server_env(sys.argv[1] if len(sys.argv) > 1 else "llama-server")
    for k in ("LD_LIBRARY_PATH", "ROCBLAS_TENSILE_LIBPATH", "HIPBLASLT_TENSILE_LIBPATH"):
        if k in e:
            print(f"export {k}={shlex.quote(e[k])}")
