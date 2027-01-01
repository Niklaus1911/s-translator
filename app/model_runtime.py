"""Shared boundaries for the local model servers. No PyTorch import in CLI/web processes."""
import os
import subprocess
import urllib.parse
import urllib.request

import cuda_runtime

WINDOWS = os.name == "nt"


def executable(root, name, override):
    """Keep the bundled DLLs next to their .exe. An explicit override is a path, not a shell command."""
    folder = cuda_runtime.SERVERS if WINDOWS and cuda_runtime.requested() else "servers"
    return os.environ.get(override) or str(root / ".tools" / folder / name / (name + (".exe" if WINDOWS else "")))


def llama_options(*, multimodal=False):
    """Windows setup installs CPU servers, or with --backend=cuda CUDA ones. Linux keeps the tested HIP defaults."""
    # auto: llama-server puts as many layers on the card as its free memory holds (--fit, its default) and runs the
    # rest on the CPU. Hy-MT2-7B (8 GB) doesn't fit a 6 GB card whole; asked for every layer it would not start.
    layers = os.environ.get("LLAMA_ARG_N_GPU_LAYERS") or (
        "99" if not WINDOWS else "auto" if cuda_runtime.requested() else "0")
    args = ["-ngl", layers]
    if WINDOWS:
        args += ["-np", "1"]  # one full 8192-token context, not several small ones
    if layers == "0" and multimodal:
        args += ["--no-mmproj-offload"]
    return args


def open_model_url(req, *, timeout):
    """Do not send local images or dialogue through a system HTTP proxy, including Windows Internet Settings."""
    url = req if isinstance(req, str) else req.full_url
    if urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "::1", "localhost"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)  # explicitly configured external model server


def stop_server(proc):
    """Reap even a still-loading model that ignores termination. A shared server has no owned process."""
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
