"""Opt-in native Windows CUDA (an NVIDIA card): every vision model on PyTorch's CUDA build, and llama-server and
sd-server on theirs. Standard library only until the card is used: the desktop app and the command import this.

setup.cmd --backend=cuda installs the CUDA PyTorch into the venv (the dependency group windows-cuda) and the CUDA
servers beside the CPU ones, runs real models on the card, and only then writes CONFIG. No file means CPU.

The servers need CUDA 12's runtime libraries (cublas64_12.dll, cublasLt64_12.dll, cudart64_12.dll), which PyTorch's
wheel already has in torch/lib: they load those, so no second copy is downloaded (as on Linux with ROCm, rocm_env.py).
"""
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import runtime_os

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / ".tools/cuda.json"  # (setup.cmd looks for it too, to pick the same PyTorch again)
SERVERS = "servers-cuda"  # the folder in .tools; the CPU servers stay in .tools/servers
LIBS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")
RECOVERY = (r"The NVIDIA GPU is unavailable. Check the display driver, then run .\setup.cmd --models=base "
            r"--backend=cuda, or .\setup.cmd --models=none --backend=cpu to switch to CPU. Then resume.")


class CudaError(RuntimeError):
    """The selected card can't be used."""


def requested():
    """Whether setup selected CUDA for this checkout. Only setup.cmd writes the file, after the card passed."""
    return runtime_os.WINDOWS and CONFIG.is_file()


def available():
    """Whether the NVIDIA driver offers a card now (a laptop can switch its card off) and the venv still has the CUDA
    PyTorch (a bare `uv sync` puts the CPU one back). Asked without loading PyTorch."""
    import ctypes
    if torch_lib() is None:
        return False
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def torch_lib():
    """torch/lib of this Python's PyTorch when it holds CUDA's libraries (found without importing torch), or None."""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
    return lib if all((lib / name).is_file() for name in LIBS) else None


def server_env(env):
    """env for a CUDA server: torch/lib first on PATH, where Windows looks for what isn't beside the .exe."""
    lib = torch_lib()
    if lib is None:
        return env
    path = next((k for k in env if k.upper() == "PATH"), "PATH")  # (a plain dict: Windows' own spelling is Path)
    return {**env, path: os.pathsep.join(filter(None, (str(lib), env.get(path))))}


def card():
    """The card PyTorch will use, after a real calculation on it. CudaError says what is missing."""
    import torch
    if not torch.version.cuda:
        raise CudaError(r"this PyTorch has no CUDA; run .\setup.cmd --models=base --backend=cuda")
    if not torch.cuda.is_available():
        raise CudaError(f"PyTorch {torch.__version__} finds no usable NVIDIA card. CUDA {torch.version.cuda} needs "
                        "display driver 561 or newer")
    x = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 8)
    if not torch.equal((x @ x).cpu(), x.cpu() @ x.cpu()):
        raise CudaError("the card returned a wrong result")
    p = torch.cuda.get_device_properties(0)
    return {"name": p.name, "memory_mib": p.total_memory >> 20, "compute": f"{p.major}.{p.minor}",
            "cuda": torch.version.cuda}


def select(found):
    """Remember the card setup verified (found: card()'s), or None: back to CPU."""
    if found is None:
        CONFIG.unlink(missing_ok=True)
        return
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CONFIG.parent) as tmp:
        staged = Path(tmp) / CONFIG.name
        staged.write_text(json.dumps(found), encoding="utf-8")
        runtime_os.replace(staged, CONFIG)
