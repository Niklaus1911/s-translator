# Windows 11 (x64)

Run the desktop app, web app, command line or inbox runner directly on Windows. The installer uses **CPU**
builds of PyTorch, llama.cpp and stable-diffusion.cpp. It doesn't need WSL, ROCm, a compiler or a GPU.
With an NVIDIA card, [CUDA](#nvidia-cuda) runs every model on it. With a Radeon you can
[opt in to DirectML](#amd-radeon-directml) for glyph segmentation.
Start with **Fast**. Offline translation and especially Quality can take a long time and use a lot of RAM;
the [Linux GPU timings](../README.md#fast-or-quality) don't predict Windows performance.

## Install

1. Install [Git for Windows](https://git-scm.com/downloads/win) and the
   [x64 Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/)
   if you don't already have them. Open a new PowerShell window.
2. Keep the checkout in a short, writable local folder, for example `C:\src\s-translator`.
   Use NTFS for the checkout and your profile: credentials and web access need Windows file permissions.
   Don't share a checkout with WSL or Linux: the Python environments and servers are different.
3. In the folder containing `setup.cmd`, run:

```powershell
.\setup.cmd
.\setup.cmd --check
.\s-translator-gui.cmd
```

The first command installs **all four model groups**, about 20 GB plus several GB for the runtime, caches
and working space. It uses Windows PowerShell to verify and unpack [uv 0.13.7](https://github.com/astral-sh/uv/releases/tag/0.13.7),
which manages Python 3.12 and creates `app\.venv` from [uv.lock](../app/uv.lock). No system Python,
activation, execution policy change or administrator shell is needed for `setup.cmd`. You can also run the
same commands in Command Prompt.

### Smaller downloads

Choose one command **instead of** the full install. Rerunning setup to add groups keeps the others.

| Command | What it adds |
|---|---|
| `.\setup.cmd --models=base` | Fast with an online translator, English (3.6 GB of models) |
| `.\setup.cmd --models=base,offline,fonts` | Fast, local Hy-MT2-7B and all lettering fonts (about 12 GB) |
| `.\setup.cmd --models=quality` | FLUX for Quality (8.8 GB; also needs base) |
| `.\setup.cmd --models=fonts` | Noto fonts for additional scripts (56 MB) |
| `.\setup.cmd --models=none` | Runtime only, for diagnostics; can't translate by itself |

The default online translator needs a [provider key](../README.md#install) and provider usage may cost money.
Use **Settings → Provider** in the desktop app to save it with an owner-only Windows ACL. If configuring
a headless installation by hand, keep the checkout private and restrict the file to your account first.
To stay local, install at least `base,offline` and select **Offline** in the app or use `--offline`.
See [model licences and restrictions](../README.md#models-and-licences), including CPT-flex's non-commercial terms.

## NVIDIA (CUDA)

`--backend=cuda` runs all the models on the card: both detectors, the glyph segmenter, OCR (PaddleOCR-VL too),
LaMa, FLUX in Quality, and the offline translator. It needs display driver **561 or newer** and no CUDA toolkit.
Close the app, then:

```powershell
.\setup.cmd --models=base --backend=cuda --test-page
```

- It replaces the CPU PyTorch in `app\.venv` with the CUDA 12.6 build (2.5 GB download) and adds CUDA builds of both
  servers (0.6 GB) under `app\.tools\servers-cuda`, from the same releases as the CPU ones. They load CUDA's
  libraries from PyTorch.
- It keeps the choice only after the card passed: a calculation, the glyph masks of two public tiles against the
  CPU's, and the card as llama-server sees it. `--test-page` then runs a public page through the whole Fast vision
  path; look for `VISION_SMOKE_OK` with `"pytorch_device": "cuda"`.
- Later runs of `setup.cmd` keep CUDA. `.\setup.cmd --models=none --backend=cpu` goes back to the CPU.
- If the card is gone when a chapter starts (a driver update, a laptop that switched it off), the chapter fails at
  once with the reason, and can be resumed. It doesn't run on the CPU instead. The inbox runner stops and leaves its
  files where they are.
- **Measured on an RTX 4050 Laptop (6 GB, driver 566.07)**, 4 pages of 2481×3503 with the offline translator: Fast
  108.7 s, against 330.6 s on its CPU. Quality took 189.8 s on pages with 5 texts over artwork, about 17 s each.
  llama-server and sd-server keep what doesn't fit in RAM, so have 16 GB. Other NVIDIA cards are untested
  ([details](../app/FINDINGS.md#nvidia-on-windows-a-6-gb-card-2027-01-01)).

## AMD Radeon DirectML

For a Radeon such as the RX 6800 XT, the optional [DirectML backend](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
uses DirectX 12 to run **glyph segmentation** (finding the letter shapes). This is not a GPU port of the
whole pipeline: the other detectors, OCR, erasing and local translator still use the CPU. It doesn't use
Vulkan, install GPU drivers or require Windows PyTorch ROCm support. No speedup is assumed.

Close the app and use a current AMD display driver. This command **enables DirectML after checking the
adapter and GPU execution**, then tests one public page. No key, API calls or personal chapters are needed.

```powershell
.\setup.cmd --models=base --backend=directml --test-page
```

- Setup builds a local ONNX graph from the pinned weights (about **205 MiB** in `app\.tools\onnx`).
  It selects a hardware adapter, preferring AMD and more dedicated memory, checks execution against the
  CPU on two image sizes, then saves the choice for this checkout. Add `--adapter=N` with the **DXGI**
  index to select a specific adapter.
- The page check uses the real detectors, glyph model, OCR and LaMa on a public Pepper&Carrot sample. It
  supplies the word **WANTED** locally for lettering, then verifies the CBZ. This tests neither a paid
  provider nor the local translator.
- To verify an **already selected** DirectML backend without downloading anything, run
  `.\setup.cmd --check --models=base --backend=directml --test-page`. `--check` does not switch
  backends or adapters. If the checkout is set to CPU, it exits with code 1 and
  `Selected backend differs from the requested check.` Run the enabling command above **without**
  `--check` first. Use that same non-check command with `--adapter=N` to change the saved adapter.
- **Verify the card:** look for `VISION_SMOKE_OK` with `backend` set to `directml`, your Radeon model under
  `adapter`, `provider` set to `DmlExecutionProvider` and `cpu_conv_nodes` equal to zero. A nonzero
  `fused_nodes` count can represent many GPU convolutions. Some CPU nodes are normal for shape handling;
  `pytorch_device` remains `cpu` for the other stages. These are execution events, not GPU utilisation figures.
- To switch to CPU without downloading models, run `.\setup.cmd --models=none --backend=cpu`.
  To switch to CPU and test the public page, run `.\setup.cmd --models=base --backend=cpu --test-page`.
  To switch back, run the enabling DirectML command again without `--check`.
  Without `--backend`, setup keeps your prior selection. A fresh checkout defaults to CPU.
- When you resume a chapter after switching between CPU and DirectML, the app reads the pages again
  because the two backends can find slightly different letter shapes. It keeps your saved edits and
  reapplies each one if the crop files and source text still match.

Windows uses one [ONNX Runtime DirectML wheel](https://pypi.org/project/onnxruntime-directml/1.24.4/),
including its CPU provider. Don't also install `onnxruntime` or `onnxruntime-gpu` into this environment:
they write the same Python module. Setup moves the earlier preview's known CPU wheel into a backup
under `app\.tools` before updating. For an unknown or mixed install, close the app and move the local
`app\.venv` aside, then rerun setup. Leave `app\models` in place.

## Run

From the checkout in PowerShell or Command Prompt:

```powershell
.\s-translator-gui.cmd --install-menu
.\s-translator.cmd --help
.\s-translator.cmd --offline --private ".\samples\color\pages"
.\s-translator-web.cmd
.\s-translator-runner.cmd --once
```

- The first command adds a Start Menu shortcut for your account. You can also double-click
  `s-translator-gui.cmd` to start the app directly.
- The sample uses the included Pepper&Carrot pages and writes `samples\color\pages.en.cbz`. Quote paths
  with spaces. Pass multiple files separately or use a pattern such as `".\Vol 1\*.cbz"`; the CLI expands it.
- The web app listens on this PC by default. Only use `--lan` on a trusted network; if Windows asks,
  allow private networks only.
- The runner processes the inbox under `%USERPROFILE%\s-translator-jobs` and exits when empty with
  `--once`. Check its [settings](../README.md#running-unattended) before dropping chapters in.
  Keep `inbox`, `done` and `failed` on the same volume. If a reader locks the input or report after
  publication, close it: the runner retries only the remaining bookkeeping, not translation.
- If Windows interrupts replacement of a marked Chinese, Japanese or Korean translation, leave any
  `.st-*.txn`, `.incoming` and `.previous` files in place. Close open readers and retry publication
  in the same folder. If a different file appeared at the destination, inspect the copies before retrying.

## Check and repair

- **Interrupted download?** Close the app and rerun the same setup command. Model downloads resume where
  the server supports it. Add `--verify` to rehash existing files and repair mismatches.
- **Check without downloading:** `.\setup.cmd --check` requires base and reports absent optional groups.
  Specify exactly what you installed for a strict check, e.g.
  `.\setup.cmd --check --verify --models=base,offline,fonts`. For a runtime-only install, use
  `.\setup.cmd --check --models=none`.
- **`llama-server.exe doesn't run here`, WinError 1114, or exit code 0xC0000005?** The Visual C++ runtime is too old:
  with 14.30 (2021) the servers and PyTorch crash at once, with 14.52 they run. Install the latest x64 one.
- **Missing DLL / WinError 126?** Check the x64 Visual C++ runtime, then rerun setup. For Arabic, Hebrew,
  Indic or Tibetan lettering, rerun `.\setup.cmd --models=fonts`. Don't put third-party DLLs in System32.
- **WinError 206 / path too long?** Use a fresh checkout under a shorter path. Some PyTorch files already
  take nearly 200 characters beneath the project root. Don't copy a virtual environment between folders.
- **Test without inference:** after installing `fonts`, run
  `.\app\.venv\Scripts\python.exe -I -X utf8 app\tests\windows_smoke.py`.

### Runtime sources

The Windows installer checks the SHA-256 of the archives and keeps each server beside its own DLLs under
`app\.tools\servers`. It uses [llama.cpp b11429](https://github.com/ggml-org/llama.cpp/releases/tag/b11429)
and [stable-diffusion.cpp f5df5f8](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1052-f5df5f8)
at the same commits as the Linux GPU builds. Pillow's text shaping uses the
[MSYS2 UCRT64 FriBiDi package](https://packages.msys2.org/package/mingw-w64-ucrt-x86_64-fribidi)
in `app\.tools\fribidi`, including its `COPYING` file. None of these binaries is checked into this repository.
