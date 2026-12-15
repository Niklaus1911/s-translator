# Windows 11 (x64)

Run the desktop app, web app, command line or inbox runner directly on Windows. The installer uses **CPU**
builds of PyTorch, llama.cpp and stable-diffusion.cpp. It doesn't need WSL, ROCm, a compiler or a GPU.
Start with **Fast**. Offline translation and especially Quality can take a long time and use a lot of RAM;
the [Linux GPU timings](../README.md#fast-or-quality) don't predict Windows performance.

## Install

1. Install [Git for Windows](https://git-scm.com/downloads/win) and the
   [x64 Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/)
   if you don't already have them. Open a new PowerShell window.
2. Keep the checkout in a short, writable local folder, for example `C:\src\s-translator`.
   Avoid sharing the same checkout with WSL or Linux: the Python environments and servers are different.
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
To stay local, install at least `base,offline` and select **Offline** in the app or use `--offline`.
See [model licences and restrictions](../README.md#models-and-licences), including CPT-flex's non-commercial terms.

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

## Check and repair

- **Interrupted download?** Close the app and rerun the same setup command. Model downloads resume where
  the server supports it. Add `--verify` to rehash existing files and repair mismatches.
- **Check without downloading:** `.\setup.cmd --check` requires base and reports absent optional groups.
  Specify exactly what you installed for a strict check, e.g.
  `.\setup.cmd --check --verify --models=base,offline,fonts`. For a runtime-only install, use
  `.\setup.cmd --check --models=none`.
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
