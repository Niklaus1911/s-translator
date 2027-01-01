<p align="center">
  <img src="app/icons/s-translator.svg" width="80" alt="">
</p>

<h1 align="center">s-translator</h1>

<p align="center">
  <b>Manga, manhwa and manhua chapters translated into English (or 34 other languages) and lettered like a release.</b><br>
  A CBZ, a ZIP or a folder of pages goes in; the same chapter comes out as <code>&lt;name&gt;.en.cbz</code>
  (<code>.fr.cbz</code>, <code>.ja.cbz</code>, …).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/platform-Linux_x86--64-2b6a3b" alt="platform: Linux x86-64">
  <img src="https://img.shields.io/badge/platform-Windows_11_x64-1d5fd1" alt="platform: Windows 11 x64">
  <img src="https://img.shields.io/badge/GPU-AMD_%C2%B7_ROCm_7.2-a8261d" alt="GPU: AMD, ROCm 7.2">
  <img src="https://img.shields.io/badge/GPU_on_Windows-NVIDIA_%C2%B7_CUDA-3f7d00" alt="GPU on Windows: NVIDIA, CUDA">
  <img src="https://img.shields.io/badge/Python-3.12-1d5fd1" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-6f5a00" alt="licence: MIT"></a>
</p>

<p align="center">
  <a href="#will-it-run-on-my-machine">Requirements</a> ·
  <a href="#install">Install</a> ·
  <a href="docs/windows.md">Windows 11</a> ·
  <a href="#use-it">Use it</a> ·
  <a href="#fast-or-quality">Fast or quality</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#models-and-licences">Models and licences</a> ·
  <a href="#development">Development</a> ·
  <a href="#licence">Licence</a>
</p>

<p align="center">
  <img src="docs/images/before-after.webp" width="900" alt="A Korean comic panel: the original, the same panel with its text erased, then lettered in English">
  <br><sub>The original, the text erased, the English lettered (fast mode). Page: Pepper&amp;Carrot by David Revoy,
  episode 37, Korean edition, CC BY 4.0.</sub>
</p>

## What it does

- **Reads** Japanese, Korean and Chinese, detected balloon by balloon, and **writes** English, or any of
  [34 other languages](#other-languages) (32 of them offline too).
- **Erases** the original text (flat fills and gradients where the background allows, inpainting over artwork) and
  **letters** the English in a comic font, sized for the chapter and coloured like the original. Sound effects stay
  as drawn.
- **Two modes:** Fast, where LaMa paints over text on artwork, and Quality, where FLUX.2-klein redraws it.
- **Translates** with DeepSeek, or offline with Hy-MT2-7B on your own machine.
- **Picks up where it stopped** after Stop, a crash or a reboot. Translating again with other settings reuses the
  pages already read and erased.
- **Lets you fix any line:** change a balloon's English and only that page is lettered again, in seconds.
- **Runs four ways:** a desktop app, a web app for your phone, the `s-translator` command, and an inbox runner.

## Will it run on my machine?

**Windows 11 x64:** [native setup](docs/windows.md), including the desktop app. No WSL or GPU required.
CPU by default. An [NVIDIA card](docs/windows.md#nvidia-cuda) can run every model (`--backend=cuda`), tested on a
6 GB RTX 4050 Laptop; a [Radeon](docs/windows.md#amd-radeon-directml) only the glyph segmentation (DirectML).
Allow about 20 GB for the full model set plus room for the environment and jobs. Try Fast first: CPU inference,
especially Quality or offline translation, can be much slower than the Linux GPU figures below.

**Linux with an AMD GPU:**

| | Needs | Tested on |
|---|---|---|
| **System** | Linux on x86-64, glibc 2.35 or newer | Fedora 45, Kubuntu 26.10, CachyOS |
| **GPU** | AMD, with the amdgpu kernel driver: RX 6800–6950 XT (gfx1030), RX 7600–7900 (gfx1100–1102), Ryzen AI 300 and Max APUs (gfx1150–1151), RX 9060–9070 (gfx1200–1201) | RX 6800 XT |
| **Video memory** | 16 GB for quality mode; fast mode peaks at about 11 GB | 16 GB |
| **Memory** | 16 GB | 16 GB |
| **Disk** | About 40 GB: 20 GB of models, 16 GB for the Python environment (PyTorch for ROCm) | |
| **Translator** | A DeepSeek API key, or nothing with `--offline` | |

From the distribution it needs only the amdgpu driver and the usual tools: `curl` or `wget`, `tar`, `xz`,
`sha256sum` and `git`. Python, PyTorch, Qt and the GPU servers all come with `setup.sh`; the servers are a
prebuilt release, made by `app/build_servers.sh` in AMD's ROCm container.

> [!NOTE]
> Only the RX 6800 XT has been tested with the Linux GPU servers. They are built for the other listed
> cards, but nobody has run them there yet. Windows uses CPU servers, except with `--backend=cuda`. macOS isn't supported.

## Install

**Windows 11:** install [Git for Windows](https://git-scm.com/downloads/win) and the
[x64 Visual C++ runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/).
In PowerShell:

```powershell
git clone https://github.com/Niklaus1911/s-translator
cd s-translator
.\setup.cmd
.\s-translator-gui.cmd
```

With an NVIDIA card, run `.\setup.cmd --backend=cuda --test-page` instead: every model runs on the card.
For optional AMD glyph acceleration and a public test page with no API calls, run
`.\setup.cmd --models=base --backend=directml --test-page` instead of the full setup.
See [Windows setup](docs/windows.md) for smaller downloads, the Start Menu shortcut, all four launchers,
verification and repair.

**Linux:**

```bash
git clone https://github.com/Niklaus1911/s-translator
cd s-translator
./setup.sh
```

`setup.sh` installs into the checkout and your home folder, never into the system. It downloads the models (about
20 GB, each at a fixed revision and checked by its SHA-256), sets up Python, downloads the GPU servers (llama.cpp
and stable-diffusion.cpp built for ROCm, 58 MB, checked by their SHA-256), then checks everything. A cut-off model
download resumes when you run it again.

**On either platform:** skip the key if you use `--offline`. For online translation, set the key in the
desktop app under **Settings → Provider**. It creates the credentials file with owner-only access, including
a protected ACL on Windows. For headless use, create `.env` at the top of a **private** checkout and restrict
it to your account before adding your key. A file made by hand may inherit wider folder permissions:

```
DEEPSEEK_API_KEY=your-key
MODEL=deepseek-flash
```

Another provider of DeepSeek's models with an OpenAI-style API takes its address too, and its name for the model:
`DEEPSEEK_URL=https://host/v1` (the key is sent only there; `/chat/completions` is added). The desktop app sets
these three lines too: Settings, **Provider** (it never shows the key).

On Linux, to have the commands on your `PATH` and the app in the application menu:

```bash
ln -sf "$PWD/s-translator" "$PWD/s-translator-gui" "$PWD/s-translator-web" ~/.local/bin/
s-translator-gui --install-menu
```

<details>
<summary><b>Linux setup options</b></summary>

| | |
|---|---|
| `./setup.sh --check` | Only check; changes nothing |
| `./setup.sh --models=base` | Fast mode with DeepSeek only: 3.6 GB of models instead of 20 |
| `./setup.sh --models=base,quality` | Both modes, no offline translator |
| `./setup.sh --models=fonts` | The fonts for other languages than English (56 MB; in the default set) |
| `app/fetch_models.py --list` | Every model: what it is for, its source, size and licence |
| `./setup.sh` again | After moving to another distro, or to repair: it only does what is missing |

</details>

## Use it

On Windows, run the matching `.cmd` file from the checkout, e.g. `.\s-translator.cmd --help` or
`.\s-translator-runner.cmd --once`. See [Windows commands](docs/windows.md#run).

### The desktop app

<p align="center">
  <img src="docs/images/main-window.png" alt="The desktop app translating a chapter, its pages updating live">
</p>

Run `s-translator-gui`, drop chapters in, press **Translate** and watch every page go from the original to the
English. Chapters run one at a time; the window title and the taskbar show how far it is.

- **Settings** on the left: Fast or Quality (and Quality's quicker 3-step setting), DeepSeek or offline, the
  language to translate into, a line about the series, a names glossary, the output folder.
- **Stop** and **Resume** at any point. After a crash or a reboot a chapter comes back stopped; nothing starts on
  its own.
- **Open** the finished `.en.cbz` in your comic viewer, or **Translate again** with other settings: only translating
  and lettering run again.
- **Pages** shows every page as far as it has come; double-click one for the page viewer.
- **Review names**: a chapter that added names to its names glossary lists them with the lines they came from;
  correct a spelling there, and the next chapters use it (**Save and translate again** redoes this one too).

<p align="center">
  <img src="docs/images/page-viewer.jpg" alt="The page viewer: an original Korean page beside its English translation">
  <br><sub>The page viewer: the original page beside the translation.</sub>
</p>

<details>
<summary><b>Page viewer keys</b></summary>

| Key | Does |
|---|---|
| <kbd>←</kbd> <kbd>→</kbd> | Previous / next page |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> | Original · erased · translated |
| <kbd>Space</kbd> | Switch between the original and the newest version |
| <kbd>S</kbd> | Side by side: the original beside the translation |
| <kbd>F</kbd> or a double click | Fit the window / full size (drag a full-size page to move it) |
| <kbd>E</kbd> | Edit text |

</details>

<details>
<summary><b>Everything else the app does</b></summary>

Drop CBZ or ZIP files, folders of pages or page images on the window (images dropped together are one chapter);
`s-translator-gui ch1.cbz ch2.cbz` adds them, also to a window that is already open. Right-click a chapter for
everything it offers; <kbd>Ctrl</kbd>+<kbd>↑</kbd>/<kbd>↓</kbd> changes the order, <kbd>Delete</kbd> removes it from
the list (no file is deleted).

The list and the settings are kept between sessions (`~/s-translator-jobs/gui.json`). **Private** (on by default)
shows only page numbers and counts, and keeps the stages' own output in the job's `private.log`. A finished job is
kept 14 days so a chapter can be translated again cheaply; **Delete the job when done** frees the disk at once.

</details>

### Fixing a line

On a finished chapter, **Edit text** outlines the lettered balloons. Click one to see the text the OCR read and its
English, and change the English. **Letter again** (<kbd>Ctrl</kbd>+<kbd>Enter</kbd>) letters that page alone in a
couple of seconds, with no GPU and no translator, and updates the `.en.cbz`. Your fixes stay with the chapter and
survive Resume and Translate again.

<p align="center">
  <img src="docs/images/edit-text.jpg" width="720" alt="Edit text: a balloon picked on the page, its original text and its English">
</p>

### On your phone: the web app

```bash
s-translator-web --lan                     # shows its address, the access code and a QR code
s-translator-web --lan --browse ~/Manga    # also offers the chapters in that folder of the PC
```

The web app is off unless you start it, and <kbd>Ctrl</kbd>+<kbd>C</kbd> stops it. Open the address on a phone or a
tablet on the same network, or point its camera at the QR code, and give the access code once: that browser is
remembered. What the desktop app does is there, laid out for a small screen:

- **Add** CBZ or ZIP files or page images from the device (images chosen together are one chapter), or pick chapters
  from the PC's folders named with `--browse`.
- **Settings**, **Translate**, **Stop** and **Resume**, with each chapter's progress and its pages as they come.
- **Read** the translation page by page (swipe, or tap a side of the page; tap the middle for the page alone),
  compare it with the original, and **download** the `.en.cbz`.
- **Edit text**: tap a balloon, change its English, Letter again.

<details>
<summary><b>What to know about it</b></summary>

- **Uploads** are kept on the PC (`~/s-translator-jobs/web/uploads`) until you remove the chapter from the list; its
  translation goes with it, so download it first. Chapters picked from the PC's folders stay where they are, and
  their translation lands next to them, as with the command; nothing of those is ever deleted.
- **The access code** is made once and kept (`~/s-translator-jobs/web/access.json`); `--new-code` makes another and
  signs every browser out. Without the code the PC serves nothing but the app's own page, and after five wrong
  codes the next try has to wait.
- **Plain HTTP**: for your home network. Don't forward its port to the internet.
- **Without `--lan`** only the PC itself can open it. With it the PC's firewall has to let the port in (Fedora
  Workstation does; elsewhere open port 8765, or the one given with `--port`).
- **Its own list** (`~/s-translator-jobs/web/web.json`), but the same jobs and the same GPU as the desktop app, the
  command and the runner: they take turns, and a chapter translated in one is reused by the others.
- **Names glossaries** are made in the browser (Settings, the pencil beside Names glossary) and kept in
  `~/s-translator-jobs/web/glossaries`. Each chapter translated with one adds the names it used to it, and its line
  says how many: its **Review names** shows them with the lines they came from, to correct one there (they are also
  at the end of the glossary's list). A name removed comes back with the next chapter that uses it.

| Option | Does |
|---|---|
| `--lan` | Let the other devices on your network in |
| `--browse DIR` | Offer the chapters in a folder of the PC (repeatable) |
| `--port N` | Another port than 8765 |
| `--host ADDRESS` | Listen on one address only |
| `--new-code` | A new access code; every browser gives it again |
| `--no-qr` | No QR code on the terminal |

</details>

### The command

```bash
s-translator chapter.cbz              # fast mode: chapter.en.cbz next to it
s-translator -q Vol01/*.cbz           # quality mode, a whole volume in turn
s-translator --offline scans/ch12/    # a folder of pages, translated offline
s-translator --help                   # every option, explained
```

Each CBZ, ZIP or folder is one chapter, and its translation lands next to it. <kbd>Ctrl</kbd>+<kbd>C</kbd> stops
cleanly; the same command again continues where it stopped, also after a crash or a reboot.

<details>
<summary><b>All options</b></summary>

| Option | Does |
|---|---|
| `-q`, `--quality` | Quality mode: text over artwork is redrawn with FLUX.2-klein |
| `--flux-steps 3` | With `-q`: FLUX in 3 steps instead of 4, about a sixth quicker; a small drawing right beside the text can come out smeared |
| `--offline` | Translate with the local Hy-MT2-7B: no internet, slower, weaker on damaged text |
| `--think` | DeepSeek's thinking mode: repairs more damaged OCR text, about 5× slower to translate |
| `--to CODE` | The language to translate into (default `en`): `fr`, `de`, `ja`, `ar`, … ([the list](#other-languages)); the output is `<name>.CODE.cbz` |
| `--about "…"` | One line about the series for the translator (genre, who is who, what the pages don't say, such as a character's gender) |
| `--names FILE` | A JSON glossary `{"source name": "English name"}`, so names stay the same in every chapter (within a chapter a name keeps the English it got first; this list overrides it). Each chapter adds the names it used that the glossary lacks (the job's console log lists them, except with `--private`), so the next chapter spells them the same; fix a spelling in the file (the app's own examples in `app/glossaries/` are never changed) |
| `-o FILE`, `--out-dir DIR` | Where the translation goes (one chapter / all of them) |
| `--force` | Translate again even if the output exists |
| `--private` | Page numbers and counts only on the screen; the stages' own output goes to the job's `private.log` |
| `--discard-job` | Delete the job as soon as the chapter is done |
| `--verbose` | The pipeline's own output instead of the progress line |

</details>

### Running unattended

`app/runner.py` translates every CBZ dropped in `~/s-translator-jobs/inbox/`, one at a time, and leaves the result
in `outbox/`. Start it by hand from `app/` with `.venv/bin/python -I runner.py`; `--once` stops when the inbox is
empty.

<details>
<summary><b>Folders and settings</b></summary>

```
~/s-translator-jobs/inbox/       chapter.cbz, and chapter.json for settings of its own
~/s-translator-jobs/outbox/      chapter.en.cbz and chapter.report.txt
~/s-translator-jobs/done/        the original, once its job finished
~/s-translator-jobs/failed/      the original, if its job couldn't finish after 5 starts
~/s-translator-jobs/runner.json  default settings, e.g. {"mode": "quality", "private": true, "to": "fr"}
```

</details>

## Fast or quality?

The speed and video memory figures are for Linux with an RX 6800 XT. Windows has
[its own for a 6 GB NVIDIA card](docs/windows.md#nvidia-cuda); on the CPU it is much slower.

| | Fast | Quality |
|---|---|---|
| **Text over artwork** | Painted over by LaMa | Redrawn by FLUX.2-klein; LaMa where a redraw fails its check |
| **50 pages** | About 7 min | 15–25 min |
| **Video memory** | About 11 GB | About 15 GB |
| **Everything else** | The same detection, OCR, translation and lettering | The same |

Balloons on flat or gradient backgrounds come out the same in both modes. The difference is text drawn over artwork:
hair, skies, scenery.

Fast softens the outer edge of LaMa repairs to preserve nearby artwork. Both modes share the OCR, translation
fidelity and lettering improvements. Ordinary JPEG/WebP pages avoid a redundant decode at unpack. The default models
are unchanged, and valid translation responses do not trigger extra requests. Incomplete or ambiguous replies take
a different retry path. See the [Fast mode verification notes](app/FINDINGS.md#fast-mode-quality-and-cpu-cost-2026-12-15)
for the overall changes, the [artwork comparison](app/benchmarks/results/fast_art.md) for visual examples and remaining misses,
and the [CPU replay instructions](app/benchmarks/results/fast_cpu_replay.md) for what the speed tests do and don't measure.

Quality mode has a quicker setting, **FLUX in 3 steps** (`--flux-steps 3`, "Quicker: FLUX in 3 steps" in the app,
`"flux_steps": 3` for the runner): each redrawn region takes a fifth less time, about a sixth of a long chapter.
It scores the same as 4 steps on the benchmark, but on one test page a small drawing right beside the text came
out smeared, so 4 steps stay the default.

## Other languages

English is the default. Both translators, DeepSeek and the offline Hy-MT2, also write these 34 (`--to CODE`, or
"Translate into" in the settings of either app), except Kazakh and Mongolian, which only DeepSeek writes in Cyrillic:

| Script | Languages |
|---|---|
| Latin | French `fr`, Spanish `es`, Portuguese `pt`, Italian `it`, German `de`, Dutch `nl`, Polish `pl`, Czech `cs`, Turkish `tr`, Vietnamese `vi`, Indonesian `id`, Malay `ms`, Filipino `tl` |
| Cyrillic | Russian `ru`, Ukrainian `uk`, Kazakh `kk`, Mongolian `mn` |
| Chinese, Japanese, Korean | Chinese `zh`, Traditional Chinese `zh-Hant`, Cantonese `yue`, Japanese `ja`, Korean `ko` |
| Right to left | Arabic `ar`, Persian `fa`, Urdu `ur`, Uyghur `ug`, Hebrew `he` |
| Indian | Hindi `hi`, Marathi `mr`, Bengali `bn`, Gujarati `gu`, Telugu `te`, Tamil `ta` |
| Tibetan | Tibetan `bo` |

Latin and Cyrillic are lettered in capitals in Shantell Sans, a hand-lettered font with every accent; the other
scripts in Noto fonts (`./setup.sh --models=fonts` or `.\setup.cmd --models=fonts`, 56 MB), right to left where
they are written so, with each script's own line breaking. Arabic, Persian, Urdu, Uyghur, Hebrew, the Indian scripts
and Tibetan also need FriBiDi. Windows setup installs a private copy. On Linux, most desktop distros have it
(the `fribidi` package; `./setup.sh --check` says whether it is there). Without it those scripts are refused with
that reason, and the other languages work. Each language is a job of its own: translating a chapter into French
doesn't replace its English. A balloon already in Japanese or Korean, translated into that language, is lettered as it was read.

Not yet: the names glossary is English only (it is left out, and says so, for other languages); English text already
on the page stays English; Thai, Khmer and Burmese (no spaces between words: they need a word splitter) and Mongolian
in its traditional script aren't offered.

## How it works

| Stage | What runs | Script |
|---|---|---|
| **Detection** | Koharu RF-DETR finds balloons, text, sound effects and panels; ogkalu RT-DETR gives a second opinion; a glyph segmenter masks the letters | `detect.py` |
| **Grouping** | One crop per text box, grouped into one block per utterance | `make_crops.py`, `group.py` |
| **OCR** | Hayai reads every crop and its script picks the language: Japanese → CPT-flex, Korean and Chinese → PaddleOCR-VL 1.6 | `ocr_route.py` |
| **Erasing** | Flat, gradient and card fills where the background allows; LaMa or FLUX.2-klein over artwork | `erase.py` |
| **Translation** | DeepSeek, one request per page with both OCR readings and the chapter's earlier pages (their text and the English they got) as context; Hy-MT2-7B offline | `translate.py` |
| **Lettering** | A comic font sized for the chapter and coloured like the original; a shorter line where the English doesn't fit | `letter.py` |

`app/pipeline.py` overlaps three lanes on different pages: detection, OCR and erasing, the translator (in
page order) and a pool of lettering processes. A page that fails at any step is kept untranslated and the job goes
on. Every stage was chosen by side-by-side tests on real pages; the measurements are in
[app/FINDINGS.md](app/FINDINGS.md).

## Models and licences

`setup.sh` or `setup.cmd` downloads each requested model from its own source at a fixed revision ([app/models.json](app/models.json));
none is redistributed here. `app/fetch_models.py --list` shows them all.

> [!IMPORTANT]
> Two models come with terms beyond open source: CPT-flex, the Japanese OCR model, is CC BY-NC-SA 4.0
> (non-commercial), and the Koharu detector was fine-tuned on Manga109, whose images are for academic use. Check
> them before any commercial use.

<details>
<summary><b>Every model and its licence</b></summary>

| Group | Model | Licence |
|---|---|---|
| base | Koharu RF-DETR layout detector | Other: Manga109 terms |
| base | ogkalu comic text and bubble detector | Apache-2.0 |
| base | Manga-Text-Segmentation-2025 | Not stated |
| base | Hayai OCR v2.5 and SigLIP 2 vision and preprocessor configs | Apache-2.0 |
| base | manga-ocr CPT-flex | CC BY-NC-SA 4.0 |
| base | PaddleOCR-VL 1.6 | Apache-2.0 |
| base | LaMa, anime and manga | Apache-2.0 |
| quality | FLUX.2-klein 4B, Qwen3-4B, FLUX.2 small decoder | Apache-2.0 |
| offline | Hy-MT2-7B | Apache-2.0 |
| fonts | Noto Sans SC, TC, JP, KR, Arabic, Hebrew, Devanagari, Bengali, Gujarati, Telugu, Tamil; Noto Serif Tibetan | SIL OFL 1.1 |

</details>

## Development

- Windows: [native checks and repair](docs/windows.md#check-and-repair). Use `.venv\Scripts\python.exe -I -X utf8` instead of `.venv/bin/python -I` from `app/`.
- `app/` holds the stage scripts, `pipeline.py`, the app and the benchmarks. Each stage also runs on its own, e.g.
  `.venv/bin/python -I erase.py <page>`.
- [app/FINDINGS.md](app/FINDINGS.md) records every measurement and decision, dated.
- Tests without a GPU, run from `app/` with `.venv/bin/python -I`: every `tests/*_test.py`, e.g.
  `.venv/bin/python -I tests/gui_test.py` (`tests/web_ui_test.py` drives the web app's page in a headless Firefox,
  if there is one; without it it exits 77). `edit_test` and the Edit text parts of the web tests need a finished
  private fast job of `samples/color/pages`, made once on the GPU (without one they say so and skip):
  `.venv/bin/python -I pipeline.py ../samples/color/pages --job out/edit_fixture/color --private`.
- The benchmarks and the stage scripts run on demo pages that aren't in git: other people's pages, published to show
  other manga translators and OCR models. `.venv/bin/python -I benchmarks/fetch_demo.py` downloads them from where
  they were found ([samples/demo/sources.json](samples/demo/sources.json)).
- `app/build_servers.sh` builds the GPU servers in AMD's ROCm container, into `app/out/servers`; `setup.sh` installs
  that tarball when it is there, else the published release.
- Coding agents: read [AGENTS.md](AGENTS.md) first.

<details>
<summary><b>Repository layout</b></summary>

```
s-translator          the command
s-translator-gui      the desktop app
s-translator-web      the web app, for a phone on the home network
setup.sh              Linux setup and checks
setup.cmd             Windows setup and checks
s-translator*.cmd     Windows command, desktop, web and runner launchers
LICENSE               MIT, for the code (third-party pages, fonts and models keep their own)
docs/images/          the screenshots in this README
app/                  the stages, pipeline.py, cli.py, gui.py, web.py, runner.py, FINDINGS.md
app/web/              the web app's page (HTML, CSS, JavaScript; no build step)
app/models.json       every model, pinned and checksummed (fetch_models.py)
app/tests/            tests and test inputs
app/benchmarks/       the benchmark scripts behind FINDINGS.md, their truth files and results
app/fonts/            lettering fonts (SIL OFL; DejaVu Sans under its own licence)
samples/color, zh/    test pages: Pepper&Carrot by David Revoy, CC BY 4.0 (LICENSE.txt in each)
samples/demo/         sources.json: the benchmarks' demo pages, fetched by app/benchmarks/fetch_demo.py
```

</details>

**Not done yet:** PDF input.

## Credits

- The pages in the screenshots: [Pepper&Carrot](https://www.peppercarrot.com) by David Revoy, episodes 6, 31 and 37,
  CC BY 4.0; the Korean and Chinese editions, translated into English by s-translator.
- Lettering fonts: SIL Open Font License (`app/fonts/OFL.txt`); DejaVu Sans under its own licence
  (`app/fonts/DejaVu-LICENSE.txt`); the Noto fonts for other scripts, downloaded by the installer, SIL Open Font License
  (`app/models/fonts_noto/OFL.txt`).
- Inference servers: [llama.cpp](https://github.com/ggml-org/llama.cpp) and
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), MIT.

## Licence

The code is under the [MIT License](LICENSE). Third-party material keeps its own licence: the Pepper&Carrot pages
(CC BY 4.0), the lettering fonts (SIL OFL, DejaVu's licence) and the models (see [Models and licences](#models-and-licences)).
