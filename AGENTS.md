# Notes for coding agents

Read `README.md` for what the project is and `app/FINDINGS.md` for why each component was chosen. This
file is the rules and the working habits that aren't obvious from the code.

## Hard rules

- **Never print, log or commit `.env`.** It holds the DeepSeek API key. The key may only be sent to the API address
  in `.env`'s `DEEPSEEK_URL` (default `api.deepseek.com`; https only, `translate.check_url`), which `translate.py`
  reads with `provider_settings()`.
- **No PyTorch FLUX.** FLUX runs only on stable-diffusion.cpp's `sd-server` (`FluxSdcpp`, `ERASE_ART=flux`). The
  diffusers version hard-hung the PC once and was removed (2026-11-12): don't bring it back.
- **GPU work runs on ROCm, never on Vulkan.** Vulkan compute (llama-server and sd-server on Mesa RADV) hard-hung this
  PC again and again under the pipeline's bursty load (display off, power cycle, `amdgpu: device lost from bus!`;
  FINDINGS, "Third hard hang" to "All on ROCm"). The servers are the HIP builds in `app/.tools/servers` (made by
  `build_servers.sh`; the first ones, `app/models/_src_llamacpp/build-hip` and `_src_sdcpp/build-hip`, stay for
  A/Bs), on PyTorch's ROCm libraries from the venv (`rocm_env.py`). The system `llama-server` and the `build-vk`
  folders are Vulkan builds: don't use them. On ROCm, the 107-page chapter that always hung ran through in both modes,
  but ROCm has hung once too (2026-11-13, with the PC in use and only PyTorch of ours on the GPU; FINDINGS, "Fifth
  hard hang"): the cause is not known.
  `GPU_MAX_HW_QUEUES=2` (set in `pipeline.py`/`erase.py`) is required: two HIP processes at the default 4 queues
  filled the card's 8 and stalled LaMa for minutes. Resizable BAR must stay on (BIOS): without it PaddleOCR-VL ran
  ~4× slower. Hardware and kernel settings are the owner's. Ask the owner before starting long GPU jobs, and run
  `app/sys_log.sh DIR` beside them: GPU and CPU sensors, VRAM and the kernel log, synced to disk every second so
  they survive a hang.
- **NVIDIA (the owner asked for it, 2027-01-01) is Windows only and opt-in**: `setup.cmd --backend=cuda`. Linux
  stays on ROCm. No chapter moves to the CPU on its own: it fails at once when the selected card is gone.
- **Only free pages in git.** The Pepper&Carrot pages (`samples/color`, `samples/zh`, CC BY 4.0) are the only
  pages committed. The benchmarks' demo pages (`samples/demo/`) are other people's: `benchmarks/fetch_demo.py`
  downloads them from where they were found, and only `samples/demo/sources.json` is in git. `samples/private/`
  (git-ignored) is for the owner's own pages. Keep every image made from a page that isn't free out of git: its
  outputs belong in git-ignored `app/out/`; `app/out/final/` holds only images of Pepper&Carrot pages.
- **Commit only when asked.** Before a push, check the history for secrets and large files.

## Settled decisions (don't reopen them)

- Translation: DeepSeek API, model `deepseek-flash`. Hy-MT2-7B (local) is only the offline fallback.
- Target language: English by default. Since 2026-12-14 (the owner's request, reversing "always English") also the
  34 other languages both translators write (`languages.py`, `--to`). Source language: detected automatically per
  crop.
- Three erasers for text over artwork stay selectable: LaMa (fast), OSOR-SDXL, FLUX.2-klein (best).
- The app offers a quality mode and a performance (fast) mode. They differ in the eraser for text over art
  (FLUX vs LaMa). OCR is the same in both: no 3-engine vote (measured: no gain with DeepSeek; dropped).
- FLUX runs 4 steps at 768 px. 3 steps are an option the owner asked for (2026-11-12: `--flux-steps 3`, the app's
  "Quicker: FLUX in 3 steps", the runner's `flux_steps`), not the default: a fifth less time per region, the same
  benchmark scores, but a small drawing beside the text smeared on a real page. 2 steps, a smaller picture and
  LaMa on easy regions were measured and dropped (FINDINGS, "Quality mode: can FLUX cost less?").
- Sound effects are not translated.
- Speed matters: the app must be reasonably fast. No per-page post-checks in production; only the cheap
  checks built into each stage (the FLUX redraw check with LaMa fallback, the letterer's `tight` flag).
  Regression suites are dev tools.
- Independent of the distro (2026-11-11): `setup.sh` provides everything (a pinned uv, uv's Python 3.12, the venv
  exactly as `app/uv.lock`, PyQt6 from PyPI for the desktop app, PyTorch's ROCm for the GPU servers). From the
  distro only the amdgpu kernel driver and glibc ≥ 2.35. Don't add a dependency on a distro package. One exception,
  the owner's (2026-12-15): FriBiDi (`libfribidi.so.0`), which the venv's Pillow loads from the system, for the 12
  languages in shaped scripts (Arabic, Hebrew, the Indian scripts, Tibetan); without it those are refused, with the
  reason, and everything else works.
- From a fresh clone (2026-11-12): `setup.sh` downloads the models (`fetch_models.py`, pinned and checksummed in
  `models.json`) and installs the GPU servers from the tarball `build_servers.sh` makes in AMD's ROCm 7.2.4
  container (portable: x86-64-v3, no OpenSSL, RUNPATH `$ORIGIN`, RDNA2–4), published as the GitHub release
  `servers-N` (a copy in git-ignored `app/out/servers` is used first). The owner chose the prebuilt tarball over
  building in the distro (that would need its ROCm SDK).
- A public release (the owner, 2026-12-13, reversing 2026-11-12's decision to stay private): the code under MIT,
  only free material in git, the GPU servers as a GitHub release.

## How to work here

- **Decide by measuring on real pages,** side by side, not by a model's reputation. Show the evidence
  (comparison images, numbers) and record it in `app/FINDINGS.md`, in its dated-section style.
- **Regression checks:** snapshot every stage's output, re-run, diff file by file, and look at every change
  before calling it intended. LaMa is deterministic and is the reference for erase A/Bs. FLUX output shifts
  slightly with GPU load order and VRAM use, so FLUX pages can't be compared bit for bit.
- **Python:** always `app/.venv/bin/python -I` from `app/`, the desktop app and its tests too (PyQt6 is in the
  venv). The venv is `app/uv.lock` exactly: a new package goes in `app/pyproject.toml`, then `uv lock` and
  `uv sync --inexact` in `app/` (`.tools/uv`; inexact keeps the OCR packages `setup.sh` installs from `models/`),
  never a bare `uv pip install`. `./setup.sh --check` checks the whole setup.
- **One GPU job at a time.** Check that no other `llama-server`, `sd-server` or Python GPU job is running
  first. To find processes use `ps -eo pid,comm,args | awk ...`; `pkill -f`/`pgrep -f` match their own shell.
- **Long jobs** (erasing many pages, FLUX, the 50-page benchmark) run in the background with a fresh "done"
  marker file; don't trust a marker left by an earlier run.
- Helper shell scripts and scratch outputs go in `app/out/` (git-ignored).
- **Don't edit `pipeline.py` or the stage scripts while a job or test runs:** every new process (a resume, a
  pool worker) imports the file as it is then, so a half-done edit lands in the middle of the run.
- **Start long runs detached** (`setsid nohup ... &`): a background task of the agent's session dies with
  the session.
- **The owner's media:** run it with `--private` (pipeline) or `"private": true` (runner) and read only the
  console, `timing.json` and the runner's report, never `private.log`, `translation*.json`, the crops or the
  pages, nor a names glossary their chapters ran with (`~/s-translator-jobs/web/glossaries`, any `--names` file of
  theirs): chapters add the names on their pages to it.

## Code map

- `app/` is the app's folder; the benchmarks are apart, in `app/benchmarks/`. The app is what `cli.py`, `gui.py`,
  `web.py` and `runner.py` import:
  `pipeline.py`, the stage scripts (`detect`, `make_crops`, `ocr_route`, `erase`, `group`, `translate`, `letter`),
  `ocr_engines.py` (the OCR engines by name), `osor.py`, `edits.py`, `reletter.py`, `rocm_env.py`, `chapters.py`
  (the front ends' chapters and pages, no toolkit), the desktop app's parts (`gui_*.py`) and the web app's (`web.py`,
  `qr.py`, the page in `web/`). `app/benchmarks/` holds the scripts behind FINDINGS (`*_bench.py`, `*_test.py`,
  `compare3.py`, `ocr_score.py`, `paddle_*.py`, ...), the OCR truth files and `results/`: the app never imports
  them. Their `ROOT` is the app's folder (its `out/`, `models/`, `fonts/` and modules), and they run from `app/`
  like everything else: `.venv/bin/python -I benchmarks/<name>.py`. Their pages, and the stage scripts' default
  (`samples/demo/full`), come from `benchmarks/fetch_demo.py`: 7 of the 9 pages FINDINGS measured on (two have no
  source to fetch them from). `app/tests/` is the app's tests only.

- Every stage is a script that works per page ("stem") and hands files to the next one under one output
  root: `out/detect/<stem>.*`, `out/crops/<stem>/`, `out/erase/<stem>.*`, `out/letter/<stem>.*`.
- `pipeline.py` imports the same per-page functions (`detect_page`, `crop_page`, `route_page`, `erase_page`,
  `translate_page`, `letter_page`, `shorten_page`) and points them at a job folder. Its output must stay
  identical to running the stage scripts one by one; `cmp_jobs.py` compares two such folders.
- Resuming: `<job>/progress/<stem>.<read|erase|translate>` marks (written after `os.sync()`), `translation_final.json`
  marks the shortening step, `_current.<lane>` the step in progress (a page that is in it at two stops is left out).
  `PIPELINE_KILL_AT=<step>:<stem>:before|after` (or `letter:first-pass`, `shorten:after`, `learn:after`) SIGKILLs the
  job at that point, for resume tests. On `--resume`, a change of glyph backend (`glyph` is present only for
  DirectML) repeats reading and later steps in place, keeping `edits.json`. Of the other options, `IMAGE_OPTS`
  (eraser, FLUX's steps, `--private`), the target language (`--to`; a job from before it is English) and the input
  start the job over (exit 3; a job from before `--flux-steps` counts as a 4-step job; test: `tests/flux_steps_test.py`, no GPU job, ~10 s); `LETTER_OPTS` (`--format`) only letter
  again (`forget_lettering`); any other change, or `--retranslate`, runs `forget_translation` (translate marks,
  translations, `letter/` and `final/` go; read and erased pages stay).
  Anything new that reading or erasing depends on belongs in `IMAGE_OPTS`. When a change to reading or
  erasing changes their output, bump that step in `pipeline.STEP_REVS`: older jobs then redo it on resume.
- GPU order: fast mode reads and erases page by page (each page goes to DeepSeek at once); quality mode reads
  every page first (`read_all`: PyTorch, then PaddleOCR-VL once), frees the readers, then erases with FLUX.
- `<job>/status.json` (class `Status`): pages per step, failures and the phase, rewritten every second and at
  each phase, with the run's `t0`. The command's progress line reads only this; a web page should too.
- NVIDIA on Windows: `cuda_runtime.py` (`requested()`: setup's choice, `.tools/cuda.json`, looked for by `setup.cmd`
  too; `available()`: the driver has a card now and the venv the CUDA PyTorch, else the pipeline says so and exits 6,
  as when DirectML fails: every chapter's problem, so the runner stops and keeps its queue). Without the choice the
  pipeline hides the card (a setup that stopped half way leaves the CUDA PyTorch). PyTorch comes from one of two
  conflicting dependency groups in `pyproject.toml`, `windows-cpu` (the default) or `windows-cuda`; the CUDA
  servers are in `.tools/servers-cuda` and load CUDA from `torch/lib` (`server_env`). llama-server and sd-server place
  their own weights by the card's free memory. Windows moves what doesn't fit into system RAM instead of failing, so
  `GpuLane` caps PyTorch at the free memory; under `SMALL_CARD_GB` fast mode reads every page before erasing, as quality
  mode does, and a crop too large for LaMa on the card is filled on the CPU. Tests: `tests/cuda_runtime_test.py` (no
  card); on a card, `setup.cmd --check --models=base --backend=cuda --test-page`.
- OCR calls: `ocr_route.reader` reads the crops a page still needs `BATCH` (32) per call with an engine that has
  `.batch`. Only Hayai has one, and it runs in float32: in the model's default fp16 a reading depended on the
  crops that shared its call (FINDINGS, "Speed: Hayai reads a page's crops together"). `pipeline.Timed.batch`
  counts every crop as a call. Test: `tests/ocr_batch_test.py` (no GPU, ~1 s).
- Names within a chapter: DeepSeek's reply for a page also lists the names it used. `translate.used_names` keeps
  the ones that are on the page (the source name in its text, the English in a balloon), the page's script entry
  stores them (`names`), and the translation lane (`translate.remember`; `translate.py` run on its own does the
  same) hands each later page the ones found in its text, in `name_list` with the owner's `--names` (which wins):
  a name keeps the English it got first. Only the names in the page's text are sent: the whole list coloured
  unrelated names. The glossary goes whole: sending only its names on the page was measured and dropped (FINDINGS,
  "Glossary names only on the pages that have them"). `shorten_page` keeps a line's names (a shorter line that lost
  one is not taken; a line that is nothing but a name is not asked). Hy-MT2 returns no names. Test:
  `tests/names_test.py` (no GPU, no network, ~1 s; FINDINGS, "Names within a chapter").
- Names from chapter to chapter (the owner's choice, 2026-12-14): when the translation lane ends, `translate.learn`
  adds the chapter's names that its `--names` glossary lacks to that file (`translate.py --glossary` does the same).
  An entry already there never changes; a name with an honorific (`HONORIFICS`) is not learned; the glossaries in
  `app/glossaries` and a file that isn't a JSON object of strings are left alone; a file that can't be written gets
  one line and the chapter goes on. `job.json` records the glossary a job was translated with, as digests
  (`names_glossary`, `pipeline.name_digests`, with what it added; `names_learned`, by the glossary's path, the
  digests of the names this chapter added: `pipeline.record_learned`); on resume a glossary that only gained names
  counts as unchanged, unless an added name is in a page already translated (`src`, and for DeepSeek also `alt`, as
  the requests had them); a changed or removed name translates again. Every read-and-write of a glossary (`learn`,
  the apps' saves) holds `translate.glossary_lock` (a lock on its folder: the file is replaced whole).
  How many were added goes to `timing.json` (`names_added`), `cli.names_line` under "done", and the chapter's note
  (`chapters.py`; `Chapter.learned`, from the job: `recount_learned`). Review names (both apps, on a finished chapter
  that added names): `chapters.learned_names` reads them from the job (`names_learned` for that glossary, the glossary
  as it is now, up to two of the chapter's balloons for each, from the script) and `chapters.fix_names` writes the
  owner's corrections into the glossary that was shown, only those names and only if each still has the English shown,
  never into `app/glossaries`; the chapter keeps its English until it is translated again (Save and translate again,
  only for a finished chapter). Desktop: `gui_panels.NamesReview`, a window of its own; web: `/api/chapter/ID/names`
  (the chapter's own glossary in the web app's folder only; refused if the chapter has another since: `file`) and
  `openNames` in `app.js`. Tests: `tests/series_names_test.py`, `tests/names_review_test.py` (no GPU, no network, a
  few seconds each); bench:
  `context_bench.py run` with `SERIES=1` or `SERIES=glossary` (FINDINGS, "Names from chapter to chapter").
- Context within a chapter: a DeepSeek page request carries `earlier_pages`, `translate.earlier` of the chapter's
  script entries before it: the last `EARLIER_PAGES` (8) pages, at most `EARLIER_LINES` (120) balloons, each
  balloon's source and English. The translation lane and `translate.py` run on its own build it the same way, from
  the script, so a resume gets the same context and nothing more is stored: a page whose translation failed, whole
  or in part, is left out; a page without text is an empty list; a line the shortening step shortened gives its
  `longer` English. The brief asks for English for every balloon, never an empty one: with the context, a file-name
  gag came back `""` and failed its page 7 times in 8 (FINDINGS, "Context, a second look"). English that still comes
  out with no word in it (`fix_cjk` stripped a line of source characters, "魔法！" to "！", a blank Hy-MT2 answer) stays
  in the script with empty text, marked `no_english`: the page doesn't fail, `letter.py` puts that balloon's original
  text back (layout `"why": "no English"`; a block of its own even when grouped with English), and Edit text can
  give it English (`tests/keep_source_test.py`). A `fix_cjk` retry that got no answer is a failed balloon instead,
  so resume asks again. `reletter.py` writes only its JSON answer to stdout (the apps parse it); the letterer's
  lines go to stderr.
  `translate.CJK` is every script the comic fonts lack (kana, ideographs, Hangul with its jamo, CJK punctuation,
  half-width forms). A line `fix_cjk` asks again gets the page's own names, its own listed names are kept, and a
  page's names are checked again against its final English (`tests/translate_guards_test.py`). The context cut the
  blind judge's errors by a quarter on 11 Japanese Pepper&Carrot episodes (DeepSeek); what no page shows (a
  character's gender) still needs `--about`. Hy-MT2 (offline, `translate.hy_translate`) gets the last 3 of those
  pages' source and English, at most 40 balloons and 3,000 characters (`hy_background`), and answers greedily
  (`translate.HY`): 5% fewer errors on held-out chapters (22% on the dev ones), at the same speed (FINDINGS, "Offline:
  greedy, and the earlier pages"). A reply whose balloons' object closes before `"names"` is read as it is
  (`translate.reply_object`); a balloon it lacks is still asked again. Tests: `tests/chapter_context_test.py`,
  `tests/translation_reply_types_test.py` (no GPU, no network, under a second). Benches: `benchmarks/context_bench.py`
  with `benchmarks/context_judge.md` (FINDINGS, "Context from earlier pages"), and the larger, harder
  `benchmarks/eval_bench.py` with `benchmarks/eval_judge.md`: Pepper&Carrot in Japanese, Korean and Chinese, the
  OpenMantra manga and Business Scene Dialogue, with dev and held-out test splits, for either translator
  (`BACKEND=hymt`, `HY`); its sets are fetched into `out/eval/` and never committed (OpenMantra and BSD are
  non-commercial licences).
- Other languages than English (2026-12-14; FINDINGS, "Other languages than English"): `languages.py` (standard
  library only) lists the 35 targets (`LANGS`, `Lang`: name, script, font, right to left, spaced, pyphen dictionary,
  leading, a capital to measure, a Noto width for long words (Tamil), a sample line). DeepSeek writes every one,
  Hy-MT2 all but Kazakh and Mongolian (`Lang.offline`: it wrote them in the Arabic and the traditional script, even
  when asked for Cyrillic; refused offline). Thai, Khmer, Burmese (unspaced: no word splitter) and traditional
  Mongolian script are not offered. English must stay byte for byte what it was (its prompts, lettering, `.en.cbz`
  and job names), but for one fix that applies to it too: the shortening step's guard below. `ds_system()` is
  `DS_SYSTEM` for English and
  `DS_OTHER` for the others; the letterer's English fonts and rules are untouched. `translate.TARGET["code"]` is the
  job's target (the entry's `lang`); `leak_re` is what `fix_cjk` asks again for (Japanese may keep kana and Han,
  Chinese Han and `・ー`, Korean Hangul, Hanja and `・ー`; for these, a Han character the target's font lacks counts as
  left over: `missing_han`); `says` finds a name in an unspaced language inside a word, and an inflected one by its
  stem (per language: Slavic case endings and alternations, Dutch and German `-s`, Indonesian and Malay `-lah/-nya`,
  endings after a virama, Arabic and Hebrew with or without vowel marks; tests in `languages_test`). A balloon read as
  Japanese or Korean passes through into that language when it holds nothing left over (as erased English does into
  English; not Chinese: the OCR reads Traditional as `zh` too). The letterer keeps Chinese and Japanese in order around
  brackets, never starts a line with `々ゝゞヽヾヵヶゎ` or a closing bracket, keeps `——` whole, and keeps French `? ! : ; »`
  with the word before and `«` with the word after. `letter.set_lang` (from the entry's `lang`, so
  `reletter.py` letters a fix in the job's language) picks the font: Shantell Sans (Bold, Informality 100) for Latin
  and Cyrillic, in capitals (Turkish keeps its dotted İ); Noto fonts (`models.json` group `fonts`,
  `models/fonts_noto/`) for the rest, drawn by Pillow's raqm (right to left, Indic shaping); `letter.units` breaks
  Chinese and Japanese between characters (closing marks and small kana stay with the one before, opening marks with
  the one after) and Tibetan after its syllable marks. The names glossary is English only: for another language
  `pipeline.py` leaves it out (a `say` line) and learns nothing; English text on the page (skipped as English) stays
  English. A missing font: `pipeline.py` prints FAILED and exits 2 before any GPU work, and both apps refuse the
  setting. Arabic, Hebrew, the Indic scripts and Tibetan (`languages.SHAPED`) need Pillow's raqm layout, and the
  venv's Pillow loads FriBiDi from the system (`libfribidi.so.0`): the one distro library this needs, kept so by the
  owner (2026-12-15). Without it `languages.raqm()` is False, `Lang.problem()` refuses those 12 (the pipeline exits 2,
  the apps say why), the other 23 letter without raqm's options, and `setup.sh --check` prints a note. The shortening
  step never takes a shorter line that copied in source characters (it did, into Polish). Outputs are
  `<name>.CODE.cbz`; `languages.output_code` takes such an input for an earlier output (the
  command skips it), except for the languages the app reads from (`READ_FROM`: a raw is often named `ch.ko.cbz`).
  So a translation is never written over someone's file: our CBZs in another language than English carry a ZIP
  comment (`languages.MARK`), and an unmarked file where a translation into a `READ_FROM` language would go
  (`languages.stranger`) is refused by the pipeline (`REFUSED: why` on the console, `--private` or not, exit 2; the
  command, both apps and the runner's report, `runner.last_refusal`, show the reason), `reletter.py`, the command
  (skipped, `--force` or not; one of our own marked translations among the inputs is skipped as an output,
  `languages.own_code`)
  and both apps (`chapters.out_problem`, which also refuses two chapters' translations in one file, and a
  translation that is another chapter's input: when adding, following or applying settings, and for Edit text); and
  the finished file is put in place by `languages.publish` (Linux's `renameat2`, from a short staging name no cleanup
  deletes, and nothing found under it afterwards that isn't ours is ever taken back: a rename that fails if a file turned up meanwhile, or a swap with the one there, swapped back if it isn't
  ours; if swapping back fails, that file stays under the staging name and the error says so; where the file system
  can't, exFAT, CIFS, NFS, a hard link stands in for the no-replace rename, and the file there is moved aside, looked
  at and put back unless it's ours; `languages.probe` tries the output folder before any GPU work, and a folder where
  neither works is refused), written into a temp file made new each time. The web app never takes, reads or sends a
  translation that is a link out of every `--browse` folder (`Library.leaks`). A chapter not started yet starts only with the current
  settings (both apps' `next()`): not while they can't be used, nor while it couldn't take them (Translate gives them
  again first, `start()`, but the desktop app never at the cost of English typed and not lettered). The runner checks its
  settings' types (and a file that can't be read, or a name too long for its translation's); a chapter's that can't
  be used go to `failed/` with a report, a bad `runner.json` stops it; each
  language of a file is a job of its own (`job_id`, `report_of`; the report's name is taken when the output's is,
  with a `job:` line that a resumed job checks and that its final report keeps; a refused job, exit 2 or 5, gets its
  report; a name that isn't UTF-8 doesn't stop it). The runner takes
  `"to"`. `pipeline.py` run by hand keeps another language's jobs in `out/jobs-CODE/` (English's in `out/jobs/`), and
  refuses a `--script` in another language than `--to`. A translation whose file name (with `.part`) would pass 255
  bytes is refused (`languages.too_long`); the runner names such an output `inbox file (N)`. The web app sends the
  settings just chosen, one save after another, before Translate, Resume or Translate again, and starts nothing when
  a save was refused. Test: `tests/languages_test.py` (no GPU, no network, ~3 s: all 35 lettered on a test page, the
  prompts per target, the leaks, names, job and file names, publishing, the runner's names and reports).
- Text boxes: `make_crops.merged_boxes` gives the boxes to read (`crop_page`) and, with `union=True`, to erase
  (`erase_page`): Koharu's text boxes, and ogkalu's where no box covers them. With the page's glyph mask, a covered
  ogkalu box of which a part is in no box (`unread_line`: a line of which Koharu boxed one end) is the box, in
  place of the pieces inside it; `group.group_blocks` would join a second box beside the piece in the order of
  vertical text (guarded by the whole row’s aspect ratio and glyph evidence in `group.orientation`). The letterer's caption area
  (`letter.caption_box`: text in a band of one colour) ends at text still on the erased page. A line that starts
  with its speaker's name and a colon is never a repeated sound (`erase.repeated_sound`). Tests:
  `tests/unread_line_test.py`, `tests/caption_band_test.py`, `tests/big_sound_test.py` (no GPU, seconds; FINDINGS,
  "Two sentences in one subtitle strip").
- Robustness: `pipeline.normalized()` (EXIF rotation, transparency on white, 16-bit to 8-bit at unpack),
  `safer()` (one retry: ≤ 8 MP after a read OOM, LaMa after a FLUX/OSOR failure), `auto_workers()` (lettering
  processes from free RAM), `letter.keep_source` (original text back where no English fits, or where the translator gave none),
  `detect.lean_mask_postprocess` (RF-DETR masks upsampled in chunks). The awkward-page test CBZ:
  `tests/make_awkward.py` (writes `out/awkward/awkward.cbz`).
- Input limits for other people's files (`pipeline.LIMITS`, `check_inputs`/`check_archive`/`check_page`): sizes
  from the ZIP headers before anything is unpacked (per file, total, compression ratio, files, pages) and pixels
  per page; over them `pipeline.py` prints `INPUT REFUSED: ...` and exits 5 (the CLI says REFUSED, the runner
  moves the file to `failed/`). Test: `tests/input_limits_test.py` (no GPU, ~2 s).
- `gui.py` (the `s-translator-gui` launcher) is the desktop app: a front end over `cli.py`, nothing of its own
  on the GPU side. `gui.py` itself is the start (arguments, one window per list, the menu entry, the error log);
  the app is in its parts, each importing only the ones before it: `gui_qt.py` (PyQt6, else PySide6),
  `gui_look.py` (colours, style sheet, icons, small widgets), `gui_jobs.py` (the pages as QImages; `Chapter`,
  `Page` and the job-folder readers are `chapters.py`'s, shared with the web app and imported here, so `gui.NAME`
  still finds them), `gui_panels.py` (the chapter rows, the settings with the DeepSeek provider's window, the Pages
  panel, Review names),
  `gui_viewer.py` (the page viewer and Edit text) and `gui_window.py` (`Main`). The parts never import `gui`
  (run by the launcher it is `__main__`). Tests and scripts use `gui.NAME` for everything: `gui.Whole` reads NAME
  from the part that
  holds it and, when a test swaps one (`gui.deepseek_key = ...`), sets it in every part that uses it. It runs one `cli.py` process per chapter from its list (QProcess under
  `setpriv --pdeathsig TERM`), reads the job's `status.json` with `cli.read_status`/`cli.Pace` (the job folder
  from `cli.job_dir`), parses the command's `say()` lines (`waiting:`, `done:`, `REFUSED:`, `FAILED`,
  `page N: kept untranslated`), and stops it with SIGTERM. It runs in the venv on PyQt6 from PyPI (its own Qt:
  the Fusion style in the desktop's colours; `QT_QPA_PLATFORMTHEME=xdgdesktopportal` gives it the desktop's file
  dialogs) and imports `cli.py` (and through it `pipeline.py` and `runner.py`): keep their top-level imports
  standard-library only (the app starts at once, and PySide6 or a distro's PyQt6 still work). Its list: `~/s-translator-jobs/gui.json` (one window per list: a second launch hands its
  inputs to the open window over a QLocalServer). Progress also goes to the window title and the taskbar
  (`com.canonical.Unity.LauncherEntry` for `s-translator.desktop`). The Pages panel and page viewer read the job
  folder as the pipeline leaves it (`chapters.job_pages`): `job.json`'s pages, `pages/<file>`, `erase/<stem>.ours.png`
  once `progress/<stem>.erase` exists, `final/<stem>.*` once it has been still for 0.4 s, and
  `progress/_current.<lane>` (only while the chapter runs: a stopped job leaves them behind); if the pipeline moves
  any of these, change `job_pages` (and `tests/fake_pipeline.py`) with it. An exception no slot catches goes to
  `~/s-translator-jobs/gui-errors.log` instead of aborting the app (PyQt's default); it can hold page and file
  names, so for the owner's media treat it like `private.log`. Its look (`gui_look.py`) is its own, made from the palette so it
  follows the desktop's light or dark theme: `Tones` (the colours: text shades of Breeze's state colours that read
  at 4.5:1, which `gui_test` checks in a light and a dark palette; a new colour goes there, never as a literal),
  `Tones.css()` (the window's style sheet; widgets named `btn`, `iconbtn`, `ghost` and `link` take its button
  styles, and every control but the radio buttons shows keyboard focus), the line icons in `GLYPHS` (drawn in the palette's colours by
  `Glyph`; `icon()` takes a `GLYPHS` name or a theme icon name, mapped by `THEME_GLYPH`) and the check box tick (`icons/check-white.svg`,
  `check-ink.svg`). Test: `tests/gui_test.py` (no GPU, offscreen, ~1 min: the real `cli.py` drives
  `tests/fake_pipeline.py`). Any script that opens the app's window sets `DBUS_SESSION_BUS_ADDRESS` to nowhere,
  as the tests do: else its progress shows on the owner's taskbar icon and its notifications on their desktop.
- The DeepSeek provider: `.env`'s `DEEPSEEK_URL` (default DeepSeek's own API), `DEEPSEEK_API_KEY` and `MODEL`.
  One reading for everything, `translate.provider_settings`: each from the environment where it has a value (an
  empty one doesn't count), else `.env`'s first value, else the default. A process resolves its provider once, at
  its first request (`translate.ds_provider`), so a change while a chapter runs is used from the next chapter,
  never in part. The address must pass `translate.check_url` (one line, https, a host, no user, query or fragment);
  requests send a User-Agent (a gateway refused Python's default). The desktop app sets the three lines
  (`gui_panels.ProviderWindow`, through `chapters.set_provider`: the other lines kept, a `.env` that can't be read
  or isn't text never written over, a temporary file of the owner's only, the key never shown and kept when its
  field is left empty); `chapters.provider` says which (the host, never the key). Test: `tests/provider_test.py`
  (a `.env` in a temporary folder, never the repo's; no network).
- `chapters.py` (standard library only) is what the two front ends share: `Chapter` (a chapter in a list, its
  settings, its `cli.py` command, and a run as its front end follows it: `begin()`, the command's `say()` lines in
  `heard()`, `status.json` in `progress()`, the exit in `ended()`, the row's line and badge in `detail()` and
  `badge()`), `Page`, `job_pages`, `input_pages`, `carry`, `job_busy`. A change to `cli.py`'s `say()` lines, or to
  what a state is called, is made here once for both; `gui_test` and `web_test` both check it.
- `web.py` (the `s-translator-web` launcher) is the web app, for a phone on the home network: off unless it is
  started, on `127.0.0.1` unless `--lan`. Like the desktop app it is a front end over `cli.py`: `Library` is the
  desktop app's `Main` without the window (its own list, `~/s-translator-jobs/web/web.json`; the command's job
  folders and GPU lock; one `cli.py` at a time under `setpriv --pdeathsig TERM`, started by the thread that reads it
  to its end, because the death signal follows the thread). Every `Library` method that reads or changes the list
  holds `Library.lock`; `Handler` never writes to a socket while it holds it (`held()`), and `reletter.py` runs
  outside it. Standard library only (`http.server`), plus Pillow, imported when first needed, for `Pictures`
  (thumbnails and the viewer's pages as JPEGs, kept in memory by version). Chapters are uploaded
  (`~/s-translator-jobs/web/uploads/<batch>/`: archives a chapter each, page images together one; the translation
  lands beside them and both go with the chapter) or picked under a `--browse` folder (nothing of those is ever
  deleted). What keeps it safe, and has to stay: nothing under `/api` without the cookie (`Access`: the code in
  `access.json`, mode 600, the browsers' tokens as SHA-256, the wait after `FREE` wrong codes); every POST and
  DELETE needs the `X-S-Translator` header and, where the browser sends one, a same-origin `Origin`; a file is only
  ever reached through a chapter's own scan (`Library.version`), an upload's `safe_name`, a glossary's name or a
  path under a `--browse` folder (`inside`); only an upload's own files are deleted (`remove`); a glossary saved
  under the name it was opened with is refused if the file changed since (`file_version`: a chapter learned names),
  and Review names writes only the chapter's own glossary there, name by name;
  `.env` is only looked at for whether the key is there (`deepseek_key`) and the API's host (`provider`), and no
  page offers to set either; no request is logged or put on the terminal
  (`Server.handle_error`: a browser that went away is no error), and `web-errors.log` (tracebacks: it can hold file
  names) is like `private.log` for the owner's media. The page is
  `app/web/` (`index.html`, `app.css`, `app.js`): no build step, nothing loaded from another site, and never HTML
  built from text (names and page text only become text nodes; the page's CSP allows no inline script or style).
  Its colours are `gui_look.Tones` on Breeze's light and dark palettes, copied into `app.css`: a new one goes in
  both. It asks `/api/state` every second while something runs (3 s otherwise), `/api/chapter/ID/pages` while a
  chapter is open, and a change's answer carries the list (`state`); Edit text's drafts live in the browser
  (`localStorage`). `qr.py` draws the address for the terminal. Tests: `tests/web_test.py` (over HTTP, no GPU,
  ~1.5 min) and `tests/web_ui_test.py` (the page in a headless Firefox over its Marionette port, a phone's size and
  a desktop's, ~40 s; exit 77 without Firefox); both take a finished private fast job of `samples/color/pages` for
  Edit text, as `edit_test` does, and say so when there is none. A test or script that starts the web app gives it
  its own `--home` and `127.0.0.1`.
- Fixes by hand (the page viewer's Edit text): `edits.py` keeps them in `<job>/edits.json`, keyed by the script
  block's crop files and the source text they were written for; `pipeline.py` letters `edits.apply(...)` of the
  script (the script files stay the machine's translation) and `translate.shorten_page` leaves fixed blocks alone;
  `reletter.py` (venv, CPU; run by the desktop app and by the web app) lists a page's balloons and letters one page
  again into the `.en.cbz`, writing the
  fix under the job's lock (`<job>.lock`, which `pipeline.py` holds for its whole run, so the two never work on one
  job at once). Without an
  `edits.json` the pipeline's output is byte for byte what it was. Test: `tests/edit_test.py` (no GPU; needs a
  finished private fast job of `samples/color/pages` under `app/out/`, else it says so and skips; the fake-pipeline
  tests run on those pages too, and count them: no test may depend on a page that isn't in git).
- `runner.py` runs `pipeline.py --resume` per CBZ from an inbox. It is started by hand; the owner decided
  against running it as a system or user service (don't propose one).
- `setup.sh` (repo root) sets up and checks everything without touching the system: `app/.tools/uv` (pinned,
  checksum), uv's Python 3.12, `uv sync --frozen --inexact` of `app/uv.lock`, the models (`fetch_models.py`;
  `--models=GROUP,...`), the OCR packages from `app/models` (editable), the GPU servers into
  `app/.tools/servers` from `app/out/servers/s-translator-servers-N.tar.xz` when it is there, else from the GitHub
  release `servers-N` (`SERVERS_VERSION`, `SERVERS_SHA256`, `SERVERS_URL`; `SERVERS_TARBALL=FILE` another file), then
  checks the GPU, the models (by size; `fetch_models.py --verify` re-hashes), the servers' libraries (`ldd` with
  `rocm_env`'s environment) and `.env` (whether it exists, never its content). `UV_PROJECT_ENVIRONMENT=DIR` builds
  another venv (to test it from scratch).
- `fetch_models.py` (standard library only) and `models.json`: every model folder's source (a Hugging Face repo at a
  revision, a URL, or a git commit), its files with size and SHA-256, its group and licence. A new model, or a new
  revision, goes in `models.json` with its hashes, checked against the upstream ones. `build_servers.sh`: the
  servers' pinned commits, image and flags; with any change raise its `VERSION` (and `setup.sh`'s), build with
  `--clean`, put the tarball's SHA-256 in `setup.sh`, publish it as the release `servers-VERSION`, run `./setup.sh`.
- `cli.py` (the `s-translator` launcher at the repo root) runs `pipeline.py` once per chapter, in its own
  session, with output to `~/s-translator-jobs/cli/<job>.console.log`; the progress line comes from the job's
  `status.json`. `runner.GpuLock` (`~/s-translator-jobs/gpu.lock`) keeps the command and the runner off the GPU
  at the same time; the command decides resume/reuse only once it holds the lock. Job folders are
  `<name>-<sha256_of[:12]>-<mode>` (`cli.job_mode`: `fast`, `quality`, or `quality3` with `--flux-steps 3`, so a
  3-step job never replaces the 4-step one, and `-CODE` after it for another language than English, `fast-fr`; the
  desktop app and the web app name them the same way); a finished one (`progress/_complete`) is kept 14 days and run again with
  `--retranslate`, an unfinished one 30 days since it last moved.
- Servers and lettering workers get SIGKILL when their job dies (`die_with_parent`, PR_SET_PDEATHSIG):
  llama-server ignores SIGTERM while it loads a model and stayed behind holding ~8.5 GB.
- Environment variables:
  - `BENCH_OUT`: the output root (default `app/out`); `PAGES_DIR`: where the page images are.
  - `LLAMA_SERVER`, `SD_SERVER` (`SD_CLI` in `benchmarks/sdcpp_test.py`): another server binary than the build in
    `.tools/servers` (A/B).
    Every server starts with `rocm_env.server_env()`: `LD_LIBRARY_PATH` to PyTorch's ROCm (links by soname in
    `.venv/rocm-lib`) and the binary's own folder; `eval "$(.venv/bin/python -I rocm_env.py BINARY)"` to start one
    by hand.
  - `PADDLE_OFF=1`: no PaddleOCR-VL server; Hayai reads Korean/Chinese (a test switch).
  - `ERASE_ART`: `lama` | `osor` | `flux` (the over-art eraser); `FLUX_STEPS=3`: FLUX's quicker setting in
    `erase.py` run on its own (the pipeline's `--flux-steps`); `SDCPP_URL`: use an sd-server managed elsewhere;
    `ERASE_OUT`: erase output folder.
  - `LETTER_SCRIPT`: the translation to letter; `LETTER_OUT`: letter output folder.
  - `S_TRANSLATOR_PIPELINE`: what `cli.py` runs instead of `pipeline.py` (`tests/fake_pipeline.py` in the GUI
    test); `S_TRANSLATOR_GUI_PYTHON`: the Python the `s-translator-gui` launcher uses (default the venv's).
  - `DS_THINK=1`: DeepSeek thinking mode (better on damaged OCR, ~5× slower), the same as `--think`; ignored
    with Hy-MT2.
