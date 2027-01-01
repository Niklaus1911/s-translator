# Bake-off findings (2026-11-05)

Everything here was measured on this PC (RX 6800 XT, ROCm PyTorch 2.13) using the demo pages in `samples/demo`
(since 2026-12-13 not in git: `benchmarks/fetch_demo.py` downloads 7 of the 9 from where they were found; see
"Ready for a public release: only free pages in git").
To rerun: `benchmarks/ocr_bench.py`, `benchmarks/ocr_score.py`, `detect.py`, `make_crops.py`, `erase.py`,
`benchmarks/compare3.py`. (Since 2026-11-12 this folder is `app/`, not `bench/`, and the benchmark scripts, the
truth files and `results/` are in `app/benchmarks/`, the two `tests/paddle_*` scripts too; the sections below
name paths as they were.)

## Where things stand (2026-11-12)

What the pipeline uses now, and the section that measured why. The dated sections below are the evidence; some
of what they describe was replaced later.

| Step | What runs | Why |
|---|---|---|
| Detection | Koharu RF-DETR-seg and ogkalu RT-DETR-v2, boxes merged only with a similar-sized partner; glyph mask from Manga-Text-Segmentation-2025 | each detector catches text the other misses ("Detection", "Erasing v2") |
| OCR | Hayai reads every crop (a page's crops in one call, in float32) and its script picks the language; Japanese → CPT-flex, Chinese/Korean → PaddleOCR-VL 1.6 on llama-server (Hayai's reading where Paddle hard-fails); both readings go to the translator | the best engine per language ("OCR"); a 3-engine vote didn't improve DeepSeek's English ("OCR vote") |
| Erasing | flat, gradient, paper and tag fills where they are safe; over artwork LaMa (fast mode) or FLUX.2-klein on sd-server (quality mode), with a redraw check that falls back to LaMa; OSOR-SDXL selectable | only FLUX redraws detailed art; OSOR ties only on smooth bubbles ("Erasing v2"); 3 steps are an option, not the default; a smaller picture and LaMa on easy regions were measured and not taken ("Quality mode: can FLUX cost less?") |
| Translation | DeepSeek flash, one request per page with the chapter's last 8 pages (source and English), both OCR readings, the name list and the English earlier pages gave the names in its text; tight balloons get a shorter line; Hy-MT2-7B offline | DeepSeek repairs OCR errors and makes about half the meaning errors ("Translation: Hy-MT2-7B vs DeepSeek flash"); the earlier pages cut errors by a quarter, wrong-person errors by a third ("Context from earlier pages") |
| Lettering | Comic Neue Bold, automatic grouping into utterances, one size per chapter, hyphenation as a last resort, the source text kept where no English fits; sound effects stay as drawn | "Lettering v1", "Lettering v2", "Sound effects on paper", "Big sound effects that don't repeat" |

**Modes and speed.** Fast mode reads and erases page by page, so DeepSeek starts at once; quality mode reads every
page first, frees the readers, then erases with FLUX ("Fast mode page by page again"). The owner's 107-page Chinese
chapter: 10.4 min fast, 43.8 min quality ("All on ROCm"). Since then Hayai reads a page's crops in one call, 4x
faster with the same readings: 19% off a 9-page fast job ("Speed: Hayai reads a page's crops together"); the
chapter has not been run again.

**The machine.** Everything runs on ROCm: Vulkan compute hard-hung the PC again and again ("Third hard hang" to
"All on ROCm"). On ROCm it has hung once, on 2026-11-13, with the PC in use and only PyTorch of ours on the GPU;
the cause is not known ("Fifth hard hang"). `GPU_MAX_HW_QUEUES=2` and Resizable BAR are required ("All on ROCm", "PaddleOCR-VL slow: the
256 MB BAR"). `setup.sh` provides everything but the amdgpu driver and glibc: Python, the venv, the models and the
GPU servers ("Independent of the distro", "Public release: models and GPU servers from a fresh clone").

**Around the pipeline.** The command and the runner ("Unattended running"), limits for other people's files
("Input limits"), the desktop app ("Desktop app"), fixes by hand ("Fixing a translation by hand") and the web app
for a phone on the home network ("Web app").

**Removed (2026-11-12):** PyTorch FLUX, the OCR vote, the typical-OSS comparison eraser and the CJK target
lettering. **Still open:** dense black-and-white manga is tested on few pages ("Open items").

## OCR

Scored against hand-checked text (`ocr_truth.json`, `page_truth.json`). Furigana is excluded from the truth.
The comparison ignores typography only: full-width vs half-width, ellipsis style, and the length of
stretched ー marks and dashes.

**Japanese, 46 crops** (13 hard test crops plus 33 bubbles cut from 3 pages)

| Engine | Exact | CER | s/bubble | Notes |
|---|---|---|---|---|
| **CPT-flex** (`muscgab/manga-ocr-base-CPT-flex`) | 41 | **1.17%** | 0.03–0.08 | best single engine; CC BY-NC-SA (fine for personal use) |
| charspot-small | 38 | 1.56% | 0.02 | |
| Hayai v2.5 Nova | 39 | 1.95% | 0.15–0.22 | needs `use_cuda_graph=False` on AMD (otherwise segfaults) |
| nar-small | 39 | 2.14% | 0.10 | |
| PaddleOCR-VL-For-Manga | 38 | 2.33% | 0.72 | |
| Baberu | 40 | 2.92% | 0.13–0.38 | strong on symbols (〝〟) and SFX; weak on pixel fonts |
| manga-ocr (what most OSS tools use) | 40 | 3.70% | 0.07 | garbled a whole bubble on the colour page |
| PaddleOCR-VL 1.6 | 34 | 4.09% | 0.6 | reads furigana into the text, which is bad for translation |
| **vote: Baberu + CPT-flex + manga-ocr** | **44** | **0.39%** | — | the 2 misses were bubbles where CPT-flex alone was right |

**Chinese, 13 bubbles:** PaddleOCR-VL 1.6 got 12/13 (CER 0.85%). The only miss was the dash after 呼, which
doesn't change the meaning. Hayai got 10/13, Baberu 10/13.

**Korean, 2 bubbles:** PaddleOCR-VL 1.6 and Hayai both got 2/2. This sample is too small; it needs real webtoon pages.

**Proposed setup:**
- Japanese: CPT-flex as the primary engine. Run 2 more engines and use a tie-break weighted towards CPT-flex.
  Plain majority voting lost 2 bubbles that CPT-flex had right.
- Chinese and Korean: PaddleOCR-VL 1.6, run through `llama-server`.

## Detection

- Koharu RF-DETR-seg (`mayocream/koharu-layout-rfdetr-seg-2xl-1152`) gives text, SFX, bubble and panel masks
  in 0.4–0.6 s per page.
- ogkalu RT-DETR-v2 caught a bubble Koharu missed (呼——). Koharu caught SFX that ogkalu missed.
  **Use both and merge overlapping boxes into their union.** Keeping only the smaller box left the フ of フッ
  un-erased.
- Glyph mask: `a-b-c-x-y-z/Manga-Text-Segmentation-2025` (U-Net++), run in 1024 px tiles to fit in GPU memory.
  It is accurate on the letters themselves, but it does not include the white outline around text drawn over art.

## Erasing (`erase.py`)

Each text region uses the cheapest method that is safe for it:
1. **Plain background (flat fill).** Inside a bubble, or on plain paper.
   - Background is sampled ≥10 px away from the letters, to skip JPEG ringing.
   - Mask = everything in the text area that differs from the background (letters, dots, circles, faint
     fringes), plus an 8 px margin. Sharp lines such as panel borders are never painted over.
   - Fill copies real paper pixels, so the paper grain matches.
   - Outside bubbles the test is stricter: any faint art (blossoms, shading) sends the region to LaMa.
2. **Smooth gradient.** A fitted quadratic surface; the same masking rules apply.
3. **Over art.** Manga-tuned LaMa (`anime-manga-big-lama.pt`, fp32), at native resolution.
   - It runs one region at a time, with 128 px of context, and masks all other text in the crop.
   - Mask = glyphs + the whole connected contrasting outline + **≥16 px margin**. Measured: 8 px left white
     halos; 16 px was clean.

**Result vs. a typical OSS baseline** (fixed dilation, whole page shrunk to 2048 px, one LaMa pass); see
`out/erase_comparison.png`:
- **Bubbles and plain backgrounds:** ours is clean at 100% zoom, and at 8× contrast no letter shapes remain.
  The baseline leaves dots, circles, small kana and specks, and at 8× contrast shows faint traces of the
  old letters.
- **Text over complex art** (hair, see-through bubbles, blossoms): both are imperfect. Ours is roughly on par
  with the baseline, sometimes slightly worse (a faint band on blossoms, a continued line in a see-through
  bubble). **Not good enough yet.**

## Erasing v2: fixes for the six failure cases (2026-11-06)

**What not to erase**
- **Regions already in English** ("HAPPY", "ABYDOS", copyright lines). A quick Hayai OCR read per region
  decides this; dots or "!?" alone do not count as English.
- **Sound effects drawn over artwork.** A region counts as SFX when ≥70% of its box lies inside a Koharu
  onomatopoeia box. SFX on plain backgrounds (合格 on a sheet of paper) are still erased.

**Detection merge fix.** A large ogkalu box covering a whole column used to inflate every line box to the full
column, which erased the drawings inside it. Boxes are now merged only with a partner of similar size
(≤2.5× the area), and duplicates are dropped.

**New fill methods, in order:**
1. **Bubble or plain background:** as in v1. The background sample now excludes *all* text on the page, not
   just the current region.
2. **Black-and-white paper (scans).** Conditions: bright (>225), colourless (p90 chroma <12), and no dark
   artwork in the text area. Only marks that are mostly letters (≥30% covered by the glyph mask) are
   erased, plus tiny specks such as furigana dots. Drawings, the small speech bubble and its arrow survive.
3. **Small objects with printed text (tags, armbands, signs).** How it works:
   - the object = the largest connected area of the dominant colour in the text box;
   - text = whatever that area encloses (holes);
   - everything connected to the box edge (borders, paper clips) is left alone.

   Safety checks, in order:
   - convexity ≥0.93 (outlined text over art measured 0.66–0.84, real tags 0.95–1.04);
   - no light outline around the letters;
   - text boxes >9000 px qualify only if the area is truly flat;
   - the fill is Telea interpolation from clean object pixels plus re-applied grain;
   - self-check: the fill must not differ from the object around it by more than 2.5 levels.
4. **Over art:** **FLUX.2-klein-4B** inpainting (diffusers `Flux2KleinInpaintPipeline`, bf16, 4 steps,
   768 px, precomputed "text removal" prompt from `dreMaz/flux2-klein-inpaint`, no text encoder), with a
   1–2 px soft blend at the edge. About 20 s per region on the RX 6800 XT. 4 steps look the same as 8.
   LaMa is still available as a fallback (`ERASE_ART=lama`).

**FLUX vs LaMa** on the hard cases (`out/flux/`): text over black hair is redrawn as clean hair, ear and neck,
where LaMa smeared. Cherry blossoms are painted in matching detail, where LaMa blurred them and left a band.
A glow bubble with a character behind it gets continued clothing lines, where LaMa left streaks.

## Full 9-page run with FLUX (2026-11-06)

About 20 s per over-art region.
| Page | Time | FLUX regions |
|---|---|---|
| Art-heavy colour page | 6.4 min | 19 |
| `koharu_det_1` | 50 s | 2 |
| `mt_example` | 18 s | 1 |
| The other six pages | under 1 s each | 0 |

FLUX colour handling:
- A colour-drift correction measures FLUX's colour shift outside the mask and removes it inside.
- On smooth surroundings, the low-frequency colour comes from a smooth fill of the surroundings, while FLUX's
  fine detail is kept.

Still visible on close inspection:
- A very faint patch in the see-through yellow bubble and the plain yellow bubble (clear only at 4× contrast).
- A faint lighter trace of 合格 on the paper (visible at 2×).
- 員 on the armband and two characters in the column (す, 3) were never detected.
- The round ramen-package drawing in the column is erased.

**Faster alternatives to FLUX (research, 2026-11-06, not benchmarked yet)**
1. **Same FLUX.2-klein-4B on stable-diffusion.cpp** (HIP or Vulkan, flash attention, GGUF Q8/Q4). A reported
   RX 7800 XT 1024 px run at 4 steps went from 22 s to 10 s. Expected 2–4× faster here (gfx1030 lacks the
   rocWMMA fast path, so unverified). Koharu ships this exact pipeline. Risk: the precomputed dreMaz prompt
   embedding cannot be loaded there, so it needs a text prompt.
2. **OSOR** (ECCV 2026, one-step object removal): best scores on its AnimeEraseBench and TextEraseBench.
   - The SDXL variant takes one step at 512 px (~0.5 s on an A100), with quality between LaMa and FLUX.
     A candidate for a "balanced" mode.
   - The FLUX variant needs the 12B FLUX.1-Fill, too big for this card without quantisation.
3. **FLUX.2-klein-9B on sd.cpp**: higher quality at roughly today's speed, if the sd.cpp speedup holds.
   Non-commercial licence; 15 GB RAM is tight.

Quick wins inside the current PyTorch setup:
- 512 px for small regions.
- Trim the 512-token padded prompt embedding.
- fp16 instead of bf16 (RDNA2 has no native bf16).
- FLUX.2 small decoder.

Ruled out: FLUX 3 Klein (16 steps, no hard-mask inpainting), Qwen-Image-Edit (20B), Z-Image-Turbo inpaint
(about 2× slower), ObjectClear/OmniEraser (slower, lower scores), MI-GAN/MAT/AOT (LaMa-level).

**OSOR-SDXL, measured (2026-11-06, `osor_test.py`, `out/osor/`)**

Setup:
- Model: SDXL-inpainting-0.1 fp16 base plus OSOR phase-2 weights (rank-256 LoRA and a 5-channel conv_out
  with an alpha head). All 1544 tensors load, with `weights_only=True`.
- One step at t=400, bf16, with OSOR's fixed prompt "Remove the instance of object".
- Small crops are upscaled so the short side is 512. Without this, small regions keep ghost letters.

Speed: **1.2–1.5 s per region** on the RX 6800 XT, about 15× faster than FLUX.

| Region | OSOR | FLUX |
|---|---|---|
| Text over black hair | text gone, hair blurry and simplified (LaMa-like) | redrawn hair, ear and neck |
| Cherry blossoms | pale blur, no band | detailed blossoms |
| See-through yellow bubble | faint patch, slightly fainter than FLUX's | faint rectangular patch |
| Glow bubble, character behind it | ≈ equal | ≈ equal |
| Plain yellow bubble | ≈ equal (faint) | ≈ equal (faint) |

Conclusion: OSOR is as good as FLUX on smooth or soft regions and far worse on detailed artwork.
Proposed use:
- **Performance mode:** OSOR instead of LaMa for over-art regions (about 1.3 s each, no worse than LaMa
  anywhere tested).
- **Quality mode:** route by detail. OSOR where the surroundings are smooth, FLUX where they are detailed
  (line art, hair, textures). On the art-heavy colour page most of the 19 FLUX regions are bubbles and glows,
  so this should cut 6.4 min to roughly 2 min.

**Three-eraser comparison (2026-11-06)**

*Real pages* (22 over-art regions, `out/compare3/`):
- About 13 ties (plain bubbles, glows).
- FLUX clearly best on 4: hair, blossoms, background lines, and a drawn mouth that was a false detection.
- FLUX redrew the character on 2 (委 on the armband, ワ).
- LaMa left ghosts on 2. OSOR turned the armband into a dark smear.

Time on the art-heavy page: LaMa 13 s, OSOR 34 s, FLUX 6.5 min.

*Scored benchmark* (`synth_bench.py`, `out/synth/`): 27 crops of real text-free art from 9 pages, with
rendered outlined manga text; each eraser is scored against the true background.
| | LPIPS ↓ | PSNR ↑ | best on | s/case |
|---|---|---|---|---|
| LaMa | 0.295 | 14.8 dB | 0 / 27 | 2.0 |
| OSOR | 0.276 | 16.7 dB | 1 / 27 | 1.2 |
| FLUX | **0.180** | **17.4 dB** | **26 / 27** | 22.9 |

FLUX wins on detailed and on smoother art alike (12 of 13 smoother cases). Where text crosses faces or eyes,
FLUX rebuilds the eye, while LaMa and OSOR distort it; OSOR once turned an eye into a white blob. OSOR is
only slightly ahead of LaMa on average.

**Conclusion**
- FLUX is the quality eraser for any artwork.
- OSOR's niche is plain and glow bubbles, where all three tie and it is faster than FLUX. It is not "art
  with less detail": FLUX still wins there.
- Routing for quality mode must therefore send only truly smooth bubble interiors to OSOR.

**Redraw check (added to erase.py):** after FLUX or OSOR, the glyph segmenter runs on the result. If more than
15% of the region's original glyph pixels (and more than 25 px) are found again, the region is redone with
LaMa. Tested on the two failure pages: it triggered exactly on 委 and ワ, both now clean, with no false
triggers among the other 19 FLUX regions.

**FLUX on a faster runtime: stable-diffusion.cpp (2026-11-06, `sdcpp_test.py`)**

Setup:
- Built from source with Vulkan, using `models/_src_sdcpp/build-vk`. SPIRV-Headers was installed into
  `models/_spirv_prefix`, plus `-I` in CMAKE_C/CXX_FLAGS; no system packages.
- Weights: `leejet/FLUX.2-klein-4B-GGUF` Q8_0, `unsloth/Qwen3-4B-GGUF` Q8_0 as the text encoder, and
  `black-forest-labs/FLUX.2-small-decoder` as the VAE. About 8.3 GB of VRAM.
- Flags: `--flash-attn on`, 4 steps, euler, cfg 1, strength 1.0, `-i crop --mask mask -r crop`.
- **Prompt: "remove all text".**
  - "Remove the text and reconstruct the background" made FLUX invent new scenery (a tree and a landscape
    in plain sky); LPIPS 0.245 on the 6 worst cases, against 0.206 for "remove all text".
  - An empty prompt was far worse (0.59).
  - Pre-filling with LaMa and refining at strength 0.6–0.75 was no better than LaMa itself.

Speed: **~11 s per region** (8 s sampling), against 22.9 s for PyTorch/diffusers. That is per sd-cli process,
including model load; a persistent `sd-server` would be a little faster still.

Quality, 27-case benchmark (LPIPS):
| | All | Detailed | Smoother | Best on |
|---|---|---|---|---|
| sd.cpp | **0.182** | 0.194 | 0.170 | 11 of 27 |
| PyTorch | 0.180 | 0.195 | 0.164 | 15 of 27 |

Conclusion: same quality at about half the time. **Use sd.cpp for FLUX in the app.**

## Lettering v1 (2026-11-06, `letter.py`, sample text in `sample_script.json`)

- **Font:** Comic Neue Bold (OFL), set in capitals, leading 1.06. Sizes are tested from 1.3× the page size
  downward.
- **Region per block:**
  - Text in a detected bubble uses the bubble mask, eroded by about 7% of its short side.
  - Bubbles the detector missed are *traced*: the plain area enclosed by drawn edges around the text. It
    must enclose ≥85% of the glyphs, be at most 3× the text box, and be uniform in colour.
  - Free text gets a box widened sideways inside its panel, away from balloons (20 px) and from drawings
    on plain paper.
  - Every page pixel belongs to the nearest block, so neighbouring regions never overlap.
- **Line fitting:** each line uses the free width at its own height (curved balloons), with balanced line
  breaks (dynamic programming). There is a penalty for a lone short last word, and the block is centred at
  its optical centre.
- **Sizing:** two passes. First the largest fit per block, then one page size: the median of the dialogue
  blocks, capped at 1.25× the original Japanese size × 0.88. Each block uses min(its max, page size × 1.06).
- **Hyphenation** (pyphen en_US):
  - Only for words of 9+ letters, and only when the block would otherwise end up below 85% of the page size.
  - Emergency 3-letter breaks only for 8+ letter words in balloons where nothing else fits.
- **Colour:** the original text colour, plus an outline when the original had one.
  - A white halo is added when more than 12 px of line art (or 0.2% of the footprint) would cross the letters.
  - Slight emboldening applies from about 34 px up.

Known gaps:
- Characters the detector missed (す, 3) remain.
- Sound effects are not lettered.
- Narrow vertical balloons need hyphenated breaks (UMA-KAC-CHAN).

## Chinese test + vertical lettering (2026-11-06)

**Test material:** Pepper&Carrot ep. 6 by David Revoy, CC BY 4.0. Pages 1–4 of the Simplified Chinese
edition, plus the official English edition as reference, are in `samples/zh/` (see its LICENSE.txt). Every
script now takes `PAGES_DIR` to work on another page folder.

**Full pipeline on Chinese:**
- Detection found 29 regions.
- PaddleOCR-VL 1.6 read every dialogue block correctly. The only quirk: the dashes in 让—人—佩—服 come out
  as 一.
- 3 regions are not dialogue: a drawn building, a faded banner and the applause sound effect. They are
  skipped via `out/crops/<stem>/skip.json`.
- All 21 dialogue regions erased with flat fills.
- Lettering in English (our own translation) reads like the official English edition.

**Fixes this needed:**
1. *Missed bubbles.* Koharu found 1 of 10 bubbles on page 4, so lettering now traces a bubble inside the
   second detector's (ogkalu) bubble box. Pepper&Carrot bubbles open into the white page gutters, so
   untraced shapes leaked into the whole margin; the box acts as a wall. Compact CJK text is much smaller than
   its balloon, so the traced shape may be as large as the box.
2. *Leftover "…".* The glyph segmenter misses "…". Two rules handle it, and both protect line art:
   - **In-box:** inside a balloon from either detector, punctuation-sized marks count as text, unless they
     touch the edge of the erase area (clipped lines).
   - **Sweep after erasing:** removes only holes fully enclosed by the balloon's interior colour, within about
     one character of the text, in the text's colour.

   A first version of the sweep removed pieces of bubble outlines, borders and hatching. It was caught by
   diffing all 9 demo pages and replaced; the diff is now 9 tiny speck removals, no damage.

**Vertical lettering** (`letter.py`, script fields `"lang"` and `"vertical": auto|always|never`; removed on
2026-11-12, since the target is always English):
- **Fonts:** Noto Sans CJK Bold, face by language (JP / KR / SC / TC / HK).
- **Layout:** Pillow + libraqm `direction="ttb"` rotates ー, …, brackets and small kana correctly.
- **Columns** run top to bottom, right to left. Each column uses the height the region has at its x span.
  Characters are spread evenly over the columns.
- **Kinsoku:** no column starts with 。、」ー!? or a small kana (pulled up, one may hang below); none ends
  with 「（.
- **Costs:** uneven fill, a lone character in any column, and columns pushed off a common top line by the
  balloon's curve (manga top-aligns columns).
- **Quality gate:** a layout with a lone character or tops off by more than 1 character is rejected, and a
  smaller size is tried.
- **When vertical:** for ja / zh-TW / zh-HK when the source block was vertical (`auto`), or always for
  `always`. Korean and simplified Chinese stay horizontal. Horizontal CJK breaks between any two characters,
  with kinsoku and no hyphens.
- **Tests:**
  - The Japanese colour page re-lettered in Traditional Chinese: 21 of 22 blocks vertical.
  - Pepper&Carrot pages 1 and 4 re-lettered in Japanese, all vertical.

  Both read like natively lettered pages. Remaining: free text over irregular art can still staircase (the
  "有沒有受傷" block).

## Lettering v2 (2026-11-06)

- **Automatic grouping** (`group.py`): detector boxes become text blocks (one utterance each), matching the
  hand grouping on every test page.
  - A box's zone is the Koharu balloon containing its centre, else the smallest ogkalu balloon box.
  - Boxes in one zone merge when they overlap, or when they are aligned in the writing direction and closer
    than 1.2 characters.
  - Boxes outside balloons merge only when they overlap, or when they sit side by side (vertical text) or
    are stacked (horizontal text) with a similar character size.
  - **Double balloons:** Koharu often joins two connected lobes (one sentence each) into one mask. ogkalu still
    finds each lobe, so boxes in different lobes stay apart. A detector box spanning both lobes is a union
    and is dropped.
  - Reading order: vertical text right to left, horizontal text top down.
- **Chapter-wide size** (`--chapter`): every page of a chapter uses the median of the page sizes, so the
  text size doesn't jump between pages.
- **Page size:** the median of the dialogue blocks' largest fits. With fewer than three dialogue blocks, the
  source lettering size votes as a prior. Before this, one tight burst balloon set a 21 px size for a whole
  page that could take 49 px.
- **Tight blocks:** a block set below 0.75× the page size is flagged `tight` in the layout. The translation
  step will ask DeepSeek for a shorter line for these, with the space as a character budget. Scanlation
  typesetters do the same: they send overlong lines back to the translator.
- **Typography:**
  - `*emphasis*` is set in Comic Neue Bold Italic (also when punctuation follows the closing `*`).
  - Curly quotes and apostrophes, `--` becomes an em dash.
  - pyphen hyphenation only for words of 9+ letters.
- **Shouts:** a burst balloon (≥6 outline notches deeper than 6% of √area) or loud short text (`!!`, `?!`)
  is set bigger (1.6× / 1.25× the page size) and slightly bolder.
- **Tilted captions:** projection-profile skew (free text only, 4–34°, ≥4 letters). The text is fitted in a
  straightened frame and drawn back on a rotated layer.
- **Common axis:** all lines of a block are centred on one axis. It starts at the balloon centre and shifts
  just enough for every line to fit. A line is clamped on its own only when no common axis exists.
- **Balloon repair:** the detector's balloon mask can stop short of its own text, e.g. a balloon that opens
  into the white page margin, or an "!" left out as a hole.
  - Eraser and letterer grow the mask back over the text, but only through balloon-coloured pixels and the
    text's own strokes, connected to the detected shape.
  - The letterer also merges the traced interior (a flood fill inside the ogkalu box) when the two agree.
  - A first version grew through any balloon-coloured pixel near the text. It jumped across outlines into
    the neighbouring balloon and bit into four outlines on ja_color_bed. The diff of all pages caught it.

## Heavy-colour test: Korean Pepper&Carrot (2026-11-06)

**Material:** Pepper&Carrot ep. 31 p2 (fire/water action page, SFX, a black cloud balloon, a burst balloon)
and ep. 37 p1–3 (painted pages, white balloons opening into the page margin, a double balloon, a WANTED
sign). The Korean edition is the source and the official English edition the reference (`samples/color/`,
CC BY 4.0).

**Erasing fixes:**
- **Ghost letters on a solid black balloon.** The balloon is flat 32/32/32, but JPEG ringing around the white
  letters is brighter. The card fill took its colour and grain from pixels right next to the letters, so
  the fill came out 1.5 levels brighter and noisy: letter-shaped ghosts. Now the grain and noise level are
  measured away from the letters (≥8 px). On a clean flat object the fill is the fitted surface (exact), and
  the halo threshold follows the noise level (2–4 levels). The result is 32.0 inside vs 32.0 around.
  - The same fix removed faint letter ghosts in a white balloon on the ja_color_bed demo page.
- **`fit_gradient` truncated instead of rounding**, so every flat or gradient fill came out up to one level
  dark. Now it rounds.
- **Leftover strokes** where the balloon mask cut through the last line of text (see balloon repair above).
- **Leftover "…" dots in balloons that open into the page gutter.** The punctuation sweep skipped any balloon
  whose interior leaked out of its area (a guard against free text on plain paper), so on Pepper&Carrot it
  never ran. The balloon's box is now a wall, as in the letterer's balloon tracer. 4 leftover dots on
  pc_e06p03/04 are removed; nothing else changed on any page.
- Regression check: all 17 test pages re-erased and diffed against the previous output. Apart from the
  intended fixes, the only changes are re-sampled paper grain where a mask moved by 1–2 px (max 4–7
  levels, invisible).
  - The last check ran with LaMa for text over art, after the PC hung (below), with over-art regions masked
    out of the diff. Those 5 pages were then re-erased with FLUX on stable-diffusion.cpp (below).

**Korean OCR (18 crops, hand-transcribed ground truth, `ko_ocr_test.py` / `ko_ocr_score.py`):**

| Engine | CER | Exact | Hard fails | Spaces kept |
|---|---|---|---|---|
| PaddleOCR-VL 1.6 | 46.2% | 5/18 | 5 | 15/15 |
| PaddleOCR-VL 1.6, crop upscaled 2× | 37.1% | 5/18 | 5 | 15/15 |
| PaddleOCR-VL For-Manga | 353% | 1/18 | 17 | 5/15 |
| Hayai v2.5 Nova (512 patches) | 13.9% | 7/18 | 0 | 3/15 |
| Hayai, 1024 patches | 16.7% | 4/18 | 0 | 3/15 |
| **Paddle, Hayai when Paddle hard-fails** | **10.4%** | **8/18** | 0 | — |

- PaddleOCR-VL is exact on clean multi-line balloons, but on 5 small or stylized ones it outputs LaTeX
  (`\(\frac{2}{1}\)...` for 휴...) or Japanese kana (`スイーツだ…` for 저 불빛..., `パパ！` for 빙고!).
  Upscaling doesn't fix those.
- Hayai never fails hard, but drops nearly all spaces and stutters syllables (네가가주아할알알았어!).
- The For-Manga fine-tune reads Korean as Japanese. It must never get Korean.
- **Rule:** PaddleOCR-VL first. A reading is a hard fail when it contains LaTeX or when hangul is under 60%
  of its letters; then Hayai's reading is used. Both readings go to DeepSeek as OCR candidates, and the
  remaining errors are single syllables (빼나지나가야겠어 vs 빠져나가야겠어) that the translator can
  resolve in context.

**PC hang during the regression run:** the PC hard-hung (display off, power on, nothing in the journal) while
PyTorch/ROCm FLUX was erasing ja_color_vertical. The same job had passed twice that day. A GPU logger
(`gpu_log.sh`, flushed to disk every second; since replaced by `sys_log.sh`) then recorded a LaMa run at the 281 W power cap and 77 °C
junction without trouble.
**Correction (later that day):** the PC hung the same way a second time with no PyTorch FLUX running (see
"End-to-end pipeline prototype" below). PyTorch FLUX was not shown to be the cause.

**FLUX now runs on stable-diffusion.cpp in `erase.py`** (`FluxSdcpp`, the default for `ERASE_ART=flux`):
- `sd-server` (Vulkan, Q8 GGUF) is started once per run and keeps the models loaded (8.3 GB VRAM). A server
  already listening on the port is reused, and one started by `erase.py` is stopped when it exits.
- The output is bit-identical to the benchmarked `sd-cli` run on a test case (same prompt "remove all text",
  4 euler steps, seed 0, the input also as reference image).
- **Speed:** 7.7 s per region warm (18 regions of ja_color_vertical in 138 s), against ~22 s on PyTorch:
  2.9× faster.
- **Quality on the 5 over-art pages (23 regions):** the same as or better than PyTorch. On koharu_det_1's
  armband, PyTorch FLUX had redrawn 委, so the region fell back to LaMa, which smeared it. sd.cpp erases
  it cleanly and keeps the stripes.
- A failed or timed-out job (180 s) now falls back to LaMa for that region instead of stopping the page.
- GPU under sustained FLUX load: 280 W (the power cap), 94 °C junction (limit 110 °C). No hang.
- PyTorch FLUX stays available as `ERASE_ART=flux-torch`, but isn't used. (Removed on 2026-11-12.)

**Stress test, wordy translations** (`page@long` entries in `sample_script.json`, 1.4–2× the length, 9 pages):
- Nothing leaves its balloon or panel. Sizes step down (chapter size 46 → 39 on the Chinese pages,
  42 → 31 on ep. 37), and over-full balloons are flagged `tight`.
- Natural break points without a hyphen: after an em dash, after a written hyphen (IM-/PRES-/SIVE!,
  FIRST-/EVER), and after a leading "..." in one-word blocks ("..." / "HUH?" in a narrow balloon, as the
  original's "……あ？"). In longer blocks a lone "..." line looked wrong, so it's not allowed there.
- **Balloon margin from the balloon's thickness:** the margin was 7% of the mask's bounding box, so a tail or a
  connector to the next balloon inflated it. On pc_e06p02 IM-PRES-SIVE! got a thin sliver and was set at
  25 px. The margin is now 14% of the balloon's inscribed radius at the text, never more than before. That
  balloon now takes 50 px, chained balloons fill better, and ordinary ovals grow 1–3 px.

## Translation with Hy-MT2-7B, local (2026-11-06)

The user asked to try their local option before DeepSeek: **Hy-MT2-7B** (Tencent, translation-only, released
May 2026, Apache-2.0). It runs as `HY-MT2-7B-Q8_0.gguf` (7.98 GB) on our llama-server build (Vulkan, port
8083), with the model card's sampling settings (temperature 0.7, top_p 0.6, top_k 20, repetition 1.05).

**Pipeline pieces built for it** (they apply to DeepSeek too):
- **`ocr_route.py`: automatic OCR routing.**
  - Hayai reads every crop, and the script of its reading decides the language.
  - The page language is a majority vote. A crop is routed on its own only when its script clearly
    differs, for example kana making up at least half of its CJK characters.
  - Routes: JA → CPT-flex; KO/ZH → PaddleOCR-VL, or Hayai when Paddle hard-fails.
  - All 15 test pages got the right language. One wrong route was fixed: Hayai read 儿 as the katakana ノレ.
- **`translate.py`: one request per page.**
  - The page's blocks (from the automatic grouping) go in as a JSON object in reading order.
  - Background information: an optional line about the series, plus the previous page's English.
  - An optional name list, using Hy-MT2's terminology mode (`--glossary`).
  - If the reply breaks the JSON, each block is translated on its own. This happened on 1 of 15 pages.
  - Blocks the eraser kept (sound effects, text already in English) are not translated.
- **`translate.py --shorten`:** blocks the letterer flagged `tight` are translated again in Hy-MT2's style
  mode, with a character budget. Blocks of one or two words are left alone.
- The letterer maps CJK punctuation a translator carries over to ASCII. A 。 had rendered as a missing-glyph
  box.

**Speed:** about 2 s per page (49 tokens/s), 0.2–4.5 s depending on the text. All 15 pages took about 45 s.

**Quality** (`out/final/hymt_*.jpg`: original | Hy-MT2 | official English or my hand translation):

| Language | Pages | Result |
|---|---|---|
| Japanese | 3 demo pages | Natural, close to my hand translations. Names by reading are guessed: 雨宮静久 → "Mamiya Shizuhisa" (the page's furigana says Amamiya Shizuku). |
| Chinese | Pepper&Carrot ep. 6 p1–4, zh_color | zh_color, fully automatic, reads near-professional. Pepper&Carrot names were translated literally and inconsistently ("Kemona", "Cormorna", "Little Pepper", "Seven-Flavor Powder", "Cilantro Leaf"). A 10-entry name list (`glossaries/pepper_carrot.zh.json`) fixed every one. |
| Korean | Pepper&Carrot ep. 31 p2, ep. 37 p1–3, ko_manhwa | With clean OCR (ko_manhwa) accurate. On Pepper&Carrot it translates the OCR errors literally: 저불빙 (misread 불빛) → "That ice…", Hayai's stuttered 네가가주아할알알았어 → "I got it! I understand!". A translation-only model can't repair a bad reading. |

- **Shorter lines:** 6 of 9 tight blocks were shortened well, for example "The score will be determined by the
  intensity of the audience's applause!" → "Score depends on how loud the crowd cheers!". One started from a
  bad Korean reading and invented a name ("Ijo went all the way out there").
- **Still manual:** sound effects outside what the eraser detects are skipped through the hand-made
  `skip.json` lists.

## Code review fixes (2026-11-06)

A review of `bench/` found 15 issues; all are fixed.

**Correctness:**
- **`letter.py`:**
  - The final size is now verified; if nothing fits there, the block falls back to its largest tested size instead of crashing the page.
  - The free-region fallback judges colours and outline on the region actually used.
  - A script block whose crops fall into two groups is lettered once, with a warning.
- **`translate.py`:**
  - Requests are retried, a failing page is recorded and the run goes on, and the output is written after every page.
  - A block's language is the majority of its non-English members.
  - Text the eraser erased always gets text back: English is passed through unchanged. The eraser is the one authority on what disappears.
- **`ocr_route.py`:**
  - The OCR cache is keyed by box coordinates, so re-detection can't hand a balloon another balloon's text.
  - The page-language tie-break is deterministic: the old `max(set(...))` flipped between ja and zh across processes on a tie.
- **`group.py`:**
  - Two boxes are in different lobes only when neither centre lies in the other's balloon, so nested duplicate ogkalu boxes no longer split a sentence.
  - A union box is dropped only if its parts cover at least 95% of its text.
- **`erase.py`:**
  - FLUX gets a private sd-server on a free port per run (`SDCPP_URL` for a shared one), so a run can no longer have the server killed under it; the server log handle is closed.
  - The gradient fill covers the whole erase margin.

**Speed:**
- **Erasing:** the typical-OSS baseline runs only with `ERASE_BASELINE=1`. It had cost up to 14 s per page. (Removed on 2026-11-12: the comparison is done.)
- **Lettering:**
  - The owner map uses a running minimum instead of stacking a full-page map per block, about 630 MB saved on a 22-block page.
  - Chapter mode measures in pass 1 and reuses the largest fitting sizes in pass 2. A 4-page chapter takes 47 s instead of 61.5 s, with pixel-identical output.

**Regression check:** every stage was snapshotted before the changes and re-run after them.

| Stage | Result |
|---|---|
| Grouping | 14 of 14 pages identical |
| Erasing | 17 of 17 pages bit-identical (FLUX pages included), region logs identical |
| OCR routing | 13 of 13 pages identical, re-read from scratch with the new cache |
| Translation | Identical except 2 balloons on ja_color_vertical (see below) |
| Lettering | 22 of 22 sample-text pages identical; translated pages identical except those 2 balloons |

- **The 2 balloons:** they come from llama-server, not the code. Three back-to-back runs agree with each other but differ from the snapshot. llama-server reuses cached prompt state across requests, so sampled output can shift with the server's history.
- **A real regression caught:** the 。 fix from earlier today had turned a deliberate "......" into "....." It now only drops a 。 that follows an ellipsis.
- **Exercised directly** (the test pages never hit these paths):
  - a dead translation server: each page is recorded as failed and the run continues;
  - a mixed-language block;
  - a tied language vote;
  - a hand-script block spanning two lobes.
- **Not exercised by any test:**
  - the no-fit fallback in the letterer;
  - `SDCPP_URL`;
  - the nested-lobe and union-coverage rules;
  - English pass-through;
  - the gradient margin (no test page uses the gradient fill).

**Second review pass (7 more, 2 of them caused by the first round of fixes), all fixed:**
- **`erase.py`:**
  - The FLUX server starts on the first region over artwork, not at the start of every run. A page with no
    such region never starts it (8.3 GB of VRAM, ~15–20 s saved); the glyph checker loads lazily too.
  - If the server can't start (e.g. no VRAM left because another run holds one), it is marked broken once
    and every region falls back to LaMa at once. Before, the whole erase run crashed.
- **`translate.py`:**
  - A failed page request (e.g. HTTP 400, too long for the context) falls back to one block at a time
    instead of losing the page. A failed block loses only that block.
  - HTTP 4xx is not retried (12 s of pointless sleeps).
  - The block-by-block mode now carries the background: series line, previous page, and this page's
    earlier blocks. On ja_color_vertical it reads better: "Are you okay? Did you get hurt?" for
    ケガとか大丈夫だった? instead of "Were you okay with the injury?", and "Huh?" / "Eeep!" for え / ひえ
    instead of "Eh" / "Hie".
- **`ocr_route.py` / `ocr_bench.py`:** Paddle requests are retried, every reading is cached as it arrives,
  and a failing page is reported without stopping the run.
- **`letter.py`:** a block with no layout tries free space next to its balloon before giving up, because its
  text is already erased. This is a safety net: the verified max always fits, so no test reaches it.

**FLUX depends slightly on what else is on the GPU.** FLUX runs in sd-server, a separate process, yet its
output changed when the PyTorch glyph model started loading after the first FLUX job instead of before. The
change is deterministic for a given order: two lazy runs and a pre-started external server agree pixel for
pixel, and loading the glyph model first reproduces the old output exactly. The outputs are visually
equivalent (on mt_example_original 117 pixels differ by more than 20 levels, in redrawn hair). So FLUX
output is reproducible only with the same GPU load order.

**Regression check after the second pass:**
- OCR routing: 13 of 13 pages identical.
- Erasing: the 12 pages without FLUX regions are identical; the 5 with FLUX differ only by the GPU-order
  effect above.
- Lettering: 22 sample-text pages; only those FLUX backgrounds changed, and the layouts are identical apart
  from the count of line-art pixels under one block.
- Translation: only ja_color_vertical (the new block-by-block context, intended) and ja_aisazu_003 changed.
  ja_aisazu_003 changed because its background is the previous page's English (the bench runs the three
  Japanese pages as one batch).
- Failure paths tested on purpose:
  - an unreachable FLUX server: one message, LaMa fallback, logged;
  - a page with no art: the server never started;
  - a rejected page request: 1 request, no retries, then 7 block requests;
  - a broken page in OCR routing: the next page was routed normally.

## Translation: Hy-MT2-7B vs DeepSeek flash (2026-11-06)

`translate.py --backend deepseek` uses the DeepSeek API: model `deepseek-flash`, served as DeepSeek-V4.1-Flash-1017.
- **Credentials:** the key and model are read from the repo's `.env`, which is git-ignored and never printed.
- **Request:** one per page in JSON mode. The model gets a translator brief and the context as JSON: the
  series line, the previous page's English and the name list. For each balloon it also gets both OCR
  readings, so it can repair OCR errors.
- **Settings:** thinking off by default; `DS_THINK=1` turns it on.
- **Shortening:** tight balloons are rephrased from DeepSeek's own English.

**Test setup:** the same 13 pages, groups and context as the Hy-MT2 run. The three unrelated Japanese demo
pages were run separately for both translators, so neither gets another manga's page as context.

| | Hy-MT2-7B (local) | DeepSeek flash | DeepSeek flash, thinking |
|---|---|---|---|
| Clear meaning errors (~105 balloons) | ~9 | ~4 | ~2, plus 1 bad shortening |
| Wrong names (no name list) | ~7 | ~4 | ~4 |
| Time per page | ~2 s, plus 8 GB VRAM and a server start | ~1.6 s, no GPU | ~8 s (up to 36 s) |
| Cost | none | ~$0.0003 per page (under half a cent for all 13) | ~$0.002 per page |

- **OCR repair, the decisive difference.** On the Korean Pepper&Carrot pages Hy-MT2 translates OCR errors
  literally; DeepSeek uses the second reading and the context to recover the real text:
  - 저불빙 → "That glow..." / "That light..." (Hy-MT2: "That ice...");
  - 이조군 외진 곳에까지 → "Even out in a remote place like this!" (Hy-MT2: "Ijo went all the way out there.");
  - 휴... → "Phew..." (Hy-MT2: "Ugh...").
  - With thinking, it also recovers 让一人一佩一服 (OCR of 让—人—佩—服) → "You're amazing!" and 이삼삼고곡 붙여왔구나 →
    "You really stuck these up all over the place." Without thinking, both are still wrong.
- **Names.** DeepSeek reads 雨宮静久 correctly as Amamiya Shizuku (Hy-MT2: "Mamiya Shizuhisa") and knows most
  Pepper&Carrot names (Pepper, Shichimi, Saffron, Coriander). It still gets Komona wrong, and inconsistently
  ("Kemo", "Komena"), and misreads 딘 as "Dee" where Hy-MT2 has "Dean". The name list fixes these, for
  either translator.
- **DeepSeek's own mistakes:**
  - It merged the OCR's あ麻美さん into "Asami"; Hy-MT2 had "Ah, Mami-san" right.
  - With thinking, a shortening pass produced "Off—no sweat".
- **Style.** DeepSeek reads closer to a published translation ("Are you okay? Not hurt or anything?", "Let the
  contest begin!", "The poor thing."). Hy-MT2 is correct but flatter ("Are you okay after getting hurt?").
- Comparison images: `out/final/mt_cmp_*.jpg` (original | Hy-MT2 | DeepSeek | official or hand English).

**Verdict:** DeepSeek flash stays the translator, as decided. It is better on every language tested, mainly
because it repairs OCR errors. It is also as fast as Hy-MT2 and frees the GPU (Hy-MT2 needs 8 GB, about
what FLUX needs). Thinking mode is better on badly damaged OCR but 5× slower; it fits the quality mode.
Hy-MT2 remains a working offline fallback (no key, no internet).

## Real manga test: two colour pages of a published series (2026-11-06)

**Material:** two pages of the owner's copy of a published series (`samples/private/009.jpg`, `010.jpg`; not
committed, copyrighted).
- 760×1200 px, so the body text is about 12–15 px with furigana.
- Dense: 23 regions on page 010, white-on-black captions, red text over art, many sound effects, a sign.
- Run through every method: all 8 OCR engines plus the automatic routing; the OSS baseline, LaMa, OSOR and
  FLUX; Hy-MT2, DeepSeek flash and DeepSeek flash with thinking.
- Outputs are in git-ignored `out/private/` and `out/letter_private_*`.

**OCR** (39 crops, hand-transcribed; full-width characters normalized):

| Engine | CER | Exact |
|---|---|---|
| Hayai | 1.0% | 36/39 |
| Vote CPT-flex + Baberu + manga-ocr | 1.0% | 36/39 |
| charspot | 1.2% | 35/39 |
| CPT-flex (Japanese default) | 1.7% | 33/39 |
| nar-small | 1.7% | 34/39 |
| PaddleOCR-VL 1.6 | 1.9% | 34/39 |
| manga-ocr | 2.0% | 33/39 |
| PaddleOCR-VL For-Manga | 4.4% | 33/39 |
| Baberu | 6.8% | 29/39 |

- **CPT-flex's misses change meaning:** "exorcism" read as "summoning", and a two-word phrase garbled.
  DeepSeek, which also gets Hayai's reading, translated all of them correctly.
- **Earlier result reversed:** on the 48 demo bubbles CPT-flex was best. Here Hayai and the vote are, and
  the vote is good on both sets.
- **Routing:** both pages were routed as Japanese, correctly.

**Erasing:**
- **Most regions:** LaMa, OSOR and FLUX are all clean on the captions, cards, the sign, the first gradient
  fill (a round "あ" balloon) and the red text. The OSS baseline leaves specks and smears.
- **The hard region,** a white balloon over speed lines:
  - **FLUX:** clean, with the outline kept.
  - **LaMa:** keeps the balloon white but damages its edge.
  - **OSOR:** smears the stripes into the balloon. OSOR is also not deterministic: two runs differ by up to
    99 levels.
- **Times for 2 pages, including model loads:** LaMa 62 s, OSOR 79 s, FLUX 64 s.
- **Fixed:** the redraw-check fallback label was applied to every region inside the fallback's crop. It now
  marks only the region that fell back; an overlapping region whose OSOR result was kept was mislabelled as
  LaMa.

**Translation** (series note only, no name list):
- **DeepSeek is clearly best.** It knows the series (the characters' names and how they address each other),
  repairs the OCR misses, and has voice.
- **Thinking adds a little more** (the clinic's name from the half-cropped sign, one line read closer to the
  original) at about 3× the time (15 s vs 5.4 s for both pages).
- **Hy-MT2:**
  - It leaked Chinese characters into its English, which render as missing-glyph boxes.
  - It misread situations: a line about a ghost clinging to someone became one about a new partner.
  - It cut a character's name short.

**Problems this page found, all five fixed:**
1. **Grouping** (`group.py`): one detector box covered two neighbouring balloons. Its text went into one
   balloon, and the other balloon (うるせえ!) was erased and left blank.
   - **Fix:** a box whose parts sit in different places (different zones or balloons, or apart in the
     double-balloon sense) is a union box and is dropped. Two outlines that are really the same balloon
     (≥85% overlap, similar size) no longer count as two places.
   - **Result:** the short reply now has its own balloon. Only private_010 changed; the hand grouping still
     matches on every other page.
2. **Text colour** (`letter.py`): at this resolution the glyph mask covers each letter as a solid blob, so
   the median colour under it mixed white strokes with the black band (grey, 114). The caption came out as
   grey letters with a white outline.
   - **Fix:** when the measured colour sits much closer to the background than the farthest glyph pixels
     do, the colour is taken from those far pixels.
   - **Guard for hollow letters:** outlined SFX letters have their far pixels on the edge, not the core.
     When the mask's edge holds clearly more far pixels than its core, the colour is left alone. Without the
     guard, the first version turned ja_aisazu's hollow SFX the wrong colour.
   - **Result:** the captions are white (249) with no outline.
3. **Size of signs, titles and big shouts** (`letter.py`): they were sized like dialogue (the clinic's
   name tiny on a large sign, a huge shout set as small as dialogue).
   - **Fix:** each block's source character size is estimated twice, from the area per OCR character and
     from the area per glyph shape. The block counts as big only when both estimates agree it is ≥1.6× the
     page's dialogue size. A big block then gets up to 0.85× its source size, capped at 2.5× dialogue.
   - **Why two estimates:** each one alone misfired. The glyph count called an ordinary balloon of those pages
     111 px; the OCR count failed on the dense ja_aisazu essay, where the OCR under-reads.
   - **Result:** the sign went from 20 to 38 px. The shout stays at 19 px because its region (57 px wide)
     allows nothing larger.
4. **CJK leaks** (`translate.py`): Hy-MT2 output with CJK characters rendered as missing-glyph boxes.
   - **Fix:** a block whose English still contains CJK is re-translated once. If the CJK is still there, it
     is stripped and the block is marked `cjk_removed`.
5. **Nested regions over art erased twice** (`erase.py`): two FLUX jobs ran on the same balloon, and the
   second overwrote the first.
   - **Fix:** over-art regions that overlap by ≥80% of the smaller one are merged into a single inpainting
     job.
   - **Result:** LaMa gives identical output with the old and new code on 7 pages. private_010's FLUX time
     fell from 21.2 s to 10.6 s.

**Regression check** (every stage snapshotted, re-run, diffed block by block, each change inspected):
- **Sample-text lettering:** 23 of 24 pages identical. The one change is intended: the pc_e06p03 title
  banner "KOMONA CITY POTION CONTEST" grew from 45 to 59 px (rule 3).
- **Hy-MT2 and DeepSeek lettering:** 12 of 13 pages identical for each. The one change is intended: the
  big SFX on ja_aisazu_003 grew from ~20 to 37 px.
- **Erasing:** the non-FLUX pages are bit-identical, and LaMa A/B is identical on every page. FLUX pages
  can't be compared bit by bit because FLUX output shifts slightly with GPU state.

**Still open from this test:**
- **Small caption box:** "THAT'S RIGHT." (そう) is lettered at 13 px in two lines, because its detector box
  is only 49×28 px. The black band around it has plenty of room.
- **Found during the regression, older than these fixes (fixed 2026-11-07, see "Sound effects on paper"
  below):** on ja_aisazu_003 the hollow SFX ビビビリリリ is erased together with the panel border next to it. The flat/paper ink component joins the SFX to the
  border, and the region isn't flagged as SFX. A possible fix is to protect long straight lines that aren't
  glyph.

## LaMa speed: TorchScript executor (2026-11-06)

**Problem:** LaMa ships as TorchScript, whose default (profiling) executor re-optimizes the model for every
new input shape. Crop sizes vary per region, so each new size cost up to 13 s on the RX 6800 XT.

**Fix** (`erase.py`, `Lama.__init__`): switch to the legacy executor
(`torch._C._jit_set_profiling_executor(False)` and `_jit_set_profiling_mode(False)`). A new size now costs
~3 s, and a repeated one still ~0.04 s.

**Measured** (LaMa eraser, 7 pages, one process per sample set, model loads excluded):

| Page | LaMa regions | Before | After |
|---|---|---|---|
| ja_color_vertical | 18 | 34.4 s | 14.4 s |
| private_009 | 2 | 18.0 s | 8.3 s |
| koharu_det_1 | 2 | 16.8 s | 7.3 s |
| private_010 | 2 | 10.1 s | 0.5 s |
| mt_example_original | 1 | 9.9 s | 0.2 s |
| pc_e06p03 | 1 | 5.7 s | 6.0 s |
| pc_e37p02 | 1 | 4.6 s | 4.6 s |
| **Total** | | **99.5 s** | **41.3 s** |

- **The first page of a process doesn't change:** its cost is GPU warm-up, not the executor. In the
  pipeline, with models loaded once, only the first page pays it.
- **Output:** not bit-identical with the old executor. 23 pixels over the 7 pages (on 3 of them) are 1 level
  off, from float rounding, which is invisible. The new executor is deterministic: two runs are
  bit-identical, as two runs of the old one were.
- **For regression checks:** LaMa references made before this change differ by those few pixels. The new
  reference outputs are in `out/regress/jit_after`.

## End-to-end pipeline prototype (2026-11-06, `pipeline.py`)

**What it is:** CBZ/ZIP/folder in, translated CBZ out, using the stage scripts' own per-page functions with
every model loaded once. Three lanes work on different pages at the same time:
- **GPU lane:** detection → crops → OCR → erasing, one page at a time, in page order.
- **DeepSeek lane:** translation in page order (each page gets the previous page's English).
- **CPU pool:** 6 lettering processes. The measuring pass runs as soon as a page is translated; the final
  pass waits for the chapter size (the median over all pages), then tight balloons are shortened and their
  pages lettered again.

A page that fails at any step stays untranslated in the CBZ and the job goes on. `--sequential` runs the
same code one step at a time, as the speed baseline.

**Refactor for it** (no change in behaviour): `BENCH_OUT` sets every stage's output root; per-page
functions `detect_page`, `crop_page`, `ocr_route.reader`, `erase_page`, `translate.shorten_page`. On 5 pages
(private_009/010, mt_example_original, pc_e06p01 Chinese, pc_e37p02 Korean), the refactored stage scripts
give the same detection, glyph masks, OCR and LaMa erasing as before the refactor.

**Same output as the stage scripts:** on those 5 pages, with the same translations, every file (detection,
crops, OCR, erasing, layouts and the lettered pages) is identical to running the scripts one by one
(`cmp_jobs.py`).

**Timing, 50 pages, fast mode (LaMa):** the 20 test pages, then two more rounds of them scaled to 90% and
80%. The mix: Japanese, Chinese, Korean and English pages, from 709×1080 to 2481×3503 px.

| | Overlapped |
|---|---|
| Total | 700.6 s = 11.7 min (14.0 s/page), no page failed |
| GPU lane, busy | 580 s: OCR 301, erasing 183, detection 79, model loading 14, crops 2 |
| DeepSeek, busy | 200 s: translation 82, shortening 119 (182 requests, 52k prompt + 8k completion tokens) |
| Lettering, busy (6 processes) | 749 s: measuring 389, final 360 |
| After the last GPU page | 121 s (final lettering, shortening, lettering again) |
| GPU busy, average | 53% |
| Peak VRAM / RAM | 16.0 of 16 GB / 13.5 of 15.5 GB |

Timeline: `out/final/pipeline_50pages.png`.
- **The GPU lane sets the pace,** and the GPU is idle half of that time: inside the lane, the CPU work around
  each model call (pre-processing, PNG writes, Python logic, waiting for llama-server) keeps the GPU waiting.
- **OCR is the biggest cost, not erasing.** Every crop is read alone, and the Korean/Chinese pages wait on
  PaddleOCR-VL (up to 28 s for one page). Erasing also reads every region with Hayai again (`region_flags`).
- **Lettering keeps up:** one or two processes are busy while the GPU works; all six are busy only at the
  end.
- **The sequential baseline didn't finish** (the PC hung, below). Adding up the lanes' busy times gives
  roughly 25 min. That is an estimate: the lettering times were measured with 6 processes sharing 8 cores.

**Bug found: chapter size across page resolutions.** The chapter size is the median page size in pixels.
In this mixed job it came out at 35 px, set by the 2481×3503 pages, and was forced onto the 760×1200 private
pages, whose own size is ~18 px. Almost every balloon there was then "tight", so 133 lines were shortened
and lost meaning (a whole scolding cut to three words). Real chapters
usually share one resolution, but a CBZ can mix them (colour inserts, credits pages). Fix to make: scale the
chapter size by each page's height when page heights differ; a chapter of one resolution stays identical.
Until then, the shortening count and the tail in this timing are inflated.

**Second hard hang:** 4 min into the sequential run (page 21, ja_aisazu_003 at 90%: detection done, OCR or
erasing running), the PC hung exactly like the first time.
- **No PyTorch FLUX was running:** ROCm PyTorch (detection, Hayai, CPT-flex, LaMa) and the Vulkan
  llama-server (PaddleOCR-VL) were loaded.
- **No kernel message** about amdgpu in either crashed boot; the journal reaches 10 s before the last sample.
- **Last samples:** GPU 22–70% busy, VRAM 9.6 GB, RAM 8.3 GB. VRAM had been at 14.9 GB earlier in the
  run, and at 15.9–16.0 GB for minutes in the overlapped run, which finished fine.
- **Temperatures are fine** (logged earlier today: junction ≤ 94 °C of 110, memory ≤ 76 °C); power sits at
  the 281 W cap under load.
- **Cause unknown.** Both hangs happened under ROCm PyTorch compute. Hours of other GPU work passed without
  one, including sd.cpp FLUX at the power cap.

**Second try, with a VRAM cap and the chapter-size fix** (same 50 pages, fast mode):
- **VRAM cap:** PyTorch may hold 10 GB (`--vram`), and gives its cached blocks back after every page. Peak
  VRAM for the whole card: 13.4 GB, against 16.0 GB before. PyTorch's own peak per page is 9.8 GB on the
  2481×3503 pages and 7.0 GB at the median. On the 5 check pages, the cap changes no output.
- **Chapter size fixed** (`letter.chapter_sizes`): the median is taken in pixels of the chapter's most common
  resolution, and pages at another resolution get it scaled to theirs. A page whose width or height is
  within 3% of the common one keeps the pixel size, so spreads and webtoon strips are unaffected. All 49
  pages of the four lettering suites (one resolution per chapter) are bit-identical to before. In the mixed
  job, the private pages now get ~18 px (their own size) instead of 35, and 52 lines were shortened instead
  of 133.
- **Overlapped: 632.8 s = 10.5 min (12.7 s/page), no page failed.** GPU lane 475 s (OCR 195, erasing 183,
  detection 78), DeepSeek 132 s, lettering 1004 s over 6 processes. The tail after the last GPU page is
  158 s: the final pass of 50 pages, then 22 of them again after shortening. GPU 266 W, junction 82 °C;
  CPU package 85 °C; no kernel messages.
- **The sequential baseline was stopped again** after 13 pages, this time because the Claude Code session
  that had started it ended (no hang, no reboot). Long runs are now started detached (`setsid nohup`).

**Quality mode with the local translator** (`--mode quality --translator hymt`): FLUX's sd-server
(~8.3 GB), the PyTorch models and Hy-MT2-7B (~8.5 GB) can't all share 16 GB, so the GPU work runs in phases:
1. Read every page (detection, OCR).
2. Free the detectors, CPT-flex and PaddleOCR-VL's server; cap PyTorch at ~6 GB; erase every page with
   FLUX.
3. Stop sd-server, free every PyTorch model, start Hy-MT2 on a llama-server of the job's own, translate in
   page order. Lettering overlaps with translation.

With DeepSeek, translation overlaps with the erasing phase instead.
- **Check on the 5 pages:** every page done, FLUX used for every over-art region, VRAM peak 12.6 GB.
- **`--private`:** pages are numbered p001..., everything the stages print goes to `<job>/private.log`,
  and the console and `timing.json` get only counts, times and error types. For running the owner's
  media without anyone (an agent included) reading it.

**The owner's private test CBZ** (44 pages; quality mode, Hy-MT2, `--private`; nothing of its content was
read):
- **Time:** 1275 s = 21.3 min (29 s/page). GPU 955 s, of which erasing 769 s (FLUX); OCR 114 s;
  translation 206 s; lettering 777 s over 6 processes.
- **Peaks:** VRAM 11.8 GB; GPU 284 W, junction 96 °C, memory 82 °C; CPU package 87 °C; RAM 11.0 GB. No
  kernel messages, no hang.
- **1 page kept untranslated:** a detector box starting past the page's top or left edge. Its negative
  coordinate sliced an empty strip, and the Otsu fallback in `erase.ours` crashed on it. **Fixed:** boxes
  are clamped to the page where they become slice indices (`erase.py`, `group.py`, `letter.py`), and empty
  ones are dropped. The bench's only edge box (y = −0.25) rounds to 0 either way, so bench outputs are
  unchanged. The failed page now erases without error.

## Unattended running: resumable jobs and a job runner (2026-11-06)

**Why:** two hangs and one closed session each lost a whole run, and files being written at a hang came
back empty (page 21's detection files after the second hang were 0 bytes).

**Resumable jobs** (`pipeline.py --resume`):
- **Marks:** every page records the steps it finished (read = detection + crops + OCR; erase; translate) in
  `<job>/progress`. A mark is written only after `os.sync()`, so a mark means the step's files are on disk.
  A step without a mark is redone, and so is every later step of that page.
- **Durable writes:** `job.json` (the input's checksum, the settings that affect the output, the page list),
  `translation.json`, `translation_final.json` and the output CBZ are written as a temporary file, fsync,
  rename. The OCR caches are replaced whole, and one that can't be read counts as empty.
- **Shortening runs once:** `translation_final.json` is the shortening step's mark. A resumed job letters
  that script and never shortens again. Lettering itself is always redone (2–3 min for 44 pages; it is
  deterministic).
- **A page that stops the job twice in the same step is left out** (kept untranslated), so a page that hangs
  the PC can't stop every attempt.
- **Servers and lettering processes die with the job** (`PR_SET_PDEATHSIG`), even on SIGKILL, so none is
  left holding VRAM.
- A job folder resumes only for the same input and settings (exit status 3 otherwise).

**Resume tests** (my 5 check pages, fast mode, fixed translations, so every run must give the same files;
each is a SIGKILL at a named point, then `--resume`):

| Killed at | Resumed from | Result |
|---|---|---|
| after reading page 3, before its mark (and its OCR cache emptied, as a hang would) | 2 pages done | every file and the CBZ identical |
| before erasing page 4 | 4 read, 3 erased | identical |
| right after page 2's translation was saved, before its mark | 1 translated | identical |
| after the first lettering pass | everything but lettering | identical, 19 s (no GPU models loaded) |
| before erasing page 1, twice | page 1 left out | the 4 other pages' detection, OCR and erasing identical; their lettering moves with the chapter size (19.2 → 18.6 px) |
| right after shortening (live DeepSeek) | everything but lettering | no DeepSeek request; the shortened script byte-identical |

No server or lettering process was left after any kill.

**Job runner** (`runner.py`, started by hand; not run as a service, the owner's decision):
- **Folders:** an inbox (optional per-job settings in `<name>.json`), an outbox (the translated CBZ and a
  plain report: pages, failures by page number, times), `done/`, `failed/` (given up after 5 starts),
  `work/` (job folders, kept for resuming).
- **One job at a time.** It waits while another program holds over 3 GB of VRAM, and writes `sys_log.sh`
  beside every job.
- **Private by default:** jobs are named by checksum, and the runner's log carries no file names.

Tests on my demo CBZs:
- **A normal job:** CBZ and report in the outbox, original in `done/`.
- **Runner SIGKILLed after 2 pages were erased:** nothing left running; the next start resumed the job
  (start 2) and finished it.
- **Runner stopped with SIGTERM:** the job stopped cleanly, nothing left running; the next
  start resumed it and finished it.

**The owner's private CBZ through the runner, with a crash** (44 pages; quality mode, Hy-MT2, private; only
counts and times were read):
- **Start 1:** read all 44 pages and erased 10 with FLUX in 7.6 min. Then the runner was SIGKILLed: nothing
  was left running, sd-server included.
- **Start 2:** resumed from 44 read and 10 erased, and finished in 14.8 min (erasing 533 s for the other 34
  pages, translation 216 s, lettering on 6 processes).
- **All 44 of 44 pages translated** (page 9 too, after the edge-box fix). In total 22.5 min, against 21.3 min
  for the uninterrupted run: the crash cost ~1 min.
- **Output:** 45 entries in, 45 out (44 pages); the zip test passes. The report is in the outbox and the
  original in `done/`.
- **Peaks:** VRAM 14.5 GB, during FLUX erasing in the resumed run (sd-server with its working buffers,
  PyTorch ≤ 2.5 GB, the desktop): 1.5 GB of headroom. GPU 287 W, junction 95 °C; CPU 86 °C; RAM 11.1 GB.
  No kernel messages.

## Robustness: awkward pages (2026-11-06)

**Test set** (`tests/make_awkward.py`, from my demo pages and Pepper&Carrot): 18 pages plus a GIF and a
ComicInfo.xml in one CBZ.
- **Edges:** text boxes cut by the top-left and the bottom-right edge.
- **Sizes:** a tiny page (240×337) and a huge one (3722×5254, 19.5 MP).
- **Image formats:** grey, CMYK JPEG, a transparent PNG, a palette PNG, a 16-bit PNG, WebP, a JPEG stored
  sideways with an EXIF orientation tag.
- **Shapes:** a double-page spread and a webtoon strip (1200×5646).
- **Odd content:** blank, black and already-English pages, and a truncated (corrupt) JPEG.
- **Archive:** a nested folder with a Japanese file name.

**First run (fast mode):** the edge boxes, grey, CMYK, palette, WebP, the spread, the strip, the
blank/black/English pages, the odd names, the GIF and ComicInfo.xml all came through. The corrupt page
failed and was kept as it was, correctly. Five pages came out wrong:

| Page | What happened | Fix |
|---|---|---|
| huge (19.5 MP) | out of memory: one 11.7 GB allocation | RF-DETR's post-processing upsampled all 160 candidate masks to the full page as floats before thresholding (5.6 GB on a 2481×3503 page too). Patched (`detect.lean_mask_postprocess`) to upsample 16 at a time and keep only the thresholded result: identical masks on 3 test pages, and the huge page peaks at 7.7 GB in detection |
| tiny (240×337) | balloons erased and left empty | the minimum lettering size now scales with page height (10 px from ~1100 px down to 6 px; a reader zooms a small page up). A block that still doesn't fit gets its original text back (`source-kept` in the layout) instead of an empty balloon |
| transparent PNG | the paper came out black | pages are normalized when unpacked: transparency composited on white |
| 16-bit PNG | clipped to white | scaled to 8-bit |
| EXIF-rotated JPEG | processed sideways | the orientation is applied |

Only the pages that need it are rewritten (as PNG); every other page keeps its exact bytes. A page that
fails goes into the CBZ as the original file.

**Retry with safer settings,** once, before a page is kept untranslated:
- **Out of memory while reading:** the page again at ≤ 8 MP, and that size is used for its output.
- **FLUX or OSOR fails while erasing:** LaMa for the text over artwork.

**Memory guards:**
- **Lettering processes from free RAM:** `--workers` defaults to one per core but two, fewer when RAM is
  short (measured: 0.66 GB per process; 5 GB kept for the main process and the servers).
- **FLUX starts only with ≥ 11 GB of VRAM free** (its measured peak), otherwise LaMa takes over.
- **Tighter PyTorch cap beside FLUX:** 4 GB instead of 6 (measured: erasing needs ≤ 2.4 GB, even on the huge
  page).

**Second run, fast and quality mode:** every page right except the corrupt one (kept as it was), no retry
needed.
- **VRAM peaks:** 11.8 GB in fast mode, 14.6 GB in quality mode.
- **PyTorch per step:** reading peaks at 9.98 GB on the huge page (at the cap; anything larger now takes the
  8 MP retry); erasing ≤ 2.4 GB.

**Regressions:** all 49 pages of the four lettering suites are bit-identical (none had a block that didn't
fit). On the 5 check pages, the pipeline's every file is identical to the stage scripts'.

## Sound effects on paper (2026-11-07)

**Cause of the erased panel border on ja_aisazu_003:** a sound effect was kept only over artwork. One on
plain paper (ビビリビリ, 94% inside a Koharu onomatopoeia box) went down the flat-fill path like dialogue. It
was erased and then translated ("BZZT BZZT"), against the decision not to translate sound effects. Its hollow
letters touch the panel border, so the fill took the border with them.

**Fix** (`erase.ours`): a region flagged as a sound effect, outside a balloon, is kept when it would be
flat-filled, as it already is over art. Text on a card or sign (card fill) is still erased and translated:
Koharu also calls the printed 合格 on a paper (ja_color_over_art) "onomatopoeia", and it must stay
"Accepted".

The owner confirmed the rule (2026-11-07): the original sound effect always stays.

**Checked:**
- **Erasing:** across the 19 test pages (LaMa, old code vs new), only that one region changed (flat ->
  keep-sfx); 18 pages bit-identical.
- **Through the pipeline:** the sound effect and both panel borders match the original pixel for pixel,
  the block is skipped by translation as kept, and 合格 is still translated.

## Captions in a caption box (2026-11-07)

**Problem:** a free block (not in a balloon) got a region grown only a little sideways from its detector box.
A two-character reply in private_009's black band has a 49×28 px box, so its English came out at 13 px on two lines,
next to a caption at 19 px in the same band.

**Fix** (`letter.caption_box`): when a free block's erased box is one flat colour that isn't paper (a black
band, a coloured caption panel), its region is that whole same-coloured area inside its panel, minus a
margin, shared with the other blocks in it through the owner map. Free text on paper and text over art keep
the old region.

**Checked:** across the four lettering suites (49 pages), only that block changed (13 px on 2 lines -> 19 px
on 1 line, now the same size as the other caption in the band); every other page bit-identical.

## OCR vote for Japanese: does it change the translation? (2026-11-07)

**Question:** quality mode was meant to vote between CPT-flex, Baberu and manga-ocr (the reading closest to
the other two). On the private pages' crops that cut the OCR error rate from 1.7% to 1.0%. But DeepSeek also gets
Hayai's reading of every crop and already repaired those misses.

**Test** (`tests/ocr_vote_test.py`, removed with the vote on 2026-11-12): the 97 Japanese crops of the 5 Japanese test pages with routed OCR
(private_009/010, mt_example_original, ja_aisazu_003, ja_color_vertical), read by all three engines. Each page
was translated three times: CPT-flex's text twice (to see DeepSeek's own variation), the vote's text once;
Hayai's reading went along every time.

**Results:** the vote changes the reading of 9 crops.
- **6 make no difference to the English:** small kana and punctuation (ぇ/え, ィ/イ), a sound effect that
  is kept anyway, and 田親→母親, which DeepSeek had already fixed through Hayai.
- **1 slightly better:** a garbled two-word phrase on private_010 read correctly; the English came closer to the
  original, but the first was fine.
- **2 worse:**
  - ja_aisazu_003's handwritten ラーメンライス (CPT-flex right, checked on the crop) became ライス: "ramen
    with rice" became "rice".
  - A garbled title got more garbled: "Instant Ramen Seminar, Part 3" became nonsense.

**Conclusion:** with DeepSeek the vote doesn't improve the translations; on balance it makes them slightly
worse, and it costs two more OCR models per Japanese crop. Not built. CPT-flex plus Hayai's reading for
DeepSeek stays. (For Hy-MT2, which gets only one reading, the vote would fix 田親-type misses but bring the
same two errors.) **Decided 2026-11-07: the vote is dropped from quality mode.**

## Third hard hang: the GPU fell off the PCIe bus (2026-11-07)

During a 50-page fast-mode run (page 45; the profile run for the speed work), the PC hung like the first two
times. This time `sys_log.sh` was running, and its kernel log follower caught the last lines, 16 s after the
system journal had stopped writing:

```
01:08:07.372 amdgpu 0000:03:00.0: device lost from bus!
01:08:07.372 amdgpu 0000:03:00.0: SMU: bus error for message: AllowGfxOff(40) response:0xFFFFFFFF
01:08:07.372 amdgpu 0000:03:00.0: Failed to enable gfxoff!
```

- **What it means:** the graphics card dropped off the PCIe bus (reads return 0xFFFFFFFF). The display goes
  with it, and the system is left hung.
- **Just before:** the last sensor sample (01:08:07.04, 0.3 s earlier) shows the GPU jumping from idle (35 W,
  0% busy, the two samples before) to 265 W at 86 °C junction.
- **The workload:** it comes in bursts. In this run the GPU jumped from under 60 W to over 200 W within one
  second 20 times (3.4 per minute). The second hang also came after minutes of 70% load.
- **What's normal:** temperatures (junction ≤ 86 °C here, 94–96 °C seen without trouble before), VRAM (6 GB,
  under the cap), RAM (8 GB), CPU (64 °C). No PCIe/AER error was logged before, in this boot or earlier ones.
- **This kernel:** runs with `nowatchdog` (the CachyOS default); amdgpu `ppfeaturemask` 0xfff7bfff (GFXOFF on),
  `runpm` auto, ASPM policy default.

**Suspects, most likely first:**
1. **Power delivery:** the PSU or the GPU's power cables can't follow the RX 6800 XT's load steps; its
   transients are known to reach far above the 281 W cap for milliseconds.
2. **The GPU's deep-idle state (GFXOFF):** the bursty load keeps switching the GPU between it and full power.
   The failed message is the driver re-enabling it.
3. The PCIe link itself (slot, ASPM).

**Tests, all the owner's call (system and hardware settings):**
- Check that the GPU's two 8-pin connectors are fed by two separate cables from the PSU, not one cable with a
  daisy-chained second plug; check the PSU's rating (750 W+ is AMD's recommendation for this card).
- A lower power limit for the next runs, which also lowers the transients: write `230000000` to
  `/sys/class/drm/card1/device/hwmon/hwmon*/power1_cap`; it resets at reboot.
- GFXOFF off with the kernel parameter `amdgpu.ppfeaturemask=0xfff73fff` (the current mask without bit 15).
- `pcie_aspm=off`.

One change at a time, with `sys_log.sh` running. The hangs come about once per one to two hours of GPU work,
so a fix needs several hours of runs before it can be trusted.

**Stability so far with GFXOFF off:** five 50-page runs (three before Resizable BAR, two after; ~40 min of the
bursty load) and the PaddleOCR-VL tests: no hang, no amdgpu message. Still short of the "several hours".

**What others report (researched 2026-11-07):**
- **[drm/amd #3220](https://gitlab.freedesktop.org/drm/amd/-/issues/3220)** (RX 6800, Navi 21, closed):
  - **The same messages:** `Failed to enable gfxoff!` and `SMU: I'm not done with your previous command`,
    then a GPU reset and a full system reset.
  - **When:** during ROCm PyTorch and llama.cpp Vulkan work, while a desktop runs on the same card. Running
    from a text console "helps greatly"; the same work on Windows was stable.
  - **What helped:** `HSA_CU_MASK=0:0x0000FFFF` (half the compute units) stopped it, but much slower.
  - **What didn't:** `HSA_ENABLE_SDMA=0`, IOMMU off, PCIe Gen3, XMP off, `amdgpu.lockup_timeout`.
  - **AMD's answer:** Alex Deucher called it a firmware issue fixed in 2024's linux-firmware; the reporter
    still crashed with newer firmware.
- **[drm/amd #2756](https://gitlab.freedesktop.org/drm/amd/-/issues/2756)** (RX 6800 XT, open): black screen
  and a GPU stuck until a forced power-off, "ONLY on ROCm workloads", never while gaming. Unresolved; IOMMU off
  and `HSA_ENABLE_SDMA=0` didn't help.
- **[ArchWiki, AMDGPU](https://wiki.archlinux.org/title/AMDGPU), "System freezes or reboots when idle":**
  GFXOFF "can cause frequent, unrecoverable driver crashes". The well-known fix is a `ppfeaturemask` without
  `PP_GFXOFF_MASK`; it lists `0xfff73fff` (GFXOFF, GFX_DCS and OVERDRIVE off), which is this PC's current mask
  `0xfff7bfff` with GFXOFF off.
- **This PC is current:** linux-firmware 20261019, kernel 7.3.1 (it has the 2026 page-flip-timeout fixes),
  SMU firmware 0x003a5b00. Updating has nothing left to offer.
- **KDE Plasma (Wayland) runs on the same card** as the compute, the combination these reports share.

**GFXOFF off, first test (2026-11-07):** the owner set `amdgpu.ppfeaturemask=0xfff73fff` in
`/etc/default/limine` (clocks and power limit left at their defaults).
- **Three 50-page fast-mode runs back to back** (about 25 min of the same bursty load that hung): no hang, no
  amdgpu message in the kernel log, every page done. Encouraging, not proof: the hangs came about once per one
  to two hours of GPU work, so it needs more hours.
- **PaddleOCR-VL looked slower afterwards, but GFXOFF isn't the cause** (see "PaddleOCR-VL slow: the 256 MB
  BAR" below).

**Revised view:** the reports point at the SMU firmware's GFXOFF handling when compute and the display share a
Navi 21 card, more than at the PSU. The first test is GFXOFF off (`amdgpu.ppfeaturemask=0xfff73fff`); its cost
is a few watts more at idle. The power-cable check stays worth doing.

## Speed: profile and the first wins (2026-11-07)

**Profile** (per-model timers in `pipeline.py`, the 50-page set, fast mode, 611.7 s):
- **GPU lane, 457 s:** Hayai 204 s (103 s in OCR, 101 s reading every region again in erasing), PaddleOCR-VL
  52.5 s (146 Korean/Chinese crops), glyph segmenter 35.5 s, LaMa 34.5 s, Koharu 27.6 s, CPT-flex 13.5 s,
  ogkalu 3.1 s; erasing's own CPU work ~48 s.
- **Lettering after the GPU lane:** 150 s (first pass 60 s, shortening 15 s, re-measure ~30 s, the 21 changed
  pages again 38 s).

**1. Erasing takes the "already English" flag from OCR's routing** (`erase.region_flags`) instead of reading
every region with Hayai again; a region no routed crop covers is still read.
- **Reusing readings box by box wasn't safe:** only 25% of regions match a crop, and 23 of 875 got a different
  answer from the padded crop (a Korean shout read as "MAAHA!!").
- **The routing gives the same answer on 99.3% of 2996 regions.** The 21 others are 5 distinct crops, all
  better kept: a Korean sizzle sound effect over art, a background building with no text, a copyright line.
- **Checked:** 19 test pages erased with LaMa, old code vs new: bit-identical, every region's method the same.
- **Measured:** 611.7 -> 515.5 s per 50 pages; erasing 184 -> 82 s; Hayai calls in erasing 535 -> 0.

**2. PaddleOCR-VL 4 requests at a time: no gain, not used** (`tests/paddle_concurrency_test.py`, a fresh
server for each pass, since llama-server answers repeated requests from its cache): 40.0 s one at a time vs
39.7 s four at a time, and 1 of 64 readings changed (a line break).

**3. The letterer** (profiled on a 2297×3123 page: 78 s for both passes):
- **`runs_through`:** half the time, 967k calls walking mask rows pixel by pixel in Python. Now numpy over the
  row's run boundaries (identical on 20,000 random rows).
- **Row runs remembered per region and centre** (`row_run`): fitting tries many sizes in the same balloon.
  Each entry goes when its region is freed.
- **The footprint dilation** runs in a window around the text (`dilate_local`), and all balloons are dilated
  once per page instead of once per free block (`near_bubbles`). Identical on 600 random masks.
- **Results:** that page 39.2 + 21.5 s -> 19.1 + 19.3 s; a 760×1200 page 5.1 + 3.2 s -> 2.6 + 2.6 s. All 49
  pages of the four lettering suites bit-identical.

**Result, 50 pages, fast mode** (three runs, with GFXOFF off): 498.4 / 491.1 / 498.6 s, against 611.7 s
before: **~19% faster** with identical output. With Resizable BAR on as well (see below): 446.3 / 433.5 s,
**~28% faster** than the 611.7 s. The lettering tail after the GPU lane went from 150–164 s to
113–125 s.
- **PaddleOCR-VL was in its slow state in all three runs** (82–87 s instead of 50 s, ~35 s); see "PaddleOCR-VL
  slow: the 256 MB BAR" below. In its fast state they would be ~460 s.

**Not done:**
- **OCR batching** (Hayai is still 98 s, the largest model cost), and the batching test it needs. (Done on
  2026-11-12: "Speed: Hayai reads a page's crops together".)
- **Keeping the chapter size fixed through shortening:** dropped after the letterer got 3× faster (see
  "Speed: the letterer works around each balloon"): it would save ~5–10 s per chapter, change the output and
  complicate resuming.

## PaddleOCR-VL slow: the 256 MB BAR (2026-11-07)

**Symptom:** after GFXOFF was turned off, PaddleOCR-VL's prompt processing (where the image goes through the
vision encoder) took ~2.7 ms per token instead of 1.35. Decoding was unchanged (3.65 ms/token).

**What it isn't:**
- **GFXOFF:** alone, it takes 3.0 ms/token with GFXOFF on and 2.6 with it off.
- **Clocks:** core ~2400 MHz and memory at its 1000 MHz maximum throughout.
- **CPU contention:** 6 busy processes beside it, no change.
- **Light ROCm work beside it:** no change.
- **The COMPUTE power profile:** set by hand, 2.83 ms/token at a lower clock.

**What the logs show:** every PaddleOCR-VL log on disk, across boots, is in one of two states:
- **Fast (~0.7 ms/token):** the stage scripts, the quality check, awk_fast.
- **Slow (2.3–3.9 ms/token):** the pipeline one minute after the stage scripts on the same pages, the resume
  tests, the 50-page runs, every run after the reboot.

In prof50b the first 111 of 146 requests were fast and every one after 00:39:23 slow. At 00:39:19 the GTT
counter (GPU memory kept in system RAM) grew by 100 MB, with PyTorch at its peak (10.7 GB). In the slow runs
GTT grew by ~470 MB as soon as the server started, with VRAM already at 9.9 GB.

**Cause:** the CPU-visible VRAM window (BAR) is 256 MB (`Detected VRAM RAM=16368M, BAR=256M`, the BAR mapped
at 0x90000000 below 4 GB), and the desktop alone uses 173 MB of it. Buffers the CPU must reach live in that
window. When it fills up (VRAM pressure from PyTorch), the server's buffers go to system RAM, and its vision
encoder then runs ~4× slower until the server ends.

**Fix:** Resizable BAR. The board supports it (TUF Z390-PLUS GAMING, BIOS 3002 or later; this PC has 3006), and
amdgpu enlarges the BAR itself when the BIOS gives the card 64-bit address space. In the BIOS: "Above 4G
Decoding" on, "Re-Size BAR Support" on (CSM off, already the case with UEFI boot). Expected after a reboot: the
kernel log says `BAR=16384M`, and PaddleOCR-VL stays at ~0.7 ms/token in the pipeline.

**Result** (the owner enabled Above 4G Decoding and Re-Size BAR; the kernel log now says `BAR=16384M`, and
all 16368 MB are CPU-visible; GFXOFF still off):
- **PaddleOCR-VL alone, the 64 Korean/Chinese test crops:** 12.2 s instead of 34–40 s; 0.72 ms/token, the
  fast state.
- **The 50-page job, fast mode, twice:** 446.3 and 433.5 s; PaddleOCR-VL 29.1 and 28.7 s instead of 82–87 s
  (and less than the 50 s of the old partly-fast runs). GTT now peaks at 81–98 MB instead of 500+; nothing
  spills. No failed page, no kernel message.

## Speed: the letterer works around each balloon (2026-11-07)

**Profile** (4 pages of the 50-page set, both passes, 43.5 s): the measuring pass and the final pass cost the
same (21.5 / 22.1 s), because most of the time was the per-page setup that both passes repeat, not the fitting
(5.6 s). The setup ran full-page operations once per balloon: `binary_fill_holes` 8.1 s, a full-page colour
mask per balloon ~5 s, the traced-balloon search 3.0 s (a page-wide connected-components pass per block), the
inscribed-radius distance map, the erosion of the region and `np.nonzero` on page-sized masks.

**Change** (`letter.py`): those steps run in a window around the balloon and its text (`window`, `mask_box`,
`mask_centre`). Each window keeps a margin of zeros at least as wide as the step reaches (2 px for the 5×5
distance mask, m + 2 for the erosion, 12 px for the closing in the traced balloon, 1 px for filling holes),
so the result inside equals the full-page one and outside it is empty. A traced balloon without a hint box
uses one page-wide component labelling per page instead of one per block. Centres come from exact integer
sums, so they match `np.nonzero(...).mean()` to the last bit.

**Checked: bit-identical.**
- 117 page letterings of pipeline jobs: the 50-page set with its first and its shortened script, and the
  17 awkward pages. Measuring results, chapter sizes, layouts and image hashes all identical
  (`out/letter_ref.py`, `out/letter_regress/`).
- The four older lettering suites, old (HEAD) vs new code: 49 pages including vertical Japanese, colour pages,
  the Hy-MT2 and DeepSeek scripts and the private pages. Layouts, pixels and console output identical.
- End to end on the demo manga (17 pages, three chapters: `samples/demo/full`, `samples/color`, `samples/zh`;
  fast mode, DeepSeek): the full pipeline with the new code, then the same jobs lettered again by the
  committed code (resumed from the finished translations). All 17 CBZ pages byte-identical and all layouts
  the same, including the colour chapter, where shortening moved the chapter size (51.5 -> 51.75) and every
  page was lettered again.

**Measured:**
- Those 4 pages: 43.5 → 18.1 s.
- The 50-page set: measuring 188 → 55 s CPU, final pass 200 → 64 s.
- Lettering a whole 50-page job after reading and erasing (a resumed copy, shortening with DeepSeek again):
  **153.9 → 55.4 s** (CPU 690 → 198 s), 6 lettering processes. In a full run the measuring pass overlaps the
  GPU lane, so the tail after the last GPU page (115 s before) should shrink to about 40–50 s. Shortening
  itself (~14 s, DeepSeek, 4 requests at a time) is now the largest part of the tail.

**Left:** the owner map (one distance transform per block over the whole page, ~0.3 s per page pass) and the
fitting search; neither is worth more than a few seconds per chapter.

## Sound effects the detector misses (2026-11-07)

**Found in the demo check:**
- **pc_e31p02:** the hollow orange 트슈우우우웅! over the flames became "SSSSSS...!", and erasing its box also
  took the end of the neighbouring 콰지지지직!!!. Another one at the bottom of the page became "SSSSSSSS!!".
- **pc_e06p04:** the scattered 啪 claps became "CLAP CLAP CLAP".
- **Cause:** a region counted as a sound effect only inside a Koharu "onomatopoeia" box. For these Koharu found
  only "text" at 0.26–0.35 and no onomatopoeia box, and ogkalu found nothing. So they were erased (LaMa) and
  translated like dialogue, against the decision that the original sound effect always stays.

**Fix** (`erase.repeated_sound`, used by `region_flags`): a region also counts as a sound effect when its OCR
reads like one drawn as repetition:
- 3–16 letters, punctuation not counted, at most 67% of them distinct;
- one character or a unit of up to 3 characters repeated at least 3 times in a row (뚜슈유유유윽,
  스수수수수수수, 啪啦啪啦啪啦, ドドドド).

It then takes the existing sound-effect path: kept over art and on paper, and a card fill only when the card is
clearly a large object. Translation skips what the eraser kept.

**Checked:**
- **Every region outside a balloon in all test jobs** (2617, including repeated runs of the same pages): the
  rule flags only the Korean sound effects of the two colour pages and the Chinese claps. Some of them Koharu
  had already caught. No dialogue, sign or caption is flagged: 현상수배 ("WANTED"), 科魔那市魔药大赛, つづく and
  the narration over art stay translated.
- **The demo manga end to end** (17 pages, fast mode), before vs after: erasing pixel-identical on 15 pages.
  On pc_e31p02 and pc_e06p04 exactly the three regions changed (lama -> keep-sfx), with no erased pixel
  different outside them. The pages show the original sound effects, and 콰지지지직!!! is whole again.

**Not covered:** a sound effect that is neither in an onomatopoeia box nor repetition (ドーン, a single 啪)
is still erased and translated.

**The opposite case: narration kept as a sound effect** (the owner's chapter, page 2, the only page looked
at, with permission): vertical narration on paper was kept untranslated.
- **Cause:** Koharu read it as text at 0.97 and ogkalu as free text at 0.94, but a weak Koharu onomatopoeia box
  (0.21, 13× the text's size, over half the panel) contained it. Inside an onomatopoeia box it counted as a
  sound effect, and since the "sound effects on paper" rule that means kept.
- **Measured on every region kept as a sound effect through an onomatopoeia box on the test pages:**
  Koharu "text" at most 0.33, ogkalu text at most 0.39.
- **Fix** (`erase.SURE_TEXT`): a detector sure it is text (Koharu ≥ 0.6 or ogkalu ≥ 0.8) overrules the
  onomatopoeia box. On the test jobs no region changes; on that page the narration is erased and translated.
- **Old jobs:** `pipeline.STEP_REVS` records the revision of reading and erasing in `job.json`. The eraser is
  now revision 2, so a job erased before redoes erasing on its next resume or re-translation (the pages read
  are kept), then translates and letters again. Checked on a demo job: erased again (25 s of GPU, no detection
  or OCR), and the next resume reuses everything.

## Thought clouds filled by their text (2026-11-07)

**Found on the owner's chapter, page 13** (records of that page only, with permission): English spilled over
the outline of two thought clouds.
- **Cause:** neither detector had the clouds as balloons (Koharu found neither; ogkalu found one, at 0.61), so
  the letterer traced them. Both traced cleanly (one colour inside, all the letters enclosed), but a traced
  balloon had to be at least 80% of the text's detection box. Vertical text fills these clouds, the box
  reaches into the outline, and the inside measured 0.73 and 0.67 of it. Both were rejected, set as free text
  (grown sideways for English) and crossed the outline.
- **The name labels on koharu_det_1** trace to 0.51-0.66 of their box too. A plain 50% minimum made them
  traced: three measured sizes changed, and on one copy "COMMITTEE" went from 14 px hyphenated to 10 px.
- **Fix** (`letter.traced_balloon`): 50% for a traced shape at least 4 letters (the page's source size)
  across, 80% otherwise. The clouds are ~150 px across (7× the letters); the labels 14-33 px (1-2×).
- **Checked:** the 117 pipeline-job letterings and the four suites (49 pages) bit-identical to before. Page 13
  re-lettered: both clouds now traced, 19 px over 5 lines and 27 px over 2 lines, nothing outside the clouds
  (21 px and 28 px as free text before).

## Fourth hard hang: fast mode, again right after a wake-up (2026-11-07)

**What happened:** the owner's 107-page Chinese chapter, fast mode, DeepSeek, private, through `s-translator`.
The PC hung 1.6 min in, after 6 pages (GFXOFF off, Resizable BAR on).
- **Sensor log** (`~/s-translator-jobs/cli/<job>.sys/sys.csv`): the last sample, 14:37:06.9, is 204 W, 99% busy,
  2348 MHz, a second after 84 W. Junction 79 °C (max 82), VRAM 7.2 GB, CPU 72 °C: nothing hot or full.
- **Kernel log:** nothing (the third hang logged "device lost from bus"); the journal's last kernel line is
  from 13:24.
- **The same moment as the third hang:** 35 W at 0 MHz, then 265 W. Both came in the second after the GPU woke
  from deep idle to full load.

**Is it fast mode?** Partly: fast mode wakes the GPU more, but the jump rate isn't very different.

| Run | idle→full jumps / min | wake-ups from deep idle / min | time in deep idle | mean W |
|---|---|---|---|---|
| fast, 50 pages (5 runs, no hang) | 4.8-8.4 | 9.0-10.3 | 46-54% | 84-90 |
| fast, 3rd hang | 7.4 | 11.5 | 33% | 99 |
| fast, 4th hang | 5.7 | 8.8 | 46% | 86 |
| quality, 44 pages (no hang) | 5.7 | 7.3 | 18% | 208 |

Fast mode spends half its time idle and wakes the GPU to full clock ~10 times a minute (every page: detection,
OCR, LaMa, with CPU work between). Quality mode wakes it as often while reading, then FLUX holds a steady load.
What the hangs share is a step from idle to full power. That points at power delivery (the card's transient
spikes, far above the 1 s average the sensors show) rather than at any fast-mode code.

**The owner adds:** years of heavy gaming on this card without one hang; only this workload hangs it. That
weighs against a plainly weak PSU and towards the compute path: ROCm (PyTorch) and Vulkan compute
(llama-server, sd-server) on the card that also drives the desktop, with power states changing every few
seconds, which games don't do. drm/amd #2756 is the same card with the same symptom (black screen, reboot)
under ROCm workloads only.

**The owner's tests (system settings, reversible):**
- **Cap the clock** during jobs (`power_dpm_force_performance_level=manual`, `pp_dpm_sclk` levels 0-1:
  at most 1600 MHz instead of 2575), so the steps are smaller. The power cap can't go below 264 W
  (281 W now), so it can't do this.
- **The cables:** two separate PCIe power cables from the PSU, not one cable with a daisy-chained second plug.
- **Reproducer:** the same chapter in fast mode hung within 2 minutes.

**First test, same day:**
- **`pp_dpm_sclk` "0 1" doesn't cap the clock on Navi 21:** its steps are min/current/max, not fixed levels,
  and under load the clock still reached 2245-2399 MHz. That test was stopped.
- **`power_dpm_force_performance_level=profile_standard` holds the clock at 1756-1818 MHz,** loaded or idle.
  The same chapter in fast mode then ran its remaining 94 pages through (107 written, 8.3 min, 0 failed)
  without a hang:

| | power | clock | wake-ups from deep idle | idle→full jumps |
|---|---|---|---|---|
| the run that hung (1.6 min) | 40-261 W | 0-2405 MHz | 8.8 / min | 5.7 / min |
| with profile_standard (8.2 min) | 80-193 W (mean 117) | 1756-1818 MHz | 0 | 1 in all |

One run isn't proof (five fast runs passed without the setting before), but this chapter hung within 2 minutes
without it. The setting resets at boot, and it also caps games at ~1.8 GHz.

**Second test: `profile_peak`** (clock held at max, so the GPU never idles but power still jumps): the same
chapter from scratch (a fresh job, all 107 pages read and erased) ran through, 9.2 min, 0 failed.

| | power | clock | +80 W within 1 s | wake-ups from deep idle |
|---|---|---|---|---|
| the run that hung (1.6 min) | 40-261 W | 0-2405 MHz | 5.7 / min from idle | 8.8 / min |
| profile_standard (8.2 min) | 80-193 W | 1756-1818 MHz | 1 in all | 0 |
| profile_peak (9.0 min) | 156-285 W | 2071-2403 MHz | 84 (9.3 / min) | 0 |

84 jumps of +80 W or more, up to the 285 W limit at 97 °C junction, did not hang the card. What the hangs
need is the climb from deep idle (clock near 0, lowest voltage) to full load. That is the driver's and the
card's firmware's power management, not power delivery, which fits the owner's years of stable gaming (games
rarely let the GPU drop that far between frames).
- **Workaround:** `profile_standard` during jobs (cooler: mean 117 W, junction ≤ 79 °C; about as fast:
  4.7 vs 5.1 s/page here).
- **To find out more:** the LTS kernel (6.18) with `auto` would show whether kernel 7.3's driver is at fault;
  either way it is worth a drm/amd report with these numbers.

**Third test: the LTS kernel** (`linux-cachyos-lts` 6.18.55, power level `auto`, everything else the same):
the same chapter from scratch ran through, 107 pages, 10.0 min, 0 failed. This time the GPU did drop to deep
idle and wake up, as often as in the run that hung on 7.3:

| kernel 7.3.1, `auto`: the hang | kernel 6.18 LTS, `auto` |
|---|---|
| 1.6 min, then hung | 9.8 min, finished |
| 8.8 wake-ups from deep idle / min | 7.9 / min (78 in all) |
| 40-261 W, 0-2405 MHz | 37-275 W, 3-2438 MHz |

The only kernel messages were "queue evicted" when the job's compute queues were freed at exit. **Working
theory:** a regression in kernel 7.3's amdgpu (or its power-management firmware handling) on Navi 21 when it
wakes from deep idle under compute load. That is software, which fits the years of stable gaming (on older
kernels). One clean run is not proof (7.3 also passed some runs), so more LTS runs are needed. Until then:
translate on the LTS kernel, or on 7.3 with `profile_standard`.

**Fourth test: back on kernel 7.3.1, `auto`** (a clean reboot, the same chapter from scratch): **hung again**
after 2.6 min, 20 pages. The last sample (16:51:56.7) is 75 W at 2422 MHz, two seconds after the clock was at
3 MHz; no kernel message. The same moment as every hang caught so far.

| this chapter, fast mode | wake-ups from deep idle | result |
|---|---|---|
| kernel 7.3.1, `auto` (14:37) | 14 | hung after 1.6 min |
| kernel 7.3.1, `auto` (16:51) | 23 | hung after 2.6 min |
| kernel 7.3.1, `profile_standard` | 0 | finished (94 pages) |
| kernel 7.3.1, `profile_peak` | 0 | finished (107 pages) |
| kernel 6.18 LTS, `auto` | 78 | finished (107 pages) |

If the LTS kernel hung on wake-ups as often as 7.3 does on this chapter (about one in 18), surviving 78 would
happen about 1% of the time. **Conclusion:** the amdgpu driver/firmware power management on Navi 21, triggered
by waking from deep idle under this compute load (ROCm plus Vulkan llama-server on the same card), and far more
often on 7.3 than on 6.18 here. It is not the hardware.
- **Others have the same signature** ("device lost from bus", SMU messages returning 0xFFFFFFFF), mostly under
  games, on RX 6800 XT/6900 XT and RDNA3/4, on kernels 7.0-7.2 and on 6.18 LTS too (vkd3d-proton #3347, SteamOS
  #2910/#2953, CachyOS and Arch forum threads; no drm/amd issue filed, no fix). So 6.18 is probably less prone,
  not immune. One RX 6800 XT owner found the LTS kernel plus a higher minimum clock helped, which matches. The 50-page runs that passed on 7.3 had fewer Korean/Chinese pages, so the OCR server (Vulkan) and
PyTorch (ROCm) took turns less often.
- **Setup:** ~~`profile_standard` during jobs is the dependable fix~~: it hung too; see "Later the same day".
- **Upstream:** worth a drm/amd report with this table and the sensor logs (`bench/out/hang4/`,
  `bench/out/hang4k73/`).

## Later the same day: it is Vulkan compute, not the clocks (2026-11-07, evening)

The conclusions above about wake-ups and `profile_standard` did not hold. More hangs, the same chapter:

| when | kernel | GFXOFF | power level | what the card was doing | result |
|---|---|---|---|---|---|
| 17:12 | 7.3.1 | off | auto | quality mode | hung |
| 17:14 | 6.18 LTS | off | auto | quality mode (resumed) | hung after 32 s |
| 17:25 | 7.3.1 | off | **profile_standard** (clock 1767-1820 MHz, no deep idle) | quality mode, reading (35 pages) | **hung** at 95-197 W, 73 °C |
| 17:54 | 7.3.1 | off | auto | **fast mode with `PADDLE_OFF=1`: no Vulkan on the card** (Hayai reads Chinese) | **finished**, 107 pages, 6.6 min, 52 wake-ups, up to 274 W |
| 18:10 | 7.3.1 | **on** | auto | **new order:** all pages' ROCm reading (4 min, fine), then PaddleOCR-VL alone on Vulkan | **hung 47 s into the Vulkan phase**, PyTorch loaded but idle |

- **Conclusion:** the hangs come with Vulkan compute on this card: `llama-server` (PaddleOCR-VL, and in quality mode
  `sd-server` FLUX) through Mesa's RADV, PyTorch (ROCm) loaded beside it or not. Kernel, GFXOFF, clock level and
  switching between ROCm and Vulkan are not the cause. Every hang on this chapter had the Vulkan OCR server working;
  the one run without it finished. (The very first hang, 2026-11-06, was PyTorch FLUX on ROCm, at 16 GB VRAM.)
- **Timeline:** Mesa (and vulkan-radeon) went 26.2.5 → 26.2.6 on 2026-11-06 at 11:07, the morning the hangs began;
  26.2.5 is still in the pacman cache. The gamers with the same signature (vkd3d-proton #3347) run RADV too.
- **Plan (agreed with the owner): everything on ROCm.** Build llama.cpp and stable-diffusion.cpp with HIP for gfx1030
  (the owner installs `rocm-hip-runtime rocm-llvm hipblas rocblas rocm-cmake`, ROCm 7.2.4, 25 packages, 2.6 GB), use
  them for PaddleOCR-VL, FLUX and Hy-MT2, check the readings and pages against the Vulkan ones, then run the chapter.
  A Mesa downgrade to 26.2.5 is the other test.

**Code from this (uncommitted):**
- `pipeline.py`: `PADDLE_OFF=1` keeps PaddleOCR-VL off the card (test switch). `read_all()`: every page's ROCm
  reading first (`NeedsVulkan`, `GpuLane.cached_rocm`), then the Korean/Chinese crops on Vulkan in one batch
  (`finish_read`), then the server stops (`drop_vulkan`); `handover()` at both switches (synchronize, free, wait
  for VRAM to settle, 2 s). Demo regression (13 pages, zh + mixed): detection, OCR and erasing identical to the
  old order; ~7-11 s slower per chapter.
- `cli.py`: the progress line knows the "reading Korean/Chinese" phase.
- Sensor logs: `bench/out/hang-lts-quality/`, `hang-standard/`, `hang-novulkan/`, `hang-reorder/` (the last under
  `~/s-translator-jobs/test-reorder/`).

## All on ROCm: llama.cpp and stable-diffusion.cpp built with HIP (2026-11-07, evening)

Nothing in the pipeline uses Vulkan any more. The owner installed `rocm-hip-runtime rocm-llvm hipblas rocblas
rocm-cmake` (ROCm 7.2.4); both servers are built from source for gfx1030 (git-ignored, under `bench/models/`):

- **llama.cpp** `_src_llamacpp/build-hip`, the same commit as the system Vulkan build (d812350, b11429): 3 min 52 s.
- **stable-diffusion.cpp** `_src_sdcpp/build-hip` (same source as `build-vk`): `sd-server` 5 min 14 s, `sd-cli` 6 s.
- Build flags: `-G Ninja -DGGML_HIP=ON` (sd.cpp: `-DSD_HIPBLAS=ON`) `-DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm`, with `HIPCXX=/opt/rocm/lib/llvm/bin/clang HIP_PATH=/opt/rocm`. Without
  `--rocm-path`, ROCm's clang takes `/opt/rocm/lib` for the HIP install and finds no `hip/hip_fp16.h`.
- `pipeline.LLAMA_SERVER` and `erase.SD_SERVER` point at them (env overrides for A/B tests); `sdcpp_test.py` takes
  `SD_CLI`. The reading phases are renamed for what they are now: PyTorch then llama-server (`NeedsServer`,
  `SERVER_ENGINES`, `drop_server`, phases `"torch"`/`"server"`); the order and the handover stay.

**Same output:**
- **PaddleOCR-VL:** all 42 readings on the demo sets (27 zh, 15 in the mixed set) identical to Vulkan's; 6.9 s vs
  7.9 s for 28 crops, 4.4 vs 4.5 s for 15.
- **Fast mode from scratch** (13 pages): detection, masks, boxes, OCR and erased pages identical to the Vulkan runs,
  file by file (`cmp_jobs.py`); only the lettering differs, from DeepSeek's wording (it varies run to run).
  64.4 s vs 72.6 s (zh, 4 pages), 110.5 vs 114.4 s (mixed, 9 pages).
- **FLUX, 27-case benchmark** (`sdcpp_test.py run hip`, same flags and prompt as `res_sdcpp_q8`): LPIPS 0.1828 vs
  0.1822 for Vulkan (detailed 0.1941 vs 0.1935, smoother 0.1706 vs 0.1701); raw outputs 0.6 levels apart on average
  (float rounding), the same by eye on the 6 cases furthest apart (`out/flux_hip_vs_vk.png`). Sampling 8.4 s vs 8.0 s.
- **Quality mode** (9 demo pages): 240.7 s, FLUX 6.2 s per region in the warm server, peak 14.6 GB VRAM (PyTorch
  2.3 GB of it while erasing), 283 W, junction 96 °C. The HIP `sd-server` needs about what the Vulkan one did
  (~11 GB at its peak), so PyTorch's 4 GB ceiling in quality mode (`gpu.cap`, total − 12 GB) stays as it was.

**A stall from two HIP processes, fixed: `GPU_MAX_HW_QUEUES=2`.** The first quality run took 322 s: one LaMa
call (the fallback after FLUX redrew a letter on `ja_color_vertical`, a ~520×800 crop) took 91.7 s, the GPU at 99%
busy but 65 W, no error in the kernel log, no memory spilled to system RAM (GTT flat). Redoing that page reproduced
it, and both repeats ran past 8 minutes before I stopped them:

| redo of `ja_color_vertical` (quality mode, HIP sd-server resident) | the LaMa fallback |
|---|---|
| PyTorch capped at 4 GB (as shipped) | stalled, > 8 min |
| no cap (10 GB, as in fast mode) | stalled, > 1 min, the same pattern |
| cap, **`GPU_MAX_HW_QUEUES=2`** | **4.3 s** |
| LaMa alone, cap, with or without an idle warm sd-server (1504×2040 input) | 0.5–6.3 s |

The card gives ROCm 8 compute queues (`num_cp_queues 8`); HIP opens up to 4 per process by default. PyTorch and a
HIP `sd-server` fill all 8, and past that the GPU's scheduler time-slices the processes, saving and restoring their
running waves each time: busy, nearly no work. With Vulkan, `sd-server` never used those queues. `pipeline.py`
(and `erase.py` for standalone runs) now sets `GPU_MAX_HW_QUEUES=2` before torch loads; the servers inherit it.
FLUX speed is unchanged with 2 (6.2 s per region with 4 or 2).

**The hang reproducer on ROCm (19:28, fast mode, the owner's 107-page Chinese chapter, kernel 7.3.1, GFXOFF on,
`auto`): finished, no hang**, 10.4 min, 0 pages failed. PaddleOCR-VL read 707 crops in 113 s on ROCm (the phase
that hung within 47 s on Vulkan); 154 s above 200 W, peak 278 W, junction 98 °C, VRAM 9.0 GB, GTT flat, nothing in
the kernel log. Every earlier run of this chapter with Vulkan on the card hung.

**Quality mode on the same chapter (19:41): finished, no hang**, 43.8 min, 0 pages failed. FLUX erased 333
regions in 2088 s (6.3 s each) on the HIP `sd-server`; 12 LaMa fallbacks took 13.9 s in all (the queue limit holds);
PaddleOCR-VL 707 crops in 114 s. **33.5 minutes above 200 W**, peak 285 W, junction 98 °C, nothing in the kernel log.
VRAM peaked at 15.8 of 16 GB (GTT 142 MB): no failure, but the closest to full so far. Every Vulkan quality run of
this chapter hung within minutes. **Conclusion: on ROCm the hard hangs are gone**; Vulkan compute (RADV) was the
trigger. Sensor logs: `~/s-translator-jobs/test-rocm/`. Logs: `bench/out/hip_check_sys/`, `flux_hip_sys/`, `flux_hip_demo_sys/`, `cap_ab_*_sys/`,
`queues_test_sys/`, `final_check_sys/`; jobs `out/jobs/demo_*_hip`, `rocm_*`.

## Fast mode page by page again (2026-11-07, night)

**Why:** the reading order from "Later the same day" (every page's PyTorch reading, then PaddleOCR-VL once, then
every page erased) was there to switch between ROCm and Vulkan only twice. With everything on ROCm it only cost
time: a page goes to DeepSeek once it is erased, so on the 107-page Chinese chapter translation began ~6.5 min in
and ended **158 s after the GPU work** (`after_last_gpu_page_s`), in a 624 s run. Translation can't run in parallel
instead: each page is sent with the last 12 lines of the one before.

**Change:** fast mode reads and erases page by page again (the loop from before the reorder), and PaddleOCR-VL's
server stops after the last page. Quality mode keeps reading everything first: sd-server needs the readers'
VRAM, and its translation tail was 19 s anyway.

**Checked** (demo sets, fast mode, against this evening's two-phase ROCm runs): detection, masks, boxes, OCR and
erased pages identical on all 13 pages. PyTorch and PaddleOCR-VL together peaked at 10.9 GB VRAM.

**A/B on the three demo chapters** (17 pages, fast mode, DeepSeek; the committed two-phase code from a temporary
copy vs page by page, run back to back; `out/order_ab.sh`): reading and erasing identical on all 17 pages
(`cmp_jobs.py`; only the lettering differs, from DeepSeek's wording).

| chapter | two-phase | page by page | |
|---|---|---|---|
| zh, 4 pages | 67.1 s | 68.3 s | +1.2 s (noise) |
| color, 4 pages | 62.6 s | 57.8 s | −4.8 s |
| full (mixed), 9 pages | 120.5 s | 106.5 s | −14.0 s (the tail after the GPU 26.8 → 18.0 s) |
| all 17 | 250.2 s | 232.6 s | **−7%** |

The gain grows with chapter length (the translation lane starts ~6 min earlier on 107 pages); the 107-page
chapter has not been run with it yet.

## Input limits for other people's files (2026-11-07, night)

Before taking files from strangers (a small paid service is being tried): `unpack()` read every archive entry
whole into memory, with no limit, so a ZIP bomb (a small file that unpacks to gigabytes) or a giant image
could fill the 16 GB of RAM and freeze the PC. File names were already safe (rewritten to `[A-Za-z0-9_-]`).

`pipeline.LIMITS`, checked from the ZIP headers before anything is unpacked (Python's zipfile stops at the
declared size and fails the CRC check, so the headers can't lie): 200 MB per file, 3 GB in all, 100× compression
for files over 1 MB, 3000 files per archive, 1000 pages, 100 MP per page (from the image header). Over them:
exit 5, "INPUT REFUSED" with sizes only. `tests/input_limits_test.py`: a normal chapter unpacks byte-identical;
a 250 MB entry, a 1029× entry, 3001 files, 108 and 200 MP pages, too many pages and too much in a folder are
refused; `pipeline.py` exits 5; the CLI prints REFUSED and the runner moves the file to `failed/` (checked by
hand). The owner's current chapter passes.

## Big sound effects that don't repeat (2026-11-08)

**Found** on page 45 of the owner's chapter (looked at with permission, quality mode): a huge brush-lettered
ゴドンッ ("thud") inside a white jagged shape was taken for text over art. The eraser removed only the parts the
glyph segmenter calls text (the ゛ dots, the small ッ), left the thick strokes, smeared gray over the gaps and
the katakana sound effect below, and the translator lettered "THUD" on top. Sound effects were kept only inside
a Koharu onomatopoeia box or when repeated (`repeated_sound`); this one was neither.

**Rule** (`erase.big_sound`, applied in `region_flags`): a region is a sound effect when it has 1-8 letters,
all kana, or all hangul (up to 6), or all from a short list of sound-effect hanzi (up to 4), and its characters
are at least 3× the page's dialogue (median character size, √(box area / letters), of the regions inside
balloons with 4+ letters), or 6% of the page height on a page without dialogue. A detector's "sure text"
doesn't overrule it: the detectors call such big letters text. Kept sound effects are not translated, as before.

**Checked:** page 45: ゴドンッ 290.7 px against 44.1 px of dialogue: kept; the narration (48 px) and a short cry
stay text. On 86 distinct pages from the bench jobs (the three demo chapters, the awkward set, the 50-page set,
robust and sfx checks), flags with and without the rule: one other region changes, the big orange Korean
푸슈우우웅! over art on page 050 (OCR read it as 위원위원!, 229 px), also a sound effect. Every other page's
flags, and so its erasing, are unchanged. `tests/big_sound_test.py`: 13 cases (titles like 第3話, Chinese words,
dialogue-sized kana, 9+ letters, latin all stay text). `pipeline.STEP_REVS["erase"]` is now 3: older jobs erase
and translate again on their next run.

## Moved to Kubuntu 26.10 (2026-11-09)

**Setup:** same PC (dual boot with the CachyOS install the bench ran on so far), Kubuntu 26.10 (kernel 7.3.0-10-generic, no amdgpu options on the command line; Resizable
BAR still on). The venv came over unchanged; it needed uv's Python 3.12 again (`uv python install 3.12`, Ubuntu
has no 3.12). The HIP builds of llama.cpp and sd.cpp from Arch are kept and run on Ubuntu's own ROCm runtime
packages (`libamdhip64-7`, `libhipblas3`, `librocblas5` and their dependencies), plus `libssl3t64` for
llama-server (Ubuntu ships OpenSSL 4). The repo now lives in `~/Documenti/Progetti/s-translator`, and the link
`~/s-translator` points to it: llama.cpp's RUNPATH and three test scripts use the old path.

**Checked:** `samples/demo/full` (9 pages), quality then fast mode, against `rocm_full_quality` and
`rocm_full_fast` from Arch (`out/kubuntu_check/`, system log beside it):
- Reading: every detection mask, glyph mask, crop (141) and OCR reading identical, PaddleOCR-VL on
  llama-server included. Only ogkalu's box coordinates differ, by under 0.0005 px.
- LaMa erasing pixel-identical (the PNG bytes differ, the pixels don't). FLUX on sd-server: 21 regions, all
  passed the redraw check (1 LaMa call, as on Arch); the pages look the same.
- 0 failed pages in both runs, no kernel messages, peak 283 W, junction 93 °C.

**Measured:** fast 128.9 s (Arch: 106.5-114.4 s over six runs), quality 274.6 s (Arch 240.7 s). The models'
own times are close (LaMa 18.3 s, Arch 17.3-18.1 s); most of the gap is loading models (fast: 24.4 s against
12-17 s), plus FLUX 141.5 s against 130.6 s and PaddleOCR-VL 5.3-7.8 s against 3.9 s.

**Not the disk:** Kubuntu is on a SATA SSD (Samsung 850 EVO, 548 MB/s uncached), the old system on the NVMe
(1.0 GB/s on the same model file). A second fast run, with the models already cached, took 130.0 s (loading
23.2 s): no faster. **The old system was CachyOS** (kernel 7.3.3-1-cachyos, `Dynamic Preempt: full`, the
command line also had `nowatchdog`); Kubuntu's 7.3.0-10-generic runs `Dynamic Preempt: lazy`. The gap is in the
CPU- and latency-bound steps (loading, Hayai's 114 small reads, the PaddleOCR-VL requests, detection), not in
GPU-heavy work (LaMa the same): not the GPU. During the cached run the kernel logged
`svm_range_restore_work [amdgpu] hogged CPU for >10000us 5 times`, which the CachyOS journal never shows.

**Not the preemption model either:** with `preempt=full` set at runtime (`/sys/kernel/debug/sched/preempt`)
the fast run took 129.6 s. **Memory:** the desktop holds 6.2 GB at the start of a run against 3.8 GB on
CachyOS (`final_check_sys/sys.csv`), the peak is 10.8 GB against 7.7 GB, swap is a 512 MB file (full), and
`auto_workers` starts 5 lettering processes instead of 6. A fast run reads 9.2 GB from the disk even right
after another one (the cache doesn't hold the working set: torch's ROCm libraries alone are 12 GB), but tasks
waited on I/O for only 5.2 s of its 127 s (PSI). CPU clocks are not lower (4.6 GHz median). That leaves about
13 s of the ~18 s spread over the CPU-bound steps without a single cause; CachyOS's own tuning (BORE
scheduler, x86-64-v3 builds) is the likely rest, not tested.

**Harmless:** importing torch prints `(null): No such file or directory` (a terminfo lookup in uv's Python).
The bench-only vertical CJK lettering points at Arch's font path (`/usr/share/fonts/noto-cjk/`; Ubuntu's is
`/usr/share/fonts/opentype/noto/`); English lettering uses only `bench/fonts/`. (That lettering was removed on
2026-11-12; `benchmarks/synth_bench.py` still reads its CJK test text's font from that path.)

## Desktop app (2026-11-09)

**Why:** the owner wants a native app first, before the web app. The desktop is KDE Plasma, so Qt 6.

**Decided (the owner):** the system's PyQt6 6.11 (already on this PC), not PySide6 in the venv: Breeze look
and KDE's own file dialogs, nothing to install. `gui.py` runs on the system's Python 3.14 and imports only the
standard-library parts of `cli.py`; the pipeline stays in the venv. Closing the window while a chapter runs asks,
then stops it (Resume continues it next time). A menu entry (`s-translator-gui --install-menu`). Private on by
default, as in the runner.

**How:** a front end over the command, nothing duplicated: one `cli.py` process per chapter from the app's list,
so job folders, resuming, reuse (Translate again), the GPU lock, pruning and `sys_log.sh` are the command's. The
progress comes from `status.json` with the command's own estimate (`cli.Pace`, split out of `ProgressLine`: the
progress line is byte-identical to before in 12 configurations, `out/gui/cli_regress.py`). Stop is SIGTERM, the
command's clean stop; the command runs under `setpriv --pdeathsig TERM`, so it stops too if the app dies.

**Checked:** `tests/gui_test.py` (no GPU, ~1 min, offscreen): the real `cli.py` drives `tests/fake_pipeline.py`
through adding by a drop, two chapters in a row, Stop and Resume, Translate again (the job reused), waiting for
the GPU lock, a page kept untranslated, a refused input, Apply, Stop and quit, and the list after a crash. Then
`samples/demo/full` through the app on the screen (`out/gui/real/`), fast then quality: 9 pages each, none kept
untranslated, no kernel messages.

| mode | pipeline | earlier today (the command) | peak power, junction |
|---|---|---|---|
| fast | 129.2 s | 128.9 s, 130.0 s | 273 W, 81 °C |
| quality | 262.0 s | 274.6 s | 284 W, 93 °C |

## Fixing a translation by hand (2026-11-09)

**What:** the owner can change a balloon's English in the desktop app's page viewer and have that page lettered
again without reading, erasing or translating anything (`edits.py`, `reletter.py`, the viewer's Edit text).
Decided by the owner: the fixes survive Translate again (the pipeline letters them over the new translation on
every block whose source text is unchanged); the script files stay the machine's translation, so a fix can be
taken back.

**Checked** (CPU only, a copy of the demo chapter's fast job):
- Lettering one page outside the pipeline at the page's own chapter size (from its layout) gives the same layout
  and the same pixels as the pipeline's (only JPEG compression differs); 1.6-1.8 s a page.
- `pipeline.py --resume --retranslate --script` (the job's own translation, so no DeepSeek) with the old and the
  new code and no fixes: every lettered page and the `.en.cbz` byte for byte the same.
- The same with one fix on page 1: only page 1 differs, the job's `translation.json` is the machine's, the fix
  stays in `edits.json`.
- In the app (`tests/edit_test.py`): a click picks the balloon, Letter again changes page 1 only (in the job and the
  `.en.cbz`), Back to the machine translation gives page 1 and the `.en.cbz` back byte for byte.

## Moved to Fedora 45 (2026-11-11)

**Setup:** same PC, Fedora 45 KDE Plasma (kernel 7.3.3-300.fc45, no amdgpu options on the command line, so GFXOFF
on; Resizable BAR still on, 16 GB). The system is on the NVMe; `/home` (the repo and the models) is on the same SATA
SSD as on Kubuntu. Swap is Fedora's 8 GB zram (Kubuntu: a 512 MB file). Missing after the move, and installed:
- `uv` (dnf) and `uv python install 3.12` (3.12.15): the venv came over unchanged and points at uv's Python.
- `python3-pyqt6` 6.11.0 (Qt 6.11.2) for the desktop app, on the system's Python 3.15.
- Fedora's ROCm 7.2 runtime for the HIP builds from Arch, which are unchanged: `rocm-hip` (`libamdhip64.so.7`),
  `hipblas` (`libhipblas.so.3`), `rocblas` (`librocblas.so.5`, with gfx1030 kernels). PyTorch brings its own ROCm 7.1.
- `openssl3-libs` for llama-server: Fedora 45 ships OpenSSL 4, as Ubuntu does.
- The link `~/s-translator` again (llama.cpp's RUNPATH).

`/dev/kfd` and the render node are open to every user, so no group is needed.

**Checked:** `tests/input_limits_test.py` and `tests/gui_test.py` pass. `samples/demo/full` (9 pages), fast then
quality (`out/fedora_check/`, a system log beside each run). No earlier job was left on disk (`bench/out` held only
`final/`), so there was no file-by-file diff; the counts match the Kubuntu and Arch runs:
- 141 crop files (114 crops, 27 JSON) and 114 Hayai reads; PaddleOCR-VL read 15 crops on llama-server.
- 21 regions over art: LaMa in fast mode. In quality mode FLUX on sd-server erased all 21, and one on
  `ja_color_vertical` failed the redraw check (`redrawn-text->lama`) and went to LaMa: the same single fallback
  as on Arch.
- 0 failed pages, nothing kept untranslated, no kernel messages in either run. The lettered pages look right
  (the Korean page, and `ja_color_vertical` with 17 FLUX regions).

**Measured:**

| | Fedora 45 | Kubuntu 26.10 | CachyOS (Arch) |
|---|---|---|---|
| fast | 136.5 s | 128.9 s, 130.0 s | 106.5-114.4 s |
| loading models (fast) | 22.2 s | 24.4 s | 12-17 s |
| LaMa, 21 regions | 17.9 s | 18.3 s | 17.3-18.1 s |
| quality | 260.1 s | 274.6 s (the app: 262.0 s) | 240.7 s |
| FLUX, 21 regions | 142.7 s | 141.5 s | 130.6 s |
| PaddleOCR-VL (fast / quality) | 8.0 / 5.1 s | 5.3-7.8 s | 3.9 s |
| peak power, junction (quality) | 284 W, 93 °C | 283 W, 93 °C | |

The fast run was the first GPU job since boot (models not in the page cache). The desktop held 5.8 GB at the
start of it and 4.3 GB at the start of the quality run (Kubuntu: 6.2 GB); `auto_workers` starts 6 lettering
processes, as on CachyOS (Kubuntu: 5). Peak VRAM 11.2 GB fast, 14.2 GB quality.

**Harmless, as on Kubuntu:** importing torch prints `(null): No such file or directory` (uv's Python).

## Independent of the distro (2026-11-11)

**Why:** three distros in three days (CachyOS, Kubuntu, Fedora), each needing its own packages. The owner wants the
project to need nothing from the distro. **Decided (the owner):** the desktop app takes PyQt6 from PyPI in the venv
(the Fusion style instead of Breeze); the server builds stay as they are (not rebuilt on an older base), so glibc
≥ 2.43 and OpenSSL 3 for llama-server still come from the distro.

**What changed:**
- `setup.sh` (repo root) sets everything up in the checkout and the home folder and checks it (`--check` only checks):
  - uv 0.13.7, pinned and sha256-checked, in `bench/.tools`;
  - uv's Python 3.12 (`UV_PYTHON_PREFERENCE=only-managed`);
  - `bench/.venv` as `bench/uv.lock` has it (`uv sync --frozen --inexact`);
  - the three OCR packages from `bench/models`, now from the real path instead of the `~/s-translator` link.
- `bench/pyproject.toml` + `uv.lock` replace `constraints.txt`. They lock the venv's 89 packages at the versions it
  had: package for package the same as `uv pip freeze`. Every package has hashes except torch, whose index publishes
  none. PyTorch's index is `explicit`, used only for torch, torchvision and triton-rocm: it also mirrors PyPI
  packages at other versions (importlib-metadata), which broke the resolution.
- **The GPU servers run on PyTorch's ROCm** (`rocm_env.py`), not the distro's.
  - torch/lib ships libamdhip64, hipblas, rocblas and everything they load (hsa-runtime, comgr, libdrm, libnuma,
    libgomp…), but under bare file names, so the loader can't find them by soname.
  - `rocm_env` puts three folders first on `LD_LIBRARY_PATH`: `.venv/rocm-lib`, holding links named by soname (read
    from the ELF headers, so no readelf), then torch/lib, then the binary's own folder.
  - `ROCBLAS_TENSILE_LIBPATH` points rocBLAS at torch's kernels.
  - The `~/s-translator` link that llama.cpp's RUNPATH used is no longer needed. Three bench scripts that
    hard-coded that path now find their own folder.
- **PyTorch's ROCm 7.1 → 7.2 (same torch 2.13.0, torchvision 0.28.0):** on torch's ROCm 7.1 runtime, both servers
  abort at start-up in flash attention: `GGML_ASSERT(max_blocks_per_sm > 0)`, fattn-common.cuh:1138. The occupancy
  query returns 0 for kernels built with ROCm 7.2.4. The pipeline went on as built to: Hayai read Korean and
  Chinese, LaMa erased instead of FLUX, 0 pages failed. The ROCm 7.2 build (HIP 7.2.53211) runs both servers.
- **Desktop app:** the launcher runs on the venv's Python with PyQt6 6.12.0 from PyPI.
  - On Plasma, pip's Qt picks up KDE's colours by itself (Breeze Dark: window `#202326`, as with the system Qt).
    The style is Fusion instead of Breeze.
  - `gui.py` sets `QT_QPA_PLATFORMTHEME=xdgdesktopportal` when Qt comes from PyPI, which gives KDE's own file
    dialogs through the portal.
  - `S_TRANSLATOR_GUI_PYTHON` still runs the app on a distro's PyQt6.

**Checked:**
- `setup.sh` into an empty venv (`UV_PROJECT_ENVIRONMENT=out/venv_fresh`, empty uv cache): 37 s on this connection.
  Its `uv pip freeze` is identical to the real venv's. On the real venv, before the 7.2 switch, it had nothing to
  change.
- Tests on the fresh venv and on the real one: `input_limits_test` and `gui_test` pass.
- `edit_test` fails at its fast→quality step (line 303: text typed for the fast job isn't dropped when the chapter
  goes to quality). HEAD's own code fails the same way, on the system's PyQt6 6.11 too, so this change didn't cause
  it. The steps before it pass. `find_job` now takes only private jobs: the checks expect numbered pages (p001…).
- The servers' ROCm libraries came from torch/lib in every run (`/proc/PID/maps`); only `libssl` came from the system.
- `samples/demo/full` on ROCm 7.2 from the venv (`out/distro_check72/`):
  - **Fast**, against `fedora_check/fast` (the distro's ROCm 7.2.2): masks, glyph masks, crops, every OCR reading
    (PaddleOCR-VL's 15 included) and the LaMa-erased pages are identical. Only ogkalu's box floats differ (< 0.0005,
    carried into `boxes.json`), as between Arch and Kubuntu. The same for the command's run (`cli.py`, the real venv).
  - **Quality:** FLUX erased 21 regions, with 1 redraw-check fallback to LaMa on `ja_color_vertical`, as before.
  - 0 pages failed and the kernel logged nothing in any run.

**Measured** (the first 7.2 run builds MIOpen's kernel cache for the new version; the second is warm):

| | ROCm 7.2 from the venv, warm | first 7.2 run | Fedora 45, the distro's ROCm |
|---|---|---|---|
| fast | 103.5 s (the command) | 136.9 s | 136.5 s |
| LaMa, 21 regions | 4.0 s | 22.1 s | 17.9 s |
| loading models (fast) | 11.1 s | | 22.2 s |
| quality | 256.7 s | 291.3 s | 260.1 s |
| FLUX, 21 regions | 144.5 s | 155.5 s | 142.7 s |
| glyph check after FLUX | 9.4 s | 12.4 s | 2.0 s |
| peak VRAM, GTT (quality) | 15.4 GB, 344 MB | 15.5 GB, 346 MB | 14.2 GB, 148 MB |
| peak power, junction (quality) | 284 W, 92 °C | 283 W, 90 °C | 284 W, 93 °C |

- LaMa is 4× faster on PyTorch's ROCm 7.2 build (same pixels).
- The glyph check after FLUX is 7 s slower over the chapter. It runs while sd-server is resident, and peak VRAM is
  1.2 GB higher on 7.2 (two brief moments over 15 GB, a little GTT): not explained yet.
- Fast loading was faster here because the model files were in the page cache.

**Harmless:** when a server aborts, ggml starts gdb for a backtrace, and gdb fails on torch's `libtinfo`, which is
first on the inherited `LD_LIBRARY_PATH` (`gdb: symbol lookup error ... _nc_tiparm`). The abort itself is reported
as before.

## Public release: models and GPU servers from a fresh clone (2026-11-12)

**Why:** a fresh clone couldn't run. `setup.sh` neither downloaded the models nor provided the GPU servers, and the
HIP builds couldn't be shipped: `GGML_NATIVE=ON` (`-march=native` for this i7-9700K), RUNPATH into the owner's home,
glibc ≥ 2.43 and OpenSSL 3. **Decided (the owner):** a prebuilt release of the servers, built in AMD's container, over
building on each user's machine (that needs a ROCm SDK from the distro).

**Models:** `models.json` lists every folder in `bench/models`: the Hugging Face repo and revision (or a URL, or a
git commit), each file with its size and SHA-256, a group and the licence. All 144 files on disk matched upstream
(LFS SHA-256 or git blob hash from the HF API; LaMa by its release MD5). `fetch_models.py` (standard library)
downloads through `<file>.part` with Range resume, checks every file's hash before it takes its place, and checks
the disk space first. Groups: `base` 3.6 GB, `quality` 8.8 GB, `offline` 8.0 GB (the three `setup.sh` fetches),
`osor` 10.1 GB, `bench` 11.7 GB. The only model the code still fetches at run time is the SigLIP2 config Hayai's
code asks the hub for (`google/siglip2-base-patch16-naflex`, 33 MB into `~/.cache/huggingface`).

**Servers:** `build_servers.sh` builds llama.cpp d812350 and stable-diffusion.cpp f5df5f8 (the same commits as the
first HIP builds) in `rocm/dev-ubuntu-22.04:7.2.4-complete` (pinned by digest; ROCm 7.2.4 as before), CMake and Ninja
from PyPI pinned by hash. Flags as before plus `GGML_NATIVE=OFF` (x86-64-v3: AVX2, FMA, F16C, BMI2),
`LLAMA_OPENSSL=OFF`, no web UIs, RUNPATH `$ORIGIN`; targets gfx1030, gfx1100–1102, gfx1150–1151, gfx1200–1201 (the
consumer GPUs torch's ROCm 7.2 has rocBLAS kernels for). One target: 8 min, 24 MB packed; all eight: 39 min more,
56 MB packed (`s-translator-servers-1.tar.xz`). The binaries need glibc 2.34 and no OpenSSL; their ROCm libraries
come from torch (`/proc/PID/maps`). The tarball carries the licences of everything compiled in (llama.cpp's
vendored code; stable-diffusion.cpp's ggml, libwebp, libwebm, oniguruma, utf8proc, darts, json, httplib).
`setup.sh` installs the release into `bench/.tools/servers` and reinstalls whenever `SERVERS_SHA256` changes.

**Checked:**
- A fresh clone (`out/fresh`, the working tree copied over), `./setup.sh`: uv, the venv, 20.5 GB of models, the
  servers (from the local tarball, `SERVERS_TARBALL`), all checks ok in about 5 min (with the server build running
  beside it). A download stopped with Ctrl-C resumed from its `.part`; `--check --verify` re-hashed everything; all
  144 URLs answer at their revision with the recorded size (HEAD requests, the `osor` and `bench` groups included).
- The downloader against a local server that cuts the body short, ignores Range or sends a corrupt body: a dropped
  connection resumes (at first it didn't: urllib ends a cut body without an error, which counted as a bad
  checksum and threw the `.part` away), a server without Range starts over, one corrupt body is fetched again, two
  in a row fail, and 7 errors in a row without progress give up.
- Fast mode on `samples/demo/full` from that clone (release servers, fresh models) against `out/distro_check72/fast`
  (the old builds, yesterday): detection, glyph masks, boxes, every OCR reading (PaddleOCR-VL's 15 included), the
  erased pages and the erase logs identical on all 9 pages (`cmp_jobs.py`); only the lettering differs (DeepSeek's
  wording). 115 s.
- Old builds vs the release, same process otherwise (`out/servers/gpu_check.py`): PaddleOCR-VL on the 15 Korean and
  Chinese crops identical (2.6 / 2.5 s); FLUX on 3 over-art regions of `ja_color_vertical` **bit-identical**, 5.1 and
  4.1 s per region warm with both, the first 24.0 / 21.8 s with the server's start.
- Peaks 283 W, junction 87 °C, VRAM 11.5 GB; nothing in the kernel log (`out/servers/check/sys*`).
- `input_limits_test` and `gui_test` pass.

**To publish:** the GitHub release `servers-1` with `bench/out/servers/s-translator-servers-1.tar.xz` (setup.sh's
URL). The release-1 binaries were built on top of the one-target test build's folder (same flags, only the GPU
targets changed); `build_servers.sh --clean` builds from an empty folder. A new release: raise `VERSION` there and
`SERVERS_VERSION` in setup.sh, and put the new `SERVERS_SHA256` in setup.sh. The first builds (`models/_src_*/build-hip`) stay for A/Bs (`LLAMA_SERVER`, `SD_SERVER`).

## Speed: Hayai reads a page's crops together (2026-11-12)

**Why:** Hayai reads every crop (its script picks the language) and was the largest model cost: 98 s of the
50-page set, one crop per call. Its model takes several crops in one call. The question was whether the readings
stay the same. Scripts: `benchmarks/hayai_batch_bench.py`; logs in `out/route/hayai/`.

**Measured** on the 165 crops of the 17 test pages (9 demo, 8 Pepper&Carrot; 1 to 27 crops per page). Times in
float32; the PC was in use during these runs, and they vary by about 10% from run to run:

| crops per call | seconds | VRAM | readings changed, float32 | readings changed, fp16 (the model's default) |
|---|---|---|---|---|
| 1 (as before) | 26.3 | 0.8 GB | | |
| 2, within a page | 16.3 | 0.9 GB | 0 | 1 |
| 4 | 10.6 | 1.0 GB | 0 | 1 |
| 8 | 8.4 | 1.2 GB | 0 | 1 |
| 16 | 6.6 | 1.5 GB | 0 | 2 |
| the whole page (no page has 32) | 6.0 | 1.9 GB | 0 | 2 |
| 32, whatever the page | 4.2 | 2.3 GB | 0 | 2 |
| 64, whatever the page | 3.8 | 3.7 GB | 0 | 1 |
| the 32 largest crops in one call | | 2.4 GB | 0 | 0 |

- **In fp16 a reading depends on the crops that share its call:** up to 2 of 165 change (a garbled reading of
  small handwriting changes its tail; a copyright line reads "Recreted" alone and "Reserved" in a batch), and
  which ones depends on the grouping.
- **In float32 it doesn't:** the readings are the same in every grouping, full calls of 32 and 64 included, and the
  same as fp16's one crop per call (0 of 165 differ). `model._engines` confirms the float32 engine is the one
  running.
- **Float32 is about as fast:** one crop per call 23.6 to 26.3 s over three runs, against 26.2 to 27.7 s in fp16.
  The time goes to the per-token steps, not to the arithmetic.
- One crop per call read the same twice in both precisions.

**Change:** Hayai runs in float32 and has `.batch` (`ocr_engines.eng_hayai`); `ocr_route.reader` reads the crops
a page still needs 32 per call with an engine that has `.batch` (the cache is written after each call; a cached
reading still never asks for the engine; two crops of one box are read once, from the first); `pipeline.Timed.batch` times the call and counts every crop, so
`timing.json` still says "114 calls". The erase step's own Hayai readings (regions no crop covers) stay one per
call. `STEP_REVS` is unchanged: no output changed on any test page.

**Checked:**
- **Fast mode, all 17 pages, against the jobs made before the change:** detection, masks, boxes, every cached
  reading of every engine (325), the routed OCR, the erased pages and their regions are identical; only the
  lettering differs, from DeepSeek's wording. Three runs of the new code gave the same readings each time.
- **Quality mode** (the 4 Chinese pages, where PaddleOCR-VL reads after PyTorch is done): the same readings as the
  fast job.
- **Back to back** (the 9 demo pages, fast mode; the last commit's code from a temporary worktree against the new,
  alternating, twice each, while the owner used the PC): 97.0 and 93.6 s against 76.9 and 78.3 s, **19% less**;
  Hayai 20.6 s -> 5.0 s for 114 crops (4.1x). PyTorch's VRAM peak per page 6.98 -> 7.09 GB.
- On the 50-page set that would be about 70 s off 446 s (an estimate from Hayai's 98 s there; not run).
- **Not covered by the test pages:** the erase step's own Hayai readings, now in float32 too: no test page has a
  region without a crop. Only the benchmark's one-crop-per-call comparison stands for them.
- **Not done:** calls across pages. 32 crops per call whatever their page took 4.2 s against 6.0 s page by page
  (the test pages average 10 crops), but fast mode hands each page to DeepSeek as soon as it is read.
- Tests: `tests/ocr_batch_test.py` (no GPU, stand-in engines) and the others pass.
- Sensors (eight runs): peak 285 W, junction 93 °C, VRAM 12.7 GB; the kernel log has two lines, neither about the
  GPU (a Bluetooth headset connecting, and perf lowering its sample rate).

## Speed: CPT-flex reads Japanese crops in batches (2026-12-15)

**Why:** CPT-flex already accepts a list of images, but the app exposed only its single-image callable. Japanese crops
therefore ran one encoder and decoder batch per crop even though `ocr_route.reader` batches every engine that exposes
`.batch`. The change is in `ocr_engines.eng_cpt_flex`; the existing page limit of 32 stays unchanged.

**Measured** on 20 existing routed pages, 168 crops from the 9-page demo job and the 13-page Japanese Pepper&Carrot
fixture. Only crops routed through the Japanese path were counted, matching production. The same CPT-flex model and
float settings ran in every row on the RX 6800 XT with ROCm:

| CPT-flex calls | seconds | ms/crop | speed-up | peak VRAM | readings changed |
|---|---:|---:|---:|---:|---:|
| one crop at a time | 6.74 | 40.1 | 1.00× | 0.35 GB | — |
| page-sized batches, up to 32 | 1.89 | 11.3 | 3.57× | 0.54 GB | 0/168 |

The page-batch result was byte-for-byte identical to the one-crop baseline in three repeated runs. A deliberately
smaller four-crop grouping changed one English crop that production routes to Hayai, and no routed Japanese crop changed.
The production route keeps page-sized batches and does not introduce a new smaller batch setting. The existing hand-checked CPT-flex quality result remains 41/46
exact, 1.17% CER. The benchmark is reproducible with `benchmarks/cpt_batch_bench.py`, and the model-free wrapper and
reader checks are in `tests/ocr_batch_test.py`.

## Quality mode: can FLUX cost less? (2026-11-12)

**Why:** FLUX is most of quality mode: 2088 s of the 2628 s on the owner's 107-page chapter (333 regions, 6.3 s
each). Four ways to spend less on it were measured. **None is taken: FLUX stays at 4 steps and 768 px.** Scripts:
`benchmarks/flux_steps_bench.py` (and `synth_bench.py`, which now takes `BENCH_OUT` for the detection and finds
Fedora's Noto Sans CJK); sheets and sensor logs in `out/route/`.

**1. LaMa where it is as good as FLUX (the "middle setting" below): no.**
- The 17 test pages (9 demo, 8 Pepper&Carrot) have text over artwork on 5 pages only: 23 FLUX calls, 18 of them
  on `ja_color_vertical`. Flat and gradient backgrounds never reach the art eraser: the fills take them first.
- By eye on the demo set's 19 regions, LaMa against FLUX: 10 ties (plain and glow bubbles), 5 clear LaMa failures
  (cherry blossoms blurred, clothing lines behind a glow smeared, わあ! left as a ghost, the armband, the hair),
  4 slight ones.
- No measure of the known background inside the erase mask (the 16 px around the letters) separates them:
  its deviation from a blur (p90) is 3.0 for the blossoms LaMa blurs and 0.8–7.4 for the bubbles it erases well;
  LaMa's own error on those pixels is 5.9 for the blossoms and 2.1–7.7 for the ties. Only the hair and the
  armband stand out (87–93), and only 3 of 19 regions are plainly flat.
- 21 regions are too few to set a threshold that quality mode could trust.

**2. A smaller picture: no.** Every crop is scaled to 768 px on its longest side; sampling is about 80% of a warm
call and follows the pixel count. The 27-case benchmark (text rendered over real art, scored against the true
background; LaMa 0.296 and FLUX 0.183 as on 2026-11-06; s/case without the first call):

| FLUX setting | LPIPS all | detailed | smoother | PSNR | s/case | cases worse / better by > 0.02 |
|---|---|---|---|---|---|---|
| **768 px, 4 steps (as it is)** | 0.1831 | 0.1953 | 0.1701 | 17.17 | 6.58 | |
| 768 px, 3 steps | 0.1816 | 0.1938 | 0.1684 | 17.31 | 5.29 | 0 / 0 |
| 768 px, 2 steps | 0.1841 | 0.1999 | 0.1671 | 17.37 | 4.01 | 5 / 3 |
| 640 px, 4 steps | 0.1952 | 0.2105 | 0.1787 | 17.06 | 4.54 | 12 / 2 |
| 512 px, 4 steps | 0.2275 | 0.2458 | 0.2077 | 16.35 | 3.01 | 19 / 1 |
| the crop's own size (472–768 px) | 0.2052 | 0.2340 | 0.1742 | 16.80 | 3.97 | 13 / 2 |
| reference image at 512 px | 0.1993 | 0.2133 | 0.1841 | 16.76 | 6.65 | 10 / 0 |
| reference image at 384 px | 0.2122 | 0.2272 | 0.1961 | 16.54 | 6.59 | 14 / 0 |
| no reference image | 0.5776 | 0.6022 | 0.5512 | 10.72 | 3.67 | 27 / 0 |

Scaling small crops up to 768 px is what gives FLUX its detail: at their own size the crops under 768 px score
0.193 against 0.167.

**3. A smaller reference image: no.** The server scales it back to the picture's size: no time saved, and the
blurred reference costs quality. Without it FLUX has nothing to go by (0.58). Flash attention is already on
(`auto` picks it on ROCm), the weights load once and the prompt's conditioning is cached.

**4. Fewer steps: 20% less time with 3, but not clean on real pages.**
- **On the benchmark 3 steps score as 4 do** on every case (the largest change is +0.014; badly wrong pixels
  against the true background 133,044 against 137,853) and take 20% less (6.58 → 5.29 s).
- **2 steps lose fine texture:** at 2× zoom the erased starfield has fewer stars and the face under the text
  comes back emptier (`out/route/steps_zoom.jpg`), and 5 cases score worse by more than 0.02.
- **Real pages** (the erase stage on the 5 pages with text over artwork, 23 FLUX calls; the server's own time per
  warm call): 5.70 s with 4 steps, 4.48 s with 3 (−21%), 3.34 s with 2. The pipeline's quality job says the same:
  4.52 s per warm call with 3 steps against 5.62 and 5.65 s on 2026-11-11.
- **22 of the 23 regions are the same by eye with 3 steps; one is not.** On `ja_color_vertical` the erase mask
  covers a dot of the purple "!!!" drawn beside the text. FLUX redraws the dot whole with 4 steps (three runs)
  and smears it with 3 (both runs), and half erases it with 2 (`out/route/real_zoom9b.jpg`). The benchmark can't
  show this: its crops have no small drawing inside the mask. Elsewhere the step counts only invent different
  detail of the same quality (the ear and hatching under the hair, the petals).
- The redraw check fell back to LaMa once with 4 steps (ワ) and not with 3.

**Decision:** 4 steps stay the default. 3 steps would take about 9% off the demo job (20 warm calls, 22 s of 260) and an
estimated 16% off the 107-page chapter (333 regions at 1.26 s less: about 37 minutes instead of 43.8, not run),
for a defect that shows on 1 real region in 23. A first reading of these runs had it at 28% and "the same by
eye": the 4-step time then included the server's start (18.7 s on the first call), and the dot only shows at 2×.
`flux_steps_bench.py real` now makes a warm-up call before it times anything.

**As an option (the owner, 2026-11-12):** `--flux-steps 3` in `pipeline.py` and the `s-translator` command (with
`-q` only), "Quicker: FLUX in 3 steps" in the desktop app (enabled in Quality), `"flux_steps": 3` in the runner's
settings, `FLUX_STEPS=3` for `erase.py` on its own.
- The steps are in `IMAGE_OPTS`: a job is never resumed with the other step count (exit 3), and a job from before
  the option counts as a 4-step job. `STEP_REVS` is unchanged: with the default nothing is erased differently.
- The command and the app keep a 3-step job in its own folder (`…-quality3`, `cli.job_mode`), like fast and
  quality: trying the setting never deletes the 4-step job or the fixes made by hand in it.
- Tests: `tests/flux_steps_test.py` (no GPU job) and the settings checks in `tests/gui_test.py`.
- **Checked** on two demo pages with text over artwork (3 FLUX calls; `out/route/opt/`): the command with
  `-q --flux-steps 3` ran FLUX in 3 steps in `…-quality3`, with `-q` alone in 4 steps in `…-quality`, and with
  3 steps again it reused the 3-step job (0.1 min); the runner with `"flux_steps": 3` ran 3 steps and says so in
  its report; `job.json` and `timing.json` record the steps. Fast mode's erased pages and regions are identical
  to the ones from before the change. The five tests and ruff F pass.

**Sensors** (all five runs): peak 286 W, junction 97 °C, VRAM 14.5 GB, GTT under 140 MB, nothing in the kernel log.

## Fifth hard hang: on ROCm, with the PC in use (2026-11-13)

**What happened:** the PC stopped at 00:16:21 and was started again at 00:17:39. Nothing was shut down: the
journal was left unclean, the EFI partition "not properly unmounted". It is the first hang since everything
moved to ROCm, and the first with none of our programs on Vulkan.

**What was running** (`out/hang5_2026-11-13/`: the sensor log, the job's status and console):
- A fast-mode job of the 9 demo pages, 47 s in: 4 pages read, erased and translated; the fifth,
  `ja_color_vertical` (2297x3123, 22 crops, 18 regions over artwork), had just been read and LaMa had started on
  it. **Only PyTorch on ROCm was on the GPU:** this job had started neither llama-server (PaddleOCR-VL) nor
  sd-server.
- The same LaMa code had erased that page a minute earlier, and the same job had run six times that evening.
- Before it, about three hours of GPU jobs since 21:30 (FLUX and Hayai benchmarks, pipeline jobs) without trouble.
- **The owner was using the PC**, which no earlier hang report mentions. Other programs held more of the GPU
  than earlier in the evening: GTT 280-316 MB against 80-140 MB in the runs up to 23:30.

**The last seconds** (one sample per second, synced):

| | 00:16:14 | 00:16:15-19 | 00:16:20 (the last sample) |
|---|---|---|---|
| GPU power | 184 W | 96-133 W | 248 W |
| GPU busy | 95% | 36-53% | 99% |
| junction | 77 C | 66-69 C | 87 C |
| VRAM | 10.25 GB | 5.26-5.28 GB | 5.42 GB |
| RAM used | 8.9 GB | 9.1-9.2 GB | 9.3 GB |

- The 20 s before had the bursts the pipeline always makes: VRAM between 5.2 and 10.2 GB as the big page was read
  and PyTorch's cache went back to the card after each step, power between 100 and 280 W.
- Nothing was over a limit: junction 87 C at most in this run (97 C in the FLUX runs earlier), VRAM 10.25 of 16 GB,
  RAM 9.4 of 16 GB, CPU 83 C.
- **The kernel logged nothing:** the last kernel line of that boot is from 00:02 (perf lowering its sample rate),
  no line from amdgpu in the whole boot, nothing in pstore. The earlier hangs sometimes left `device lost from
  bus`; this one left no trace at all.

**What it means:**
- "On ROCm the hard hangs are gone" ("All on ROCm") no longer holds as it stands: one hang in roughly 20 GPU jobs
  that evening, with only ROCm compute of ours on the card.
- **Not known:** whether another program's use of the GPU beside ROCm compute is the trigger (the desktop, a
  video, a game: what the owner was running is not recorded here), or whether it is the same fault as before,
  only rarer on ROCm. One event can't tell.
- Until that is known: run GPU jobs when the PC is otherwise idle where possible, keep `sys_log.sh` beside every
  one, and note in the log what else was using the GPU.

## LaMa saw the text it was erasing (2026-11-13)

**Symptom:** in fast mode the yellow balloon "わあ!" on `ja_color_vertical` came out with the letters still there
as a ghost (`out/route/ghost/before_after_0.jpg`). "LaMa left ghosts on 2" was already noted on 2026-11-06.

**Cause:** `erase.Lama` pads each crop up to a multiple of 256 px by mirroring it, so AMD's kernel cache sees few
shapes. The mask was padded with zeros. A mirror image of the masked text therefore stood unmasked in the padding,
beside the hole.
- The model itself hides what is under the mask (`image * (1 - mask)` in its TorchScript), so it could not see
  the letters, only their mirror image. How it turns that into a ghost in place was not examined (its Fourier
  convolutions span the whole picture); that it does is measured.
- **Shown by:** replacing the pixels under the mask with noise. That changed the fill in 14 of the 18 LaMa calls
  on that page (by up to 252 levels), exactly the 14 where a masked pixel lies in the mirrored strip. The pads
  are up to 255 px and the crop's margin around the text is 128 px, so most crops are affected.

**Fix:** the mask is mirrored like the picture (`erase.Lama.__call__`). After it, noise under the mask changes
none of the 18 fills, nor any of the 5 on the other test pages (all 5 had mirrored text too: 19 of the 23 LaMa
calls on the test pages were affected). FLUX and OSOR resize the crop instead of padding it and were never affected; FLUX's
fallback to LaMa (the redraw check) is fixed with it.

**Results:**
- **`ja_color_vertical`, 18 fills:** the わあ! ghost is gone (a clean yellow fill); 3 more change visibly (a glow
  balloon, a yellow balloon and the blossom caption: mean change 3 to 6 levels), 10 by under 2 levels, 4 not at
  all (not mirrored).
- **The other 4 pages with text over artwork:** the armband on `koharu_det_1` loses its dark smear; the hair
  (`mt_example_original`) is as smeared as before, and the two Pepper&Carrot signs change by at most 11 levels
  (`out/route/ghost/other_pages.jpg`).
- **The scored benchmark doesn't move:** LPIPS 0.2960 -> 0.2960, PSNR 14.76 -> 14.77 dB. 20 of its 27 cases are
  bit-identical, because their text sits 128 px from every edge of windows that need little padding; the other 7
  move by at most 0.007. So the benchmark figures of 2026-11-06 and 2026-11-12 stand. The LaMa-against-FLUX
  judgements by eye on real pages were made with the leak: the わあ! ghost was one of LaMa's 5 clear failures
  among 19 regions on 2026-11-12, and the armband another.
- **Regression** (fast mode, all 17 test pages, against the jobs of 2026-11-12): detection, boxes, OCR and the
  erase logs are identical; the erased page differs only on the 5 pages with LaMa regions, and there only inside
  LaMa's regions (0 pixels outside). Two jobs made after the fix have identical erased pages (9 of 9), and LaMa on
  the CPU gives the GPU's fill to within 1 level.

**With it:** `STEP_REVS["erase"]` is 4, so a job made before erases again when it is resumed or translated again.
`tests/lama_leak_test.py` (on the CPU, ~15 s) checks that the fill doesn't depend on what is under the mask, and
that it would with a zero-padded mask. `tests/edit_test.py` now takes only a job made with the current step
revisions: with an older one the pipeline erased again on the GPU in the middle of a test that says it uses none,
and the test failed on the pages that changed.

**Runs:** the first run of the fast-mode jobs was the one cut short by the fifth hang; the second went through
(the GPU idle at 0.9 GB before it; peak 278 W, junction 78 C, VRAM 11.0 GB, nothing in the kernel log).

## A look at every finished page: a mouth lettered "ROB", a name tag left empty (2026-11-13)

**What:** the finished pages of all 17 test pages (fast mode, after the LaMa fix), each beside its original and,
for Pepper&Carrot, the official English (`out/route/qa/NN_<page>.jpg`). The ghost in the yellow balloon had been
found the same way.

**Found:**

| | page | what | |
|---|---|---|---|
| 1 | `koharu_det_1` | a drawn mouth was boxed as text, read as ロ, erased and lettered "ROB" on the face | fixed below |
| 2 | `koharu_det_1` | the name tag ホシノ was erased and left empty | fixed below |
| 3 | `pc_e06p03` | the English of a soft-edged white balloon runs past both its sides: the balloon was not recognised, so the text was set as free text at the chapter's size | fixed in the next section |
| 4 | `koharu_det_1` | the five name tags are lettered larger than the tag, with an outline over its border (text on a card is set as free text) | open |
| 5 | `pc_e06p01`, `p03` | one city is "Kemo" on one page and "Kokomona" on two others | fixed in "Names within a chapter" |
| 6 | `pc_e31p02` | shortening turned a spell's name into "Gravitatio... something!" | fixed in "Names within a chapter" |
| 7 | `ja_aisazu_003` | a dense handwritten note became three lines of guesswork, with a stray す left on the page | open (the known weak spot: small handwriting) |
| 8 | several | a lone ア left untranslated; "TEACHER" tiny on its card; "Committe—" for a crop that holds half the word | small |

**1. A crop with nothing to read is not text** (`ocr_route.route_page`).
- Hayai read nothing at all in the mouth's crop. The page's engine then decides, and CPT-flex always answers: ロ.
- **Rule:** Hayai read nothing and the text for the translator is one character at most -> the crop is marked
  `not_text`. `group.py` leaves it out and `erase.py` doesn't erase it, as with a crop listed in `skip.json`
  (`ocr_route.not_text_crops`).
- **On the 165 test crops** Hayai read no letter in 6: four are dots or "!!!" and one is ワ read as "7" (all
  non-empty, all still translated); only the mouth is empty. A real single character that Hayai can't read would
  now stay as drawn instead of being translated.

**2. A group of kept and erased text still gets its English** (`translate.translate_page`, `letter.load_blocks`).
- The grouping had joined the tag with the sound effect スヤァ… beside it. The eraser kept the sound effect and
  erased the tag; the translator then skipped the whole block because one member was kept.
- **Now** the kept members go into a skipped block of their own and the rest is translated; the letterer sets the
  English where the erased crops were, not across both (it had the group's whole box).
- On the 17 pages this is the only such group.

**Checked:**
- `tests/not_text_test.py` (no GPU: stand-in engines, grouping and translator), 9 checks.
- **Fast mode, the 9 demo pages, against the job made before:** only `koharu_det_1` differs: the flag on one crop,
  the mouth's region gone from the erase log, 2994 pixels of the erased page (the mouth, back). The tag reads
  "HOSHINO"; no "ROB".
- **The letterer's change alone** (the same job lettered again on the CPU, before and after): 8 pages identical,
  on the ninth only the tag's area.
- "HOSHINO" is set like the other four tags: too large for the tag (item 4 above).

**With it:** `STEP_REVS["read"]` is 2, so a job made before is read and erased again when resumed or translated
again.

## A balloon with a soft edge (2026-11-13)

**Symptom** (`pc_e06p03`, item 3 above): "AS MAYOR OF KOKOMONA, I HEREBY / DECLARE THE POTION CONTEST OPEN!" in two
lines wider than its balloon, with a white outline, while the balloons below it were set normally.

**Cause** (`letter.traced_balloon`): the balloon is a white cloud on a pale sky, with no outline. Koharu found no
balloon mask; ogkalu found its box. Inside that box the tracing floods the area the Canny edges leave open, and
with no edge to stop at it took the sky too: 98% of the box, brightness spread 18.9. Above 18 the shape is
rejected as artwork (by 0.9 here), and the block became free text, set at the chapter's size in the source
text's box.

**Fix:** when the edge-bounded shape is rejected as artwork and the second detector gave a box, the balloon is
traced by colour instead: the area of the erased text's own colour around the text, inside that box. On this
balloon the shape is the same for any tolerance from 8 to 30 (198.6k to 199.3k px; 16 is used). It must still
have a balloon's size and enclose the text, as before. Without a box from the second detector nothing changes:
white leaks through the gutters to the whole page.

**Result** (the three test chapters lettered again on the CPU from their own translations, with one size per
chapter as the pipeline does it, before and after):
- `pc_e06p03`: the block is a traced balloon, four lines at 51 px inside it, no outline, no letter over line art
  (`out/route/qa/soft_balloon_chapter.jpg`). The page's other blocks are unchanged.
- `ja_color_vertical`: one glow balloon's text moves by a few pixels (the traced shape now completes the
  detector's mask there); same lines, same size.
- The other 15 pages are byte for byte the same, and the three chapters keep their sizes (23.5 to 47.0 on the
  mixed demo set, 45.3, 48.5). Of the 26 blocks set as free text on the 17 pages, this is the only one that
  becomes a balloon.
- Page by page (each page at its own size) the same two pages change and no other.

**Tests:** `tests/soft_balloon_test.py` letters a synthetic page (a white cloud fading into a pale background,
no GPU, no model): a traced balloon with every letter inside the white; with the letterer of before it is free
text. `tests/edit_test.py` now letters its copy of the job again before it compares anything (10 s, no GPU: only
the lettering lanes run): its job had been lettered by the older letterer, and the test failed on the page that
changed.

## Edit text: the outline follows the English (2026-11-13)

**Reported by the owner:** in Edit text the outline doesn't fit the text. It was drawn around the source text's
box (the union of the block's crops), and the English is set in the balloon, not in that box: a tall column of
Japanese against wide English lines.

**Change:** the letterer records where it set each block's English (`text_box` in `<stem>.layout.json`: the
letters' bounding box with their outline's width, in page pixels, after any slant). `reletter.py balloons`
passes it on, and the page viewer outlines it, scrolls to it and takes clicks on it; a click in the middle of a
balloon the English doesn't fill still picks it (the source text's box, as before).
- A balloon whose original text was put back has no `text_box` and keeps the source text's box, which is where
  its text is.
- **A page lettered before this change** has none either and shows the old outline until it is lettered again
  (Letter again, a resume, Translate again).

**Checked:** `tests/edit_test.py` now asserts that every lettered balloon has a text box and that the picked
balloon's letters lie inside its outline (over 98% of them; the source text's box held fewer). The lettered
pages themselves don't change: only the layout file gains the key. `out/gui/edit-1-picked.png` shows it.

## Names within a chapter (2026-11-13)

**Symptom** (items 5 and 6 of the look at every page): the city 科魔那 is "Kemo" on `pc_e06p01` and "Kokomona" on
p03 and p04; the shortening step turned a spell's name into "Gravitatio... something!".

**Cause:** a page is translated with the previous page's English only. Page 2 doesn't mention the city, so page 3
spells it afresh. In nine translations of the chapter with the code as it was (four earlier jobs, five made now)
it was never one spelling: page 1 gave Kemo or Koma, page 3 Komena, Komona, Comona or Kokomona, and page 4
followed page 3.

**Fix** (`translate.py`, DeepSeek):
- A page's reply also lists the names it used, `{source name: English}`. Kept are the ones that are on the page:
  the source name in the text that was sent, its English in a balloon (`used_names`). They go into the page's
  script entry (`names`).
- A later page gets, with the owner's `--names` list (which wins), the earlier names found in its own text. A name
  keeps the English it got first (`remember`). On resume the list is rebuilt from the pages already translated.
- **Only the names in the page's text are sent.** Sent whole, the list coloured other names: among the nine demo
  pages (unrelated, three languages) the Chinese page came after Japanese ones, and its 天羽山 became "Tenba
  Mountain", "Ten'u Mountain" or "Ten'usanyama" in 5 runs of 5 ("Tianyu Mountain" in all 5 old runs, and in all
  5 with the rule).
- The shortening step (`shorten_page`) is told the names in the line; a shorter line that lost one is not taken,
  and a line that is nothing but a name is not asked to get shorter.

**Result** (translation only, on the crops of finished jobs; `out/names/ab.py`, `sh.py`, `spell.py`):

| | before | after |
|---|---|---|
| the city, one spelling in the chapter | 0 of 5 runs (0 of 9 with the earlier jobs) | 11 of 11 |
| ...through `pipeline.py --retranslate`, twice whole and twice killed after page 2 and resumed | | 4 of 4 |
| the spell's balloon, made tight, the spell among the page's names | cut in 6 of 6 ("Gravitatio!" 5 times, "Gravity Shield!" once) | whole in 6 of 6 |
| the 15 lines the demo and colour chapters shorten, 3 runs: lines that lost a name | 1 ("As expected of Shiroko!" -> "As expected!") | 0 |

- **The name is the same, not right.** Page 1 mostly clips it (Kemo, Koma or Kema in 14 of the 16 runs, Komena
  and Komona once each; probably 那 of 科魔那城市 read as "that"), and the chapter keeps what page 1 gave. The
  official English is Komona. A name is put right with `--names`.
- **Resume, shown directly:** a job killed after page 2, "Zzyzx" written into page 1's names in its script,
  resumed: pages 3 and 4 say "mayor of Zzyzx" and "from Zzyzx itself".
- **A name that is also a word** (three made-up pages, 3 runs each, the name given in `name_list`): 王 "Wang"
  beside 国王 and 王子 gave "the King" and "Your Highness"; めい "Mei" beside ためいき gave "sighing"; 小辣椒 "Pepper"
  beside the chillies in a dish gave "pepper" or "chili peppers". The name was used where it was the name, 9 of 9.
- **The spell** was kept by the check, not by the instruction: told to keep it, the model still answered
  "Gravitatio!" 6 times of 6. A line that is nothing but a name is no longer sent (2 runs: no request, the line
  whole).
- **Everything else:** the nine demo pages, 5 old and 5 new runs: 87 of 97 balloons have a wording that both an
  old and a new run gave; the other ten were read one by one and differ as two runs of the same code do.
- **Cost:** the reply is about 16% longer (1293 -> 1499 completion tokens for the nine pages) and translating
  takes 0.1 s more per page. Two sets of three runs each way, alternated: 14.8, 14.7, 14.6 s before and 15.6,
  15.6, 15.8 s after; then 13.7, 14.3, 14.1 s and 15.4, 14.4, 15.1 s. In a job the translation lane waits for
  the GPU (busy 14 s of the demo job's 83 s, from its `timing.json`), so only the last page's 0.1 s can reach
  the job's time. A whole job was not timed.

**Not covered:** A name the reply doesn't list is neither passed on nor kept by the shortening: the spell was
listed in 4 of 7 translations of its page (in the other three the English was "Gravitatio... Schieldus!" or
"Gravitatio... Schildus!" and the list empty). Hy-MT2 (offline) returns no names. A name the OCR reads differently on another page is not
matched. A name fixed by hand (Edit text) does not enter the list. A job from before has no lists: resumed, its
list starts at the first page translated now.

**Test:** `tests/names_test.py` (no GPU, no network: DeepSeek and the grouping are stand-ins), 18 checks.

## A subtitle strip under a dark picture: "No English fitted this balloon" (2026-11-13)

**Symptom** (the owner, page 62 of a 258-page chapter of theirs; examined by numbers only, the pages were not
looked at): the desktop app says "No English fitted this balloon, so its original text was put back", for a line
no longer than the others. Every page of the chapter is a picture with a black strip under it that holds one line
of text.

**Cause** (`letter.caption_box`): text in a flat, non-paper colour gets that whole same-coloured area as its region
("Captions in a caption box"). The strip's black ran on into the dark parts of the picture above it.
- The margin was taken from the whole shape: 49 px on page 62, for a strip 64 px high. In the text's own rows
  993 px of the region were left (the text's box is 13,624 px).
- The lines are centred on the region's middle, which was up in the picture: row 588, where the region has no
  pixel at all. No size fits there, so the original text was put back.
- The same leak on five more pages put the English up in the picture instead (top of the text 38 to 112 px above
  the strip, two of them at 10 and 15 px), and on many others it only pushed the line down in the strip.

**Fix:** the caption area is the rectangle of that colour around the text: as wide as the colour runs beside the
text, then up and down while a row is still all that colour (97%).
- A break narrower than a character and a half is not the band's end. On the 240 subtitle lines the breaks of the
  strip in the text's rows were 1-2 px wide (17, a thin line), about 25 px (2, a patch the eraser left) or over
  200 px (10, a real end).
- The whole rectangle is the region: a stray pixel in it no longer splits a line's space.
- The rectangle must be twice the text's box (the whole shape had to be three times: a long line never got the
  strip, and stayed on one small line).
- As before, a colour that floods more than a quarter of the page gives no caption area: where the picture's
  lower edge was black too, the rectangle ran up into it.

**Result, the owner's chapter** (273 blocks, 240 of them subtitle lines; lettered again in memory from the job's
own translation at the chapter's size, nothing written to the job; `out/nofit/chapter.py`):

| | before | after |
|---|---|---|
| original text put back | 1 | 0 |
| subtitle lines set up in the picture | 5 | 0 |
| subtitle lines at 24 px or more (the chapter's size) | 188 | 227 |
| blocks flagged tight | 11 | 7 |
| subtitle lines centred more than 100 px from where the source text was | 30 | 8 |

- No subtitle line is smaller than before. 92 blocks are exactly as before; of the other subtitle lines 207 of
  239 moved by 6 px or less up or down, and the five that moved more than 20 px are the five that were in the
  picture.
- The chapter's size is unchanged (22.9).
- **Seven short texts inside the picture** (on flat areas) changed place: six are nearer to where their source
  text was (one from 201 px away to 40), one single character is 31 px further. Three of them are set smaller
  (23 -> 20, 22 -> 16, 22 -> 19 px).
- The 13 lines still below 24 px: 7 are balloons traced by colour (unchanged), 6 are on pages whose black
  covers 25% to 86% of the page (no caption area there: the box-based region, as before).

**Other checks:**
- The 17 sample pages, lettered before and after: byte for byte the same (none has such a strip).
- `tests/caption_band_test.py` (synthetic pages, no GPU), 10 checks: a strip on its own is lettered exactly as
  before; with a dark shape above it the English is in the strip, where it is without the shape. On the letterer
  as it was the test fails 7 checks: the English up in the picture at 7 px, and "no fit ... original text kept".

**Left as it is:**
- A line is centred in its band, not where the source text was: a short line at one end of the strip moves to
  the middle (8 lines more than 100 px; 30 before, when the leak moved them).
- One line reaches within 4 px of the page's sides (four did before): a band that runs to the page's edge gets
  no margin there.
- Pages lettered before keep their lettering until lettered again.
- **A line that fits nowhere is still never offered to the shortening step** (it only takes lines flagged tight),
  although the app's note says a shorter line may fit. With every line of the 17 sample pages made twice and
  three times as long, 1 and 2 of 139 kept their original text (`out/nofit/stress.py`).

## Web app (2026-11-13)

**Why:** the owner asked for a full web UI, switched on only when wanted, to work from a phone on the home network.

**What:** `s-translator-web` (`app/web.py`, the page in `app/web/`). Nothing listens unless it is started; it listens
on `127.0.0.1` unless `--lan`. What the desktop app does, on a small screen: add chapters (uploaded from the device,
or picked from folders of the PC named with `--browse`), the settings and names glossaries, Translate, Stop and
Resume, each chapter's progress and pages as they come, the page viewer (versions, side by side on a wide screen),
the `.en.cbz` to download, and Edit text.

**Decided here** (not by the owner; each can be changed):
- **A front end over the command, like the desktop app,** not over the runner: one `cli.py` per chapter, so job
  folders, resuming, Translate again, the GPU lock and pruning stay the command's, and the web app, the desktop app,
  the command and the runner take turns on the GPU. Its own list (`~/s-translator-jobs/web/web.json`): the two apps
  can be open together. What they share went to `chapters.py` (the chapter, its pages, what the command's lines
  mean), so it is written once.
- **Standard library only** (`http.server`, threads), plus Pillow for the pages as JPEGs: nothing new in the venv, no
  build step for the page, nothing loaded from another site.
- **An access code, once per browser** (8 characters, made once; the browser keeps a cookie, the PC its SHA-256).
  After 5 wrong codes the next try waits, twice as long each time. Without the cookie only the app's own page is
  served. Every change needs the page's own header and origin, so no other site's page can press Translate in the
  owner's browser.
- **Plain HTTP,** for the home network: a certificate a phone trusts needs a name and an authority, and a
  self-signed one teaches to click warnings away. The README says not to forward the port.
- **Uploads are the app's own copies** (`~/s-translator-jobs/web/uploads`): removing the chapter deletes them and
  their translation (the page asks first). Chapters picked on the PC are never touched, and their translation lands
  beside them, as with the command.
- **No request is logged,** and the DeepSeek key is only ever looked at for whether it is there.

**Checked** (no GPU: the real `cli.py` drives `tests/fake_pipeline.py`):
- `tests/gui_test.py` and `tests/edit_test.py` still pass after `chapters.py` was split out of the desktop app.
- `tests/web_test.py`, over HTTP (80 s), with the app's folder behind a link as on another disk: nothing but the
  page without the code, the wait after wrong codes, a request without the app's header or from another origin
  refused, nothing a stranger sends written to a log; uploads (a name that tries to leave its folder, a file over
  the limit refused from its size alone, an upload nobody finished cleared away); the PC's folders and nothing
  outside them (`..`, a link that leads out, a folder itself as a chapter); two chapters in a row with their progress, pages and pictures; Stop, Resume, Translate again; a page
  kept untranslated, a refused input, a crash; an upload's files going with its chapter and a PC chapter's staying;
  the list after a kill; closing while a chapter runs; awkward pictures; the QR code read back by OpenCV. Edit text
  on a copy of the demo chapter's finished job: the balloons, a fix lettered (only that page changes in the CBZ) and
  taken back.
- `tests/web_ui_test.py`, the page itself in headless Firefox 160 (40 s), at 390 x 844 (2x, dark) and 1280 x 800
  (light), with real clicks: signing in, uploads through the file pickers, the settings sheet, a glossary made and
  deleted, Translate with live progress and pages, Stop and Resume, the viewer (tap, swipe, keys, the page alone,
  side by side, full size), the menu, the PC's folders, the questions before deleting, Edit text (every outline
  within 1 px of the box the letterer recorded, a draft kept over a reload, Letter again, Back to the machine
  translation; beside the page in the wide window), signing out; no script error. Screenshots in `out/web/`.
- The launcher by hand with the stand-in pipeline: the code refused and accepted, a chapter from a `--browse`
  folder, Ctrl-C in the middle of it: the chapter stopped (Resume continues it), the list saved, no process left,
  0.6 s.

**Read by two reviewers who had not written it** (one for `web.py`: the code, the cookie, paths, the lock; one
for the page's script). Neither found a way in without the code, past the header and origin check, or out of the
folders. What they did find was fixed and is in the tests where a test can reach it: tracebacks a stranger could
make the PC write without end (a 20,000-character address, a malformed origin: now refused without a log, and the
log starts over at 1 MB); a line about the series with a NUL or half a character in it, which stopped the list or
every answer (cleaned as it comes in); uploads compared by a path that a link made differ (by the upload's own
folder name now); an upload nobody finished staying for ever (six hours); a name of dots; English typed while
Letter again ran being thrown away; the page before staying under the next page's number when its picture was slow
(dimmed until the new one is there); Letter again missing when no balloon was picked; a request that never got an
answer stopping the list's refresh (given up after 30 s); a sheet closed twice leaving the app.

**Double check, the same day:** `chapters.py` against the code it came from, by program: 29 definitions moved
unchanged, and the five methods taken out of the main window are the same statements (but "1 page" for "1 pages").
The real `pipeline.py` takes `--about=-x` (`cli.py` and `runner.py` now pass the line about the series that way; as
two arguments a line starting with `-` was "expected one argument"). The QR code as a terminal shows it, read back
by OpenCV, is the address with the code. This PC's firewall zone (FedoraWorkstation) has ports 1025-65535 open, so
8765 is reachable from the network. One thing was wrong: a browser that went away in the middle of a request made
the server print its address and a traceback on the terminal, against "no request is logged"; it no longer does
(`Server.handle_error`), and `web_test` fails without that fix.

**Not checked:** a real chapter on the GPU through the web app (no GPU job was started for this; the web app adds
nothing on that side: it runs the same `cli.py` command as the desktop app), and a real phone: the page was only
seen in desktop Firefox at a phone's size, not in Safari or Chrome on a device.

## Two sentences in one subtitle strip: the English on top of the original (2026-11-13)

**Symptom** (the owner, page 25 of the 258-page chapter of "A subtitle strip under a dark picture", run from the
web app; examined by numbers only, no page, crop or lettered page was looked at): the page shows the original text
and the English together.

**What was on the page.** The strip holds two sentences side by side: letters at x 216-799 and at x 866-1062.
- Koharu boxed only the second one (867-1063, score 0.27). ogkalu boxed the whole line (201-1078, score 0.85).
- `make_crops.merged_boxes` drops an ogkalu box that a Koharu box covers by half *of the smaller of the two*. The
  small box lies inside the line's box, so the line counted as covered, with 22% of its length boxed. The first
  sentence was never read, erased or translated.
- The letterer then centred the second sentence's English in the strip (x 516-763: "a line is centred in its band,
  not where the source text was"), on top of the first sentence. `letter.caption_box` fills the holes of the
  band's colour, and letters are holes: text still on the page was band to it.
- Page 125 had the milder case: its first sentence was kept as a sound effect (below), and the English of the
  second ran over its end.

**Counted on the chapter** (`out/strip2/chapter.py`: glyph pixels still on the erased page under a block's
English, outside its own erased box, 100 px or more on a page): pages 25 (1,212 px) and 125 (474 px), no other
page.

**Fix 1, lettering** (`letter.caption_box`): text still on the erased page ends the caption area. It is the glyph
pixels that are not the band's colour and run on for more than a character and a half, along a row or down a
column (less is the eraser's patch at a text's end, which the band still bridges). The area stops at it sideways,
and above and below.
- The chapter lettered again in memory at its size, against the stored layouts: 2 of 273 blocks change, the ones
  on pages 25 and 125; both keep 24 px, neither is tight, and no page has English over text left on it. The
  letterer as it was gives the stored layouts exactly (0 of 273).
- The 17 sample pages, lettered before and after (`out/strip2/samples.sh`): 54 files byte for byte the same.
- `tests/caption_band_test.py`, 16 checks (10 before): a sentence still on the page beside the text, on either
  side, and a line still on the page under the text. On the letterer as it was 5 of them fail.

**Fix 2, reading** (`make_crops.unread_line`): a covered ogkalu box is the text's box, in place of the boxes
inside it, when a stretch of it beside those boxes holds a quarter of its glyph pixels in no box (not in Koharu's
sound-effect boxes either) and they run at least twice as far along it as across. The box is as long as ogkalu's and as
thick as its glyphs (ogkalu pads a line by half its height, and the letterer takes a block's character size from
its area).
- On 288 pages (the sample jobs' 30 and the chapter's 258; `out/strip2/boxes_ab.py`) the boxes change on one:
  page 25, to read and to erase, from the piece to the line (201-1079). At a tenth instead of a quarter one box on
  `zh_color` would change too.
- No score is asked of the ogkalu box: text both detectors found scores from 0.3 to 0.9 on these pages (of the
  chapter's 289 ogkalu `text_free` boxes that a Koharu text box confirms, 208 score 0.8 or more and 61 under
  0.7), so no threshold separates them.
- **Why the whole line and not a second box:** a box for the unread part sits 6 px from the other, and
  `group.group_blocks` joins such neighbours in the order of vertical text, the second sentence before the first:
  `group.orientation` takes a single horizontal line for vertical text (282 of the chapter's 289 strip crops;
  several runs along x and one along y is what both look like). Read whole, the line is one crop in the reader's
  own order. It is left as it is: of the chapter's 29 strip blocks made of several crops, 28 come down to one
  crop (`translate.block_text` drops a piece inside a whole-line crop), and pieces that are apart are blocks of
  their own. On page 194 two overlapping crops both stay (a piece that reaches 70 px past the whole-line crop:
  84% inside, the limit is 85%), so part of that line is in the source twice. Not looked into.
- Page 25 on a scratch copy, CPU only: one crop, one block; the eraser fills the line (`card`) and leaves no mark
  in the strip (5,132 px in the source, 4,038 before), with no pixel changed outside rows 626-660; lettered with
  a stand-in for the unread sentence's English, one line at 24 px in the strip. **Not run:** the reading of the
  new crop and its translation (GPU, DeepSeek).
- `tests/unread_line_test.py` (synthetic boxes and masks, no GPU), 13 checks.
- `pipeline.STEP_REVS` read 3: a job read before is read again when it is resumed or translated again.

**Fix 3, a speaker's line is not a sound effect** (`erase.repeated_sound`): "name: aaaah" in the strip matched
the rule for sounds drawn as repetition and was kept in the source language beside the English of its strip.
A line that starts with up to eight characters and a colon is speech.
- 250 of the chapter's 342 regions start that way; the verdict changes for 9. Seven of them were erased and
  translated already (they were filled as cards: the card fill takes a sound effect too, at a higher share of
  flat colour): their erased pages, on six pages, are byte for byte the stored ones (erased again on the CPU). Page 125's line is now erased. Page 129's lies inside a whole-line box (99%)
  that had erased it already: the page is the same.
- On the 162 regions of the 17 sample pages no text starts with a speaker's name: nothing changes.
- `tests/big_sound_test.py` has the rule's cases; `STEP_REVS` erase 5.

**Left as it is:**
- The demo job that `edit_test` and the web tests' Edit text parts copy must be made again with these revisions
  (a GPU job); they were run here on a copy of the old one with its revisions relabelled, which is what a new
  run gives while the demo pages' boxes and sound-effect verdicts are unchanged (measured above).
- The small marks the glyph mask misses (the dots of a "……") do not end a caption area.
- Where the caption area is not used (under twice the text's box left), the box-based region can still reach
  over text left beside it.

## Ready for a public release: only free pages in git (2026-12-13)

**Why:** the project goes public (the owner). Only what is free to pass on is in git: the code (MIT), the fonts
(OFL, DejaVu's licence) and the Pepper&Carrot pages (CC BY 4.0).

**The demo pages** the benchmarks measure on are other people's, published to show other tools. Where each came
from, found by its git blob hash in the upstream repos (every commit) and among the pictures their READMEs show
(every README version):
- comic-translate's README: `ja_bw_starry`, `ko_manhwa`, `zh_color` and its English results in `reference/`.
- manga-image-translator's README: `ja_color_bed`, `ja_color_over_art`, `ja_color_vertical` and two of its Chinese
  results.
- Koharu's benchmark fixtures: `koharu_det_1`, the OCR crop `koharu_title`, and `koharu_4k` with its mask (a CC0
  painting from The Met; the mask from simple-lama-inpainting, Apache-2.0).
- manga-ocr: the 12 crops `mocr_00`–`11` (its acknowledgements name the Manga109-s dataset) and
  `expected_results.json`.
- No source found: `ja_aisazu_003`, and `mt_example_original` with its translation.

A hash match says where a page was published, not that it may be passed on. So `samples/demo/sources.json` lists
the 28 files that can be fetched (URL at a fixed commit where there is one, size, SHA-256), and
`benchmarks/fetch_demo.py` downloads them through `fetch_models.download` and checks each; in an empty tree it
fetched all 28, every checksum right. `samples/demo/full` gets 7 of its 9 pages: the figures in this file that cover
9 pages can't be rerun from a clone as they were. The images in `out/final/` are of Pepper&Carrot pages (and the
timing chart). The owner's two pages of a published series (2026-11-06) are `private_009`/`010` here, and
`samples/private/` is the git-ignored folder for pages like them.

- **The tests** run on `samples/color/pages` (the 4 Pepper&Carrot pages of episodes 31 and 37, Korean) instead of
  `samples/demo/full`: the desktop and web tests count the pages instead of expecting 9, and the stand-in
  pipeline's pace is scaled so a chapter takes as long as the 9-page one their waits were tuned to. `edit_test` and
  the web tests' Edit text parts need a finished private fast job of those pages: one GPU run,
  `pipeline.py ../samples/color/pages --job out/edit_fixture/color --private`, 51 s (peak 265 W, junction 78 °C,
  VRAM 11.0 GB of the card in all; `journalctl -k` has no message in those 50 s). The tests now find that job by
  its checksum, not by its folder's name, and expect page 1's 2 balloons (not more than 3).
  `tests/make_awkward.py` takes `ja_bw_starry` where it took `mt_example_original`, and `benchmarks/osor_test.py`
  skips a region whose page isn't there (its "hair" case is on that page). `synth_bench.py` builds its cases from
  the pages there are (not run on the 7 yet).
- **Found on the way:** `edit_test`'s fix ("I let Mom do EVERYTHING back home, didn't I?", written for a demo page)
  made the pipeline letter all 4 pages anew, not only page 1. The chapter's text size is the median of the pages'
  measured sizes, and the measuring pass sets the English with the fixes: the long fix shrank page 1's size, and
  with 4 pages page 1 is in the median (46.3 → 44.5 px). With 9 pages it wasn't. Lettering the copy twice without a
  fix gave the same bytes, and a fix of ordinary length ("Fixed by hand.", "Mom did it all, didn't she?") left the
  size at 46.3 and changed page 1 alone. The test now uses "Fixed by hand."; the letterer is unchanged (a long fix
  can still move a short chapter's size, as any long line in its translation can).

**The rest of the release:**
- `setup.sh` downloads the GPU servers from the GitHub release `servers-1` again (as on 2026-11-12); a tarball in
  `app/out/servers` is still installed first.
- `app/fonts/OFL.txt` carries every OFL font's copyright line, from the font's own name table (it had only Comic
  Neue's).
- The project's version is 0.1.0 (`pyproject.toml`; `uv lock` changed only that line).
- **A race in `web_ui_test`:** once in four runs that got that far, "the draft is still there" timed out. The likely
  cause: after the page reloads, the test pressed Edit text before the app allowed it (a click then does nothing).
  It now waits for that, as it does before its first Edit text; the five runs since passed.

**Merged before publishing:** 31 commits made on GitHub on 2026-11-20 (fixes in `pipeline.py`, `runner.py`,
`translate.py`, `web.py` and the desktop app, each with a test). They merged without a conflict and leave
`STEP_REVS` as it was.

**Checked:** all 28 `tests/*_test.py` pass, `edit_test` and the Edit text parts included; `ruff check --select F` is
clean (it found one unused variable in `web_test`, there before). From a fresh clone of the release candidate
(`app/models` linked to this checkout's), `./setup.sh --models=none` with `SERVERS_URL` at a local copy of the
release: uv, Python, the venv (from uv's cache), the OCR packages and the servers (downloaded, checksum right),
every check ok but `.env` (none there), 211 s; the tests passed there too (`edit_test` and the Edit text parts skip:
a fresh clone has no fixture job), and `fetch_demo.py` fetched all 28 files. From a clone of the published repo,
`setup.sh` downloaded the servers from the release itself (checksum right), every check ok but `.env`; the 14 tests
the merge brought pass there.

## Context from earlier pages (2026-12-14)

**Question** (a reader of the release): comic machine translation tends to miss the context, giving
mistranslations and awkward, inconsistent phrasing; is this one translating line by line in a vacuum?

**What it did:** not line by line. One request per page held the page's balloons together, with both OCR readings,
the series line, the previous page's English (its last 12 lines) and the names earlier pages gave. What it lacked:
anything older than the previous page, and that page's source text.

**Change** (`translate.py`, DeepSeek):
- A page's request carries `earlier_pages`: the chapter's last 8 pages before it, at most 120 balloons, oldest
  first, each balloon's source text with the English it was given.
- The brief says what they are for: who is speaking, to whom, and who a "he", "she", "they" or left-out subject
  is; each character's voice; the same English for a recurring name, term or phrase.
- They are built from the script's entries (`translate.earlier`), by the translation lane and by `translate.py`
  run on its own, the same way: a page whose translation failed, whole or in part, is left out (the pipeline
  fails it); a page without text is an empty list. A resumed job gets the same context, also after the shortening
  step (a shortened line gives the English the page got first, its `longer`), and there is nothing new to store
  or to forget.
- Hy-MT2 (offline) still gets the previous page's English (`last_english`), and none after a page without text, as
  before.

**Material:** 11 whole Pepper&Carrot episodes in Japanese: 111 pages, 933 balloons.
- The text comes from the episodes' SVG sources, not from OCR, so only the context differs between runs.
- The official English edition (the same SVG element) is the truth about meaning.
- Balloons are in reading order by position. Left out: the credits pages and the claps (sound effects).
- Script: `benchmarks/context_bench.py` (fetch, run, pair, unblind).

**Judging:**
- Three pairs, each an old run against a new run, the runs alternated, translation only.
- The judge was blind: each episode's two versions were X and Y in a random order. It was GPT-6.3 Astra, another
  model family than DeepSeek and than the agent that made the change.
- It went through every balloon where the two differ (625, 604 and 600 of 933), flagging each real error by
  category, and gave a preference per episode. Brief: `benchmarks/context_judge.md`; verdicts and keys:
  `benchmarks/results/context_bench.json`.
- I read 16 of pair 1's "who" flags, drawn at random. They hold: one says "Thanks for the Carrot exit!" for
  "Thanks for the exit, Carrot!", another "She's making a pitiful effort" where Cayenne speaks to Pepper. A few are
  strict ("we have to take down those two" where Pepper alone resolves to), but the judge was blind to the arm.

| 3 pairs, balloons where the two differ | old: previous page's English | new: earlier pages |
|---|---|---|
| errors | 331 (110, 99, 122) | 246 (93, 76, 77) |
| who: wrong person, gender or number, a left-out subject filled in wrong, wrong addressee | 156 | 107 |
| term | 108 | 86 |
| meaning | 60 | 53 |
| tone | 7 | 0 |
| errors the judge says need an earlier page to get right | 69 | 25 |
| episodes it preferred (33 verdicts) | 3 | 28 (2 ties) |

- **Gender, counted without a judge:** 42 balloons per run where the official English calls a woman "she" or
  "her", 3 runs. The translation says "she" in 43 → 61, "they" in 23 → 10, "he" in 11 → 9.
  - The order to catch Pepper ("GET HER!!!", "I WANT HER ALIVE!") was "Catch him!!!" or "Take him alive!" on 4
    lines of one old run; none in the new ones.
  - The two pursuers of ep35 (a dragon and its rider) were "it" on page 7 in 2 of 3 old runs ("It's chasing us!",
    "We're about to get it!"), "they" in all 3 new runs and all 3 runs of the final code.
- **What stays wrong: what no page of the chapter shows.** Wasabi is a woman, but ep35 and ep36 never say so. "Make
  him understand" and "he'll lead the witch army" are 7 lines in the old runs and 9 in the new.
  - Run as one chapter, so that the context crosses from episode to episode, the arc 33–36 still said "him" in 2 of
    3 runs. Carrying context across chapters was not built.
  - The series line fixes it: given "Pepper&Carrot. Wasabi is a woman." as the series line (what `--about`
    passes; the bench sets it with `ABOUT`), ep35–36 had 0 "he" lines and 31 "she" (6 and 18 without it), 3 runs
    each.

**Replies that don't parse:** with the context, JSON mode let through more of them.
- Old code: 13 re-asks in 12 runs of the 111 pages; with the context: 41 in 12 runs. One page failed 3 times in
  a row; a fourth would have failed the page.
- I captured 16 such replies (4 runs per arm; 10 new, 6 old). 15 were one slip: the balloons' object closed
  before `"names"` (`"12": "Splash"}, "names": {...}}`), with `]` for `}`, `names` unquoted, or the names in a
  second object. The 16th had a doubled quote.
- `translate.reply_object` reads only that slip: the object, then whole names, and nothing after them but the
  closing `}`. A balloon it lacks is still asked again; anything else (names cut off, a second answer, text after
  the names) is retried as before. All 15 are read whole.
- Final code, 6 runs: 667 requests for 666 pages (4 runs of a looser first version: 444 for 444). In the three
  judged runs, the old code needed 334 requests for 333 pages and the context without the repair 343. No balloon
  was missing in any run.

**Unrelated pages as one chapter** (the names lesson, "Names within a chapter"):
- Material: the 9 demo pages (three languages, several series), from a finished job's crops, 5 runs per arm.
- The Chinese page's 天羽山 was "Tianyu Mountain" in 5 of 5 new runs, as in 5 of 5 old.
- 75 of 98 balloons have a wording that both an old and a new run gave. Most of the other 23 say the same in other
  words, with these exceptions:
  - New only, one run each: 半世紀流星 as "the Halcyon Meteor Shower", 雨宮 as "Amemiya" (elsewhere Amamiya), and the
    garbled title line as "Dr. Shimazaki's Instant Ramen Lecture". The old runs have their own misreadings of that
    line ("Yoshiba", "Yojima").
  - The kid of `mt_example_original` is "he" or "she" from run to run in both arms (the page doesn't say). Only the
    new runs also make it "him" where the old ones say "it": "hide him", "leave him alone", in 3 lines of 2 runs.
- Pronouns over the 5 runs: he 25 → 28, she 8 → 12, they 15 → 18, no balloon more than 3 apart.
- No word in the new runs comes from another page: every new-only word reads the page's own text.

**In the pipeline** (no GPU job): `pipeline.py --resume --retranslate` on two copies of the edit fixture (the 4
pages of `samples/color/pages`), with a spy logging each page request's context.
- One copy ran whole. The other was killed after page 2 (`PIPELINE_KILL_AT=translate:p002:after`, exit 137) and
  resumed.
- In both, every page's context equals `translate.earlier` of the pages before it in the job's `translation.json`.
- No GPU server started: every page was already erased.

**Cost** (old and final code alternated, 3 runs each):
- The episodes (four at a time; the 8-page window rarely slides there): prompt tokens per page 726 → 1687 (cache
  hits 358 → 922); the reply is as long as before. Seconds per page request: median 0.92 → 1.03, mean 1.01 →
  1.10, 95th percentile 1.52 → 1.95.
- A long chapter: the arc ep33–36 as one 49-page chapter, so the window is full from page 9. Prompt tokens per page
  720 → 2356, and fewer are cache hits (350 → 615: 26% of them, 49% before), so the input not served from the
  cache is about 4.7 times what it was. Seconds per page request: median 0.98 → 0.99, mean 1.10 → 1.19, 95th
  percentile 1.82 → 2.32 (from page 9 on, median 0.98 → 1.03).
- DeepSeek's speed moves between sessions about as much as between the arms: two runs of the old code took 45 s and 72 s.
  In a job the translation lane runs beside the GPU lane, so most of the difference is hidden; a whole job was not
  timed.

**Not covered:**
- Only Japanese was judged; Korean and Chinese were not.
- The text came from the SVGs. The pipeline's OCR errors and its own reading order are not in this bench; the
  pipeline runs above check how it is wired, not the quality.
- 8 pages and 120 balloons were not tuned. The episodes have 7–16 pages, so most pages saw everything before them;
  a long chapter's page sees its last 8.
- The context is the machine's English, not the owner's fixes (Edit text).
- One judge, one pass per pair.

**Review:** GPT-6.3 Astra read the change, and this section against the code. Its four findings were right and
are fixed above:
- `reply_object` read the first object whatever followed it: `{"1": "Wrong"}{"1": "Right", ...}` gave "Wrong".
- `translate.py` on its own gave a page partly failed in translation as context; the pipeline leaves it out.
- Hy-MT2 got the page before a textless page as its background.
- A page translated on a resume after the shortening step got the shortened lines as context.

Its two test gaps are closed too.

**Found on the way:** `edit_test` failed once ("the source text's box held the English as well as the outline")
while my two retranslated copies of the edit fixture were in `app/out/ctx_resume/`. It takes the first finished
job of those pages under `app/out`, and the copies sort before `edit_fixture/`; their page 1 had other English. With
the copies gone it passed. That is the likely cause, not a shown one: the copies' page 1 was not checked against
the test's numbers.

**Which code was judged:** the three pairs above ran the first version: before `reply_object` and the review's
fixes, and with the brief's first line breaks. For these pages that is all that differs (they all have text and
nothing is shortened), and a fourth pair judged the final code against the old, the same way: errors 78 → 59,
"who" 46 → 29, needing an earlier page 22 → 5, the new one preferred in 10 of 11 episodes.

**Tests** (no GPU, no network, under a second):
- `tests/chapter_context_test.py`, 15 checks: the window, the request, failed pages (whole and in part), a page
  without text, a shortened line, Hy-MT2's background.
- `tests/translation_reply_types_test.py`, 3 new checks: the slip read whole, a page re-asked for a balloon the
  slip lacked, and other broken replies retried. Each fails on the code before it.
- All 29 `tests/*_test.py` pass.

## Context, a second look: what is left, and a balloon left empty (2026-12-14)

**The question** (the owner: "improve it further"): what more context could still fix, after "Context from earlier
pages".

**The floor first.** Two runs of the same code, judged blind as a pair (`final_1` against `final_2`), differ by 77
against 80 errors, and the judge preferred them 6, 4 and 1 tie. A change worth a handful of flags can't be told
from that.

**What the judge still flags in the new code** (the 305 flags of pairs 1–4 on the new side):
- **Not context:** 192 are made by both sides with the page itself enough to get it right. They are official names
  only the English edition knows (カイエン is Cayenne, not "Kaien"; Squirrel's End; Zombiah; Rea), the number
  Japanese doesn't mark (one potion or several, one banshee or several), and who is addressed ("you" or "she").
  That takes a glossary or the picture.
- **Needs an earlier page:** 30, mostly one person or several ("Get them!!!" for Pepper alone): 13, 6, 6 and 5 in
  the four pairs, below the floor.
- **New side only:** 91, about 23 a pair: the noise level.
- **Looking ahead to the next page:** no use. The flags sit where balloons sit (11% on a page's last balloon, 11% of
  balloons), not at the ends of pages, so it wasn't built.
- **Names within a chapter:** no name the replies listed got two spellings in one chapter, in any run (0 of about
  150 per arm). The judge still flags a term rendered two ways within a chapter now and then (a name the reply
  didn't list, or a word that isn't a name).

**A balloon left empty: a regression of "Context from earlier pages", found on real pages.**
- **How it was found:** the owner's GPU check. Three whole Pepper&Carrot episodes went through `pipeline.py` in fast
  mode: ep35 in Japanese, ep31 in Korean and ep34 in Chinese (hi-res pages, the credits page left out). 32 pages
  in 94, 76 and 105 s; peak 277 W, junction 83 °C, 10.9 GB VRAM, no kernel message (`sys_log.sh` beside it).
- **What happened:** page p03 of the Korean episode failed ("DeepSeek left out balloons ['8', '9']") and stayed
  untranslated.
  - Those two balloons are the episode's joke, a file name and an error message ("2019-12-20-E31P03_V15-최종본.jpg",
    "이미지 로딩 실패"). The official English has "2019-12-20-E31P03_V15-final.jpg" and "Error loading".
  - The model answers them with `""`, as if they needed no translation.
- **Tried 5 times, with the context the job's earlier pages give:**
  - the code before "Context from earlier pages": 1 balloon left out once in 5;
  - the code on `main`: both balloons left out, 5 of 5 (the page fails each time);
  - with one more sentence in the brief (every key gets English, "never an empty one: text that needs no
    translation (a file name, a number, a sound already in English) is given as it is, with any words in it
    translated"): 0 of 5, and no re-ask. The two balloons became "2019-12-20-E31P03_V15-final.jpg" and "Image
    failed to load" (once the file name lost its "final").
- **All three episodes' crops translated again, 3 runs each, the three arms alternated (96 pages per arm;
  `context_ocr.py run`):**

  | | pages failed | balloons left out | requests |
  |---|---|---|---|
  | before the context | 1 | 1 | 98 |
  | `main` | 2 | 4 | 98 |
  | `main` with the sentence | 0 | 0 | 98 |

  Every failure is the Korean p03. An earlier set, not alternated, gave the same counts.

- **The sentence on the SVG bench:** 111 requests for 111 pages in each of 3 runs, nothing missing. Judged blind
  against the same code without it, in the same session (pair 8): 93 against 99 errors, each side preferred in 5
  episodes, 1 tie, so no harm shows.
  - Its one-sided meaning and tone flags (16 and 2, against 10 and 0) read as ordinary run-to-run wording.
  - None is a balloon passed through untranslated, and no English kept a source character on either bench. The
    balloons whose English is the source as it was ("!!", "?!!") are 18, 18 and 19 on the OCR pages, the same
    in every arm.
- **No test pins it:** it is a sentence in the brief, and only DeepSeek can show whether it holds. The evidence is
  the counts above.

**The context with real OCR, and in Korean and Chinese.** The 3 episodes, judged blind once, the code before the
context against the code with it and the sentence: 43 errors each side (Japanese 7 against 10, Korean 16 against
15, Chinese 20 against 18), preferred 1 and 2. One episode per language shows nothing broke; it is too little to
show the gain the SVG bench measured, or its absence.

**DeepSeek's behaviour moves between sessions.**
- One example: ep36 called Wasabi "Lord Wasabi" (3 lines or more) in 0 of 10 runs of the new code made between
  13:35 and 13:51, and in 9 of 15 runs made between 14:23 and 14:46, the same code among them. The cause is not
  known.
- The pick is made once per chapter and the context then keeps it, so one pick moves 10–15 "who" flags.
- Two pairs judged across those sessions (a later change against a run from 13:45) put 14 and 16 flags on
  Wasabi's title or pronoun for the later side, against 2 and 3. Made side by side, the same comparison gave 10
  against 9. **Compare only runs made side by side, alternated.**

## Names from chapter to chapter (2026-12-14)

**The question:** within a chapter a name keeps its spelling, but each chapter starts afresh. 11 Pepper&Carrot
episodes translated as separate chapters, 3 runs: 9 of 30 names that recur in 2 or more episodes got 2 or more
spellings (Komona/Comona, Cayen/Kaien, Heleva/Helleva, Qualicity/Qualisity, Chaoser/Chaosor/Kaiosa).

**Measured first** (`context_bench.py run` with `SERIES=1`: the episodes in order, each starting with the names the
ones before it used): 0 of 25. With the names handed on as the glossary instead (`SERIES=glossary`, sent whole on
every page as a glossary is): 0 of 25, and with 31–36 names learned by the end, about 250 prompt tokens more per
page (1721 → 1967).

**The owner's choice:** of a new "Series" setting, chapters in one list, or nothing, the names go into the names
glossary chosen for the chapter.

**Change:**
- `translate.learn`: after a chapter is translated, the names it used (the chapter's list, as "Names within a
  chapter" keeps it) that its glossary doesn't hold yet are added to the file. `pipeline.py` does it when the
  translation lane ends; `translate.py --glossary` on its own does the same.
- **What the glossary holds is never changed.** The owner's spelling wins, and a wrong one is fixed in the file:
  the first spelling otherwise sticks for the series (here "Kaien", where the official English is Cayenne).
- **Not learned:** a name with an honorific (様, さま, さん, ちゃん, くん, 先生, 先輩, 님, 씨; not 君, 殿 or 氏,
  which end ordinary names too). Of 71 source names listed over all the runs, 4 have one, and each is better left
  out:
  - ワサビ様 was "Wasabi", "Wasabi-sama", "Master Wasabi" or "Lord Wasabi" from run to run; learned, one pick would
    hold for the series;
  - 王様 is "the king", not a name;
  - 教母様, 精霊様.
- **Left alone:** the glossaries that ship with the app (`app/glossaries`), and a file that isn't a glossary (a JSON
  object of strings): a settings file chosen by mistake was only read before, and stays so. The web app can only
  point a chapter at a glossary in its own folder or at a shipped one.
- **A file that can't be written:** one line ("the new names were not added to the names glossary
  (PermissionError)"); the chapter goes on, and the file is as it was.
- **Resume:** `job.json` keeps the glossary's checksum, and a changed glossary meant "translate again". The job now
  also records the glossary it was translated with (`names_glossary`, with the names it added).
  - It records digests of the names, not the names: with `--private`, `job.json` holds no page text.
  - On resume, a glossary that only gained names since counts as unchanged: the job's own additions, another
    chapter's learned into the same file while this one was stopped, or a hand's.
  - Not when an added name is in a page already translated: that page spelled it its own way, and the rest would
    follow the glossary, so it translates again.
  - A name changed or removed still means translating again. A job from before records none, and any change
    translates it again, as before.
- **`--private`:** the console gets the count only.

**Checked in the pipeline**, with DeepSeek, on the code before the digests and the count below (no GPU job: a copy
of the edit fixture outside `app/out`, `--private`, a glossary with one name). Killed after page 2
(`PIPELINE_KILL_AT=translate:p002:after`, exit 137), then resumed:
- the resume translated the rest and added the 1 new name;
- the console said "1 new name added to the names glossary";
- `job.json` recorded the glossary with it;
- a second `--resume` found 4/4 translated and translated nothing again;
- no GPU server started.

**Harm check** (judged blind, in one session, alternated: the names handed on as the glossary against none, pair 9;
the bench hands on every name, honorifics included, where `learn` leaves those out). The judge scores each chapter
on its own, so it can't see what this is for (the same spelling between chapters); it can only show harm.
- **Errors:** 84 against 74, of them "term" 34 against 22. The carried names were preferred in 4 episodes, the
  other side in 5, with 2 ties.
- **Why, by reading the one-sided term flags:** an early wrong guess, learned, is repeated by every later chapter.
  - ヘレヴァ learned as "Helva" (official: Hereva): 5 flags;
  - リア as "rei" (official: Rea): 4;
  - クアリシティ as "Quality" (official: Qualicity): 2.

  Without the carry some chapters got these right by chance, or wrong another way ("Ria").

**Is that the rule, or that run's luck?** Replayed without the API on the 16 runs translated without the carry: each
chapter's own spelling of each name, the episodes in order, and the official English for 20 recurring names.
- Each name used as that chapter spelled it: 64.2% of the uses right, 45 of 156 recurring names spelled 2 or more
  ways between chapters.
- The first spelling kept (what `learn` does): 65.4% right, 0 of 156.
- A spelling kept only once two chapters agree on it: 64.4% right, 38 of 156.

The same count on the runs made with the carry, against the runs without it from the same session: 62.0% of the uses
right (the product's setting, the glossary: 62.8%) against 63.0%, and 0 of 79 recurring names spelled 2 or more ways
against 18 of 63. On average keeping the first spelling costs nothing in rightness, and it makes every chapter
agree. Pair 9 was likely one run's unlucky early guesses: its carried run got 60.5% right, below the carried runs'
62.8%, and its partner 64.1%, above the 63.0% of the runs without. (The 20 official spellings were each checked
against the English of the balloons whose source holds the name. Scripts and data, git-ignored:
`app/out/names_bench/replay.py`, `vote.py` with its results, `stub_pipeline.py`.)

**Two kinds of names:**
- **Ones the model knows** (Pepper, Shichimi, Saffron, Komona, Cumin, Qualicity): most chapters spell them right,
  and an unlucky first chapter can lock a rarer wrong spelling (Comona in 6 of 30, Quaricity in 4 of 16).
- **Ones it doesn't** (カイエン Cayenne, ヘレヴァ Hereva, ケイオサー Chaosah, リア Rea, ゾンビア Zombiah, タイム
  Thyme): most chapters get them wrong anyway ("Kaien", "Heleva", "Chaos"). Only a hand fixes these.

**Tried and dropped: a vote for new names.**
- When a chapter brings new names, ask three times, in a short request of their own, how an official English
  edition spells each, and keep the majority with the chapter's own spelling.
- Shown the chapter's English, it repeats that (all three votes, for 27 of 33 names in one run). Shown only the
  source lines, over 10 runs (every name got its 3 votes): 98 of 170 first-learned names with a checked spelling
  right, against 94 for the chapter's own spelling.
- It fixed 9 (Comona to Komona 4 times, Qualicity twice, Cayenne, Chaosah, Hereva) and broke 5 that the first guess
  had right (Qualicity twice, Hereva, Rea, Thyme): noise, for three more requests a chapter.

**So, to make a wrong name easy to catch:**
- **The command line:** outside `--private`, `pipeline.py` says which names it added ("2 new names added to the
  names glossary: コモナ = Komona, カイエン = Kaien").
- **The apps:** `timing.json` counts the run's (`names_added`, a count: no page text), `cli.py` says "2 new names
  added to the names glossary" under the chapter's "done", and the desktop and web apps add it to the chapter's
  note, "(check them there)". They are added at the end of the file, so the web app's glossary editor shows them
  last.
- Fixing one in the file fixes every chapter after.
- **The web editor won't lose them:** it saved the rows it showed, so names learned while it was open were dropped.
  Now it sends back the version it opened (a digest of the file), and a save under the same name is refused if the
  file changed since: "This glossary changed since you opened it (a chapter added the names it found). Open it again
  to see them, then make your change".

**Checked end to end without DeepSeek** (out of credit by then; `stub_pipeline.py`): the real `pipeline.py` on a copy
of the edit fixture, `--private`, with a stand-in that names one word per page.
- The glossary got 3 names, the console said "3 new names added to the names glossary", `timing.json` counted 3,
  and `job.json`'s `names_glossary` held only digests.
- `cli.py`'s line and the apps' note are checked by the test.
- Resumed again, nothing new: no line, and a count of 0.

**`translate.py` on its own, like the lane:** a page whose translation failed in part (a balloon left out) is no
source of names, and teaches the glossary nothing.

**Not covered:**
- **The web app's glossary editor** refuses a glossary of more than 2000 names, which learning doesn't stop at.
- **Size:** a long series' glossary grows, and all of it goes into every request: about 12 prompt tokens a
  name (246 more per page for 21 names on average). 300 names would be about 3,500 more per page.
- **Removing a learned name doesn't stick:** the next chapter that uses it adds it back. Correcting its English does
  (the editor's hint and the README say so).
- **Hy-MT2** returns no names, so offline chapters learn none.

**Tests:**
- `tests/series_names_test.py`, 24 checks (no GPU, no network, a few seconds). It covers learning (at the end of
  the file, and nothing from a page that failed in part), files left alone, two chapters through `translate.py`,
  resuming with a glossary the same, grown, grown by a name the pages hold, changed or shorn, and the count
  reaching the apps' note. The chapter-to-chapter checks fail with `learn`
  turned off, the "grown" one without the resume rule, and the "held" one without its condition.
- `tests/web_test.py`: a save refused after the file changed under the editor, then accepted once opened again.

## Three fixes from a review of the translation (2026-12-14)

GPT-6.3 Astra (on Codex) went through the translation's code and the bench data for what could still be improved
(no API call: the DeepSeek account was out of credit). Three of its findings were bugs, each checked in the code and
fixed:

- **A balloon could still come out empty.**
  - `fix_cjk` translates again a line whose English keeps Chinese, Japanese or Korean characters, and if they
    remain it strips them. A line that was nothing but such characters became `""`.
  - Hy-MT2's block-by-block answer could be blank too.
  - Either way the balloon was lettered as nothing over its erased text, and the page didn't count as failed.
    (Wrong, as found the same day, "A balloon with no English keeps its original text": the letterer found no fit
    for an empty line and put the original text back, saying "No English fitted". Only a line left with a mark, such
    as "！", was lettered.)
  - Now English that came out empty is a failed balloon, and the page fails as a whole and is kept untranslated, as
    for a balloon DeepSeek left out. (Undone the same day: see that section.)
  - DeepSeek left no such character in any bench run, so the case is rare there; it is Hy-MT2's (offline) more.
- **Resume read only the first OCR reading.** Whether a name added to the glossary is in a page already translated
  ("Names from chapter to chapter") was checked against each balloon's `src`. The request also sends `alt`, the
  second reading, which every one of the 192 OCR'd balloons on the bench has. A name only that reading held
  didn't make the chapter translate again. It now checks both readings.
- **A name could outlive its line.** The names a reply lists are checked against its English, but `fix_cjk` may
  rewrite a line afterwards ("Kaien 魔法" asked again: "Cayenne's magic"). The old name stayed in the page's list,
  and with the series glossary it would have been learned. Now the page's names are checked again against the
  final English.

**The code review of these fixes** (before merging) found more in the same code; each was checked and fixed:
- **A stray mark could still be lettered.** The source-character class (`translate.CJK`) left out CJK punctuation,
  so "魔法！" was stripped to "！", which isn't empty. A line `fix_cjk` stripped is now a failure when no word is
  left in it.
- **Characters missed.** The class now also takes Hangul jamo ("ㅋㅋㅋ"), CJK punctuation (「」。〜), and half-width
  kana and Hangul, none of which the comic fonts have glyphs for.
- **Spellings within the page.** The line asked again was given only the chapter's names, not the ones this page's
  reply had just listed, so it could spell a name another way. It now gets both, and the names it lists itself are
  kept instead of thrown away.
- **English put back unchanged** (erased English text) no longer counts when checking whether a name is still on
  the page, as in `used_names`.
- **Resume:** the second reading counts only for DeepSeek jobs (Hy-MT2's requests never had it), and a damaged
  `translation.json` makes the chapter translate again instead of crashing.
- **Left as it is, for the owner to decide:** with Hy-MT2 (offline, a fixed seed), a balloon that always comes out
  empty now fails its page on every run, where before the page kept one blank balloon that Edit text could fill.
  Keeping that balloon's original text and lettering the rest would need a change in `letter.py`.

**Tests:**
- `tests/translate_guards_test.py`, 11 checks: the nine for these bugs fail on the code before.
- `tests/series_names_test.py`: resumes where only the second reading holds the added name (DeepSeek: translated
  again; Hy-MT2: not), and one with a damaged `translation.json`.

**Its two improvement candidates** wait for a decision and for credit:
- **Review new names with the lines they came from:** 48 of the carried names' occurrences in three runs repeated
  an early wrong spelling, 46 of them from four names: Chaosah 25, Cayenne 9, Hereva 8, Qualicity 4.
- **Send a learned name only to a page that holds it:** 96% of the learned entries sent had no match on their page,
  about 240 prompt tokens a page. A DeepSeek A/B has to show it doesn't hurt.

(Both tried the same day: "Glossary names only on the pages that have them", measured and dropped, and "Review
names".)

Its script: `app/out/astra_review/audit.py` (git-ignored).

## A balloon with no English keeps its original text (2026-12-14)

**The owner's choice:** a balloon the translator gives no English for keeps its original text, and the rest of the
page is lettered.
- **Before, since "Three fixes from a review":** the whole page failed and stayed untranslated. With Hy-MT2
  (offline, a fixed seed) that happened on every run, and Edit text couldn't reach the page.

**What the code did, looked at again:**
- Before that review, an empty line stayed in the script and the letterer found no fit for it. So it put the
  original text back, as for a line too long for its balloon, and the apps said "No English fitted this balloon",
  which was misleading.
- The review's "lettered as nothing" held only for a line left with a mark ("魔法！" stripped to "！"), which was
  lettered as that mark.
- `main`'s `letter.py` passes this section's test except where the test asks for the reason.

**Now:**
- `translate.py` keeps a balloon whose English has no word left in the script, with empty text and marked
  `no_english`. The page doesn't fail.
- `letter.py` puts that balloon's original text back (`keep_source`) without trying to fit anything, and records why
  in the layout (`"why": "no English"`, against `"no fit"`).
- The desktop and web apps say "The translator gave no English for this balloon, so its original text was put back.
  Type the English here." The balloon is in the script, so Edit text can give it English, and it is then lettered
  like any other.
- A balloon DeepSeek leaves out, or one whose request fails, still fails its page: resume asks again.

**The code review** (before merging) found three more things; each was checked and fixed:
- **`reletter.py` answered with more than JSON.** The letterer prints a line for a balloon without English, and
  `reletter.py` (Edit text's Letter again, in both apps) printed its JSON answer to the same stdout. The apps then
  found no JSON and said "That didn't work", although the page had been lettered again. Now `reletter.py` sends
  everything but its answer to stderr.
- **A failed retry became "no English" for good.** `fix_cjk`'s retry could fail (the request failing, or the
  balloon left out), and the line was then stripped and kept as "no English", which resume never asks again. Now
  that is a failed balloon, so resume asks again. "No English" is kept for a translator that answered with no word.
- **Grouped with English, a balloon without lost its text.** When the letterer's group held two script blocks (the
  script grouped otherwise, as after a change to `group.py`), the empty one's text vanished under the other's
  English. It is now a block of its own, and gets its original text back. A group with English only, or none, is
  built as before.
- The apps' "Machine translation:" line for a balloon fixed by hand now says "none (the translator gave no
  English)" instead of nothing.

**Tests:**
- `tests/keep_source_test.py`, 8 checks, on a synthetic page:
  - the measuring pass still finds the page's size;
  - the balloon with no English gets its original pixels back, with the reason;
  - the other balloon is lettered in English;
  - once given English, it is lettered too;
  - a page with no English at all is its original, and has no size of its own;
  - grouped with a balloon in English, it still gets its text back;
  - `reletter.py` run as the apps run it answers with JSON alone, listing the balloon and its reason.

  The checks for the reason fail with `main`'s `letter.py`, and the last three with this change's first version.
- `tests/translate_guards_test.py`: no English is marked and the page isn't failed; a retry with no answer, or one
  whose request fails, is a failed balloon.

## The DeepSeek provider, set by the user (2026-12-14)

**Why:** the account at api.deepseek.com ran out of credit during the benches. The owner moved to another provider
of `deepseek-flash` with an OpenAI-style API, and wanted the provider to be the user's setting.

**What it is:**
- Three lines in `.env`: `DEEPSEEK_URL` (the API's address; default DeepSeek's own; `/chat/completions` is
  added), `DEEPSEEK_API_KEY` and `MODEL`.
- The address must be https: the key goes with every request (`translate.ds_endpoint`, `chapters.set_provider`).
- The desktop app sets them: Settings, **Provider** (`gui_panels.ProviderWindow`).
  - The key is never shown. Its field starts empty, and left empty it keeps the key there.
  - The other lines of `.env` stay, and the file is written readable only by its owner.
- The web app shows only the provider's host, beside "DeepSeek key found". As before, no web page can set the key:
  the web app runs over plain HTTP on the home network.

**Found on the way:** the new provider (a gateway) refused every request sent with Python's default User-Agent:
HTTP 403 "No accounts available". It served the same request with another User-Agent, so requests now send
`User-Agent: s-translator`.

**Checked:**
- One page through `ds_chat`: 1.2 s, the right JSON.
- The benches of the next two sections ran on it, about 750 requests, none failed.

**Tests:**
- `tests/provider_test.py`, 30 checks, on a `.env` in a temporary folder, never the repo's:
  - the defaults, a save, and translate.py reading the same;
  - the other lines and comments kept, and the key kept when its field is empty;
  - refusals: plain http, no host, a key with a space or a line break, a blank key, a model with a space;
  - the environment winning over the file;
  - the desktop window: the key never shown, a refusal, a save;
  - the web app: the host only.
- `tests/translation_reply_types_test.py`: the address used, the https rule, the User-Agent.

**The code review** (GPT-6.3 Astra on Codex, of the PR) found eight problems, each checked and fixed:
- **A change during a chapter could mix two providers.** Each request read `.env` again, keeping the variables it
  had already set, so a new address could go with the old key. Now a process resolves its provider once
  (`translate.ds_provider`), and a change is used from the next chapter.
- **A `.env` that couldn't be read counted as none,** so a save wrote a new file with the three lines only: the key
  and every other line lost. Now it is never written over, nor one that isn't UTF-8 text.
- **The apps and the requests read the settings differently.** An empty `DEEPSEEK_URL` in the environment showed
  the file's host but sent to DeepSeek's own; an empty first `DEEPSEEK_API_KEY=` before a real one counted as a key
  for the apps and none for the requests; an empty `MODEL=` was sent as an empty model. Now one function reads
  them for both (`translate.provider_settings`): a value in the environment wins, an empty one doesn't, and an
  empty line in `.env` sets nothing.
- **Addresses:** one of two lines wrote an extra line into `.env`, one with a query got `/chat/completions` after
  the query, and a broken one was saved and failed later. One check now serves the save and the requests
  (`translate.check_url`), and refuses a user name, a query and a fragment too.
- **The host shown** could carry a user name or a query. It is now the address's host, with its port.
- **The temporary file** had a fixed name, kept an old file's permissions, and could be left behind. It is now
  made new, readable only by its owner, and ignored by git.
- **The tests** never set the environment against the file. They now do, with empty and blank values, a mid-run
  change, and an unreadable or non-text `.env`: 30 checks.

## Glossary names only on the pages that have them (2026-12-14)

**Dropped** (the owner, 2026-12-14): the glossary still goes whole into every request. It saved a tenth of the
prompt and showed no gain in quality, and it would also have filtered the owner's own entries.

**The question** (from the review above): a names glossary went whole into every page's request, and one that
learns a series' names grows with every chapter. Most of it is about other pages.

**What was tried:** a page gets the glossary's names that are on it, as it already got the names of the chapter's
earlier pages (`translate.name_list`, with a match `on_page`).
- **On the page** means in the text of either OCR reading. A glossary name of 3 characters or more also counts with
  one character read wrong.
- The earlier pages' names still count only as they are: one wrong character would hand a page a sibling's name
  (李明华 for 李明军), and those names were never sent whole.
- This applies to the owner's own entries too: the file doesn't say which entries were learned.
- Hy-MT2 is unchanged: its `terminology` already took only the names in its text, as they are.

**Would OCR hide a name from its page?** Checked offline first, against the pages' real text.
- **Japanese,** ep35 as the pipeline read it: the 71 names any bench run listed are on its pages 14 times, and
  the OCR (both readings) has all 14 as they are.
- **Korean,** ep31 as the pipeline read it: the 14 names the runs listed are on its pages 5 times, all 5 as they are
  in the OCR.
- **Chinese,** the demo pages' crops, with what PaddleOCR-VL 1.6 and Hayai read (`benchmarks/results/pages_*.json`):

  | Han strings in the true text | as they are, in either reading | with one character read wrong |
  |---|---:|---:|
  | 2 characters (87) | 94.3% | (not used) |
  | 3 characters (77) | 87.0% | 100% |
  | 4 characters (67) | 80.6% | 92.5% |

  Matched exactly only, a 3-character Chinese name would miss 1 page in 8 where it is. Hence the one wrong
  character.
- **The price of the one wrong character:** on the episodes' own text, it matched a name that isn't there on 26 of
  111 pages (8 of 11 episodes; ザター, ゾンビア, コモナの街 against other words). On a page that only sends a name too
  many, as the whole list did.
- **Two OCR'd episodes with a glossary:**
  - ep35 (Japanese) with the 21 names a series run had learned before it;
  - ep34 (Chinese) with `app/glossaries/pepper_carrot.zh.json`.

  All 23 glossary names on their pages reached the request, and the entries sent went from 383 to 25.

**Measured with DeepSeek,** `deepseek-flash` through another provider (the account at api.deepseek.com was out of
credit), so these runs are compared only with each other.
- **Setup:** 3 pairs, made side by side (`context_bench.py run`, `SERIES=glossary`: 11 Japanese episodes in order,
  111 pages, each episode with the names the ones before it used as its glossary). Arm A: the whole glossary.
  Arm B: the names on the page. (Arm B's code also gave the earlier pages' names with one wrong character, which
  the change doesn't. Replayed on arm B's runs, the change's lists differ on 5 of the 333 page requests, by one
  name that arm B sent and the change doesn't.)

| | whole glossary | names on the page |
|---|---:|---:|
| prompt tokens a page | 1,920 | 1,724 (−10%) |
| the glossary's English used where the page has the name | 240 of 242 | 244 of 247 |
| recurring names spelled 2 or more ways between episodes | 0 of 28 | 0 of 29 |
| names right against the official English | 62 of 104 (59.6%) | 72 of 111 (64.9%) |
| empty balloons, failed requests | 0, 0 | 0, 0 |

- The rightness gap is that of the early guesses each run learns ("Names from chapter to chapter": 60.5–64.1% in
  runs of one code). It is no gain to claim.
- **The OCR'd episodes, one pair** (`context_ocr.py run` with `GLOSSARY_DIR`): the glossary's English used for all
  23 names in both arms. Prompt tokens a request went from 1,635 to 1,504.
- **Judged blind,** all 3 pairs (pairs 10–12, GPT-6.3 Astra on Codex):

  | pair | errors: whole glossary | errors: names on the page | chapters preferred: whole / on the page / tie |
  |---|---:|---:|---|
  | 10 | 67 | 67 | 7 / 4 / 0 |
  | 11 | 90 | 65 | 8 / 3 / 0 |
  | 12 | 92 | 88 | 3 / 6 / 2 |
  | all | 249 | 220 | 18 / 13 / 2 |

  - The two measures disagree. The names on the page made fewer errors (pair 11's whole-glossary run lost 29 on
    ep36 alone), but the judge preferred the whole glossary's chapter more often.
  - The same code judged against itself (pair 5) gave 77 against 80 errors, and chapters preferred 6 to 4 with 1
    tie. 18 to 13 over three pairs is within that.
  - So no harm shows in the errors, and the preferences lean the other way within the noise. The change is made
    for the prompt size, not for quality.

**For resume** ("an added name is in a page already translated", Names from chapter to chapter) the one wrong
character would have been no use: a learned name would hit some page of almost every chapter (the 26 of 111 pages
above), and nearly every resume after a glossary gained names would translate the chapter again.

Scripts and data, git-ignored: `app/out/names_filter/` (`ocr_miss.py`, `svg_score.py`, `ocr_score.py`, the frozen
`translate_*.py` of each arm, `run_svg.sh`); `context_ocr.py run` takes a glossary per episode (`GLOSSARY_DIR`).

## Review names (2026-12-14)

**Why:** a learned name keeps its first spelling for the whole series ("Names from chapter to chapter"). Three
runs carrying names had 48 uses repeat an early wrong spelling, 46 of them from four names: Chaosah 25, Cayenne 9,
Hereva 8, Qualicity 4. The chapter's note said how many names were added and "check them there", but the desktop
app has no glossary editor, and the web app's listed the names without where they came from.

**What it is:** a finished chapter that added names to its glossary gets **Review names**, in both apps.
- It lists each name the chapter added, with the English the glossary has for it now, how many balloons have it,
  and the first two of those balloons (page number, source text, English). The English can be changed there.
- **Save:** the corrections go into the glossary, so the chapters translated from then on use them. This chapter
  keeps its English until it is translated again. **Save and translate again** does that too (reusing the pages
  read and erased).
- An empty English takes the name out of the glossary; a later chapter that uses it learns it again.

**How it works:**
- `job.json` gains `names_learned` (`pipeline.record_learned`): the digests of the names the chapter added, under
  a digest of the glossary's path, so no page text (as for `names_glossary`). `chapters.learned_names` matches them
  against that glossary and finds the lines in the job's script, in the reading that has the name.
- `chapters.fix_names` writes only the names changed, after reading the file again. A name whose English changed
  since it was shown (another chapter, an edit) refuses the save. The glossaries in `app/glossaries` are never
  written.
- A correction goes into the glossary that was shown, even if the chapter was given another since. The web app
  refuses the save then (409), as the page can't tell.
- The row offers it when the chapter's job has names learned into its glossary (`Chapter.recount_learned`, at a
  run's end and when the app finds the job), or a run said it added some.
- **One lock for every glossary write:** `learn`, Review names and the web app's glossary editor take
  `translate.glossary_lock` (on the file's folder: the file is replaced whole). The review above found a window
  where a save and a chapter's learning could undo each other.
- A chapter whose job was deleted when done can't tell its names from the others: it says so.

**Desktop app:** a window of its own (`gui_panels.NamesReview`), opened from the row's button or its menu.
**Web app:** a sheet (`openNames`). It writes only the chapter's own glossary in the web app's folder, through
`GET` and `POST /api/chapter/ID/names`.

**The code review** (GPT-6.3 Astra on Codex, before any PR, of the code as it was then) found eight problems. Each
was checked; the fixes below were made after it and were not reviewed again:
- **A crash on resume.** The one-wrong-character resume rule (of "Glossary names only on the pages that have
  them") imported `translate` before the app's folder was on `sys.path`, which a `-I` run doesn't have, and used a
  variable a missing script left unset. The rule was taken out, and with it the review's sixth finding, a mismatch
  between the resume's text and the requests'; then the whole filter was dropped.
- **An `http://` exception** to the https-only rule for the API address: removed.
- **The wrong glossary.** A review open while the chapter was given another glossary saved into the new one, and
  the learned names of both were one list. Now they are kept by glossary and saved where they were shown.
- **The web glossary editor** read the names and their version in two reads, so a chapter learning in between
  could be overwritten. Both now come from one read.
- **A stopped run hid the button.** The count was taken only when a run finished, and a resume that had already
  learned the names reported none. A first fix counted the names line as it came, which doesn't help: `cli.py`
  says it only when the run finishes. Now the count comes from the job.
- **A running chapter queued again** from the desktop window's Save and translate again: now only a finished one.
- **The tests** built `job.json` by hand and searched it for text that JSON escapes. They now use the pipeline's
  own writer, check every value is a digest, and go over HTTP for the web app. A test of the API address and the
  User-Agent was added.

**A second code review** (GPT-6.3 Astra, of the PR) found six more, each checked and fixed:
- **A damaged `job.json` could stop the list.** A `null` or an object where the digests go raised in the count a
  run's end takes, before the app moves on to the next chapter. The readers now take only what has the right shape
  (`pipeline.learned_of`), and the count never raises.
- **A review window could start another chapter.** Its chapter removed from the list, Save and translate again
  set the list going, and the next waiting chapter started. The window now closes with its chapter, and an action
  for a chapter no longer in the list does nothing.
- **Save and translate again on another glossary.** A finished chapter given another glossary since the window
  opened was translated with that one: it now saves and says why it isn't translated again.
- **The row's count after a settings change** stayed the old glossary's. It is counted again for the new one.
- **A stop between the two writes** (the glossary, then `job.json`) left the names without their chapter. The
  names are now recorded first (`translate.would_learn`), then written. Checked for real: killed right after the
  glossary was written (`PIPELINE_KILL_AT=learn:after`), Review names still listed the name, and after the resume.
- **Two stray zeros** in the web sheet with no names to save.

**Tests:** `tests/names_review_test.py`, 52 checks, a few seconds (the ones above, a damaged `job.json` five
ways, the window's three refusals, the web editor's version with the file changed right after its read):
- the reader: names, lines and counts, kept by glossary, a job that's gone, a damaged script;
- the row: a run stopped after learning, and the resume that adds none, still offer it; not without a glossary;
- the save: a correction, a removal, refused when changed since, never a shipped glossary, the file's mode;
- the lock: `learn` waits for a save, then adds to what was saved;
- the web app over HTTP: the row's count, the list, the app's header, a save, the 409s (a name changed, another
  glossary), bad input, Save and translate again, the editor's version;
- the desktop window, offscreen: its fields and lines, Save, the refusal, the glossary shown, Save and translate
  again (not while it runs), a job that's gone.

**Checked for real:**
- Headless Firefox (a phone's size, dark, and a desktop's, light) and the desktop window offscreen: a correction
  saved from each.
- The pipeline on a copy of the edit fixture (Korean, 4 pages, `--private`, a glossary of one name, 6 requests, no
  GPU):
  - it added 1 name and said only the count;
  - `job.json` got one digest under the glossary's;
  - `learned_names` found the name with its line.

## Offline: greedy, and the earlier pages (2026-12-14)

**The question** (the owner): better precision from the offline translator, Hy-MT2-7B.
- **Before:** it got the previous page's English as background, and sampled at the model card's temperature 0.7.
- **The owner's condition:** tune on more, and harder, material than 11 easy episodes.

**A larger, harder bench first** (`benchmarks/eval_bench.py`, judged with `benchmarks/eval_judge.md`):

| Set | Chapters | Lines, dev + test |
|---|---:|---:|
| Pepper&Carrot, Japanese (all 40 episodes) | 39 | 933 + 1,041 |
| Pepper&Carrot, Korean | 33 | 203 + 480 |
| Pepper&Carrot, Chinese | 39 | 914 + 1,085 |
| OpenMantra, Japanese: five published manga series, professional English | 5 | 333 + 1,253 |
| OpenMantra, Chinese: the same manga in its professional Chinese translation | 5 | 334 + 1,258 |
| Business Scene Dialogue: conversations written in Japanese, five lines a page | 68 | 1,054 + 1,052 |

- **Splits:** a dev part to tune on, a held-out test part to confirm on.
- **What's missing:** no public set pairs Korean or Chinese comics with official English.
- **Licences:** OpenMantra (CC BY-NC 4.0) and BSD (CC BY-NC-SA 4.0) are fetched into `out/eval/` and never committed.
- **Text only:** only the translator differs between two runs.
- **Hy-MT2 is not repeatable:** two runs of the same code gave different English for 19% of the balloons. It
  samples, and the server's fixed seed doesn't make it repeat. So one run against one run is a noisy comparison.

**The code:** Hy-MT2's page request is now a function of its own (`translate.hy_translate`), so the benches call
the code the pipeline calls. It sends the same prompts as before: every one of the 102 prompts the three OCR'd
episodes make, page and one-block-at-a-time, compared with the server stubbed.

**Measured** on samples of the sets (4 chapters each, at most 15 pages; Hy-MT2 on the GPU, four chapters at a time):
- **The change:** greedy decoding (the likeliest token: temperature 0, top_k 1), and as background the last 3
  pages' source and English (at most 40 balloons, `translate.hy_background`) in place of the previous page's English.
- **Dev** (146 pages; judged blind, pair 1):

  | | errors | who | term | meaning |
  |---|---:|---:|---:|---:|
  | before | 112 | 39 | 35 | 38 |
  | the change | 87 | 36 | 22 | 29 |

  Chapters preferred: 9 to 2, with 7 ties. Every set had fewer or as many errors.
- **Held-out test** (193 pages; judged blind, pair 2):

  | | errors | who | term | meaning |
  |---|---:|---:|---:|---:|
  | before | 165 | 40 | 70 | 55 |
  | the change | 156 | 42 | 69 | 45 |

  Chapters preferred: 8 to 8, with 8 ties.
- **So the dev gain was mostly that sample's luck.** On new chapters the change is a little better (meaning errors
  55 → 45) and no worse elsewhere, within what one run against one can show.
- **chrF** (character n-grams against the references) moved within ±2.4 points on every set, in both splits:
  too coarse to decide this.
- **Speed:** 2.0 s a page before and after, one request at a time as the app runs.
- **Pages that break the JSON reply** and go one block at a time: 21 of 146 before, 17 after.
- **The biggest error class offline is `term`,** 69 of 156 on the test chapters after the change. Part of that is
  the bench: 39 of them are in `pc_cn` and `mantra_zh`, where the reference's names can't be read from the Chinese
  (Japanese readings, localised names).

**Names offline: a memory of the chapter's names, not built** (the owner, after the numbers).
- **Why it came up:** Hy-MT2 lists no names, so an offline chapter keeps no list of names and learns none.
- **What a memory could reach:** the dev chapters' 22 term errors (the change, pair 1) are of three kinds.
  - **3** are one name spelled two ways in a chapter (Tortillano / Tortilla, Kaoza / Kaosa). A memory fixes these.
  - **About 4** are a name read wrong the same way every time (Hereba for Hereva, Kayan Chili for Cayenne). A
    memory would lock these in.
  - **About 15** are a name or term translated as a word: Squirrel's End as "the end of the world", Rea as
    "real", the Technologist's Union as "a guild of artisans".
- **So a memory would fix about 1 term error in 7,** 3–6% of all errors. Most of the rest need a names glossary,
  which works offline (Hy-MT2's terminology mode: a 10-name glossary fixed every Pepper&Carrot name in
  "Translation with Hy-MT2-7B, local").
- **The miner tried, without a model:** a source string and a capitalised English name that keep appearing in
  the same balloons. On a run's output about half its pairs were junk ("That's", "Ten", "Hahaha", a whole phrase
  for "Chaos Witch"), and terminology mode forces whatever it is given.
- **The judge can't show such a gain:** it flags a wrong name on every use, consistent or not.

**Hy-MT2-30B-A3B, the family's larger model, dropped** (the owner: too slow to be the default, then "discard and
delete").
- **Fit:** the official GGUF (Q4_K_M, 18.2 GB) is bigger than the 16 GB card.
  - With the experts of its first 14 layers in system RAM, its working buffers didn't fit.
  - With 20, it loaded: 12.7 GB of VRAM, 12.3 GB of RAM still free.
- **Speed:** 6–7 tokens/s per request (the 7B does about 30). After 50 minutes it hadn't finished the 146-page
  sample the 7B did in 4, and some requests ran past the 5-minute limit three times. It was stopped and deleted,
  so its quality wasn't judged.

**The GPU during the runs** (`sys_log.sh`, 93 minutes): peak 282 W and a 99 °C junction; 61 seconds at 95 °C or
more, spread over the runs of four requests at once. No hang.

**The code review** (GPT-6.3 Astra, of the PR) found seven problems, each checked and fixed:
- **A dense chapter could stay untranslated.** 40 balloons of history have no bound in tokens: three dense pages
  could fill the server's 8192-token context on their own. The page then failed, and the one-block-at-a-time
  fallback sent the same history, so every block failed too, and the next page got the same history again. Now:
  - the history is also at most 3,000 characters, the newest kept (a CJK character is about a token);
  - a page request the server refuses sends its blocks without the chapter's history.
- **The benches skipped the guards production applies** (`fix_cjk`: English left with source characters is asked
  again, then stripped). In the measured runs, six Japanese quotation marks counted as errors against both
  versions of one episode. `eval_bench.py` now applies `fix_cjk` as `translate_page` does. The numbers above are
  from before this: raw output, the same for both arms.
- **The Korean set was thin.** Pepper&Carrot's Korean and English editions often give their text elements other
  ids, so 12 of 33 Korean chapters kept only their title line. Three of the eight held-out ties were such chapters.
  A chapter now needs at least 5 lines with an English element, and 60% of its lines. The sets are now: Korean
  15 chapters (199 + 444 lines); Japanese and Chinese 33 each (the wordless specials are out).
- **The offline guard only counted requests afterwards.** Now `context_bench.offline_guard` swaps the translator's
  DeepSeek request for one that stops the run before any request goes out, and a mistyped `BACKEND` stops it too.
- **A cut fetch looked complete**, so an episode could keep only its cover. Each language folder now gets its
  listing written once every file is there.
- **Pairs** now check that both runs have the same pages and lines.
- **The test** of the 3-page limit passed even without it. It now has short pages that the 40 balloons don't
  limit.

**Tests:** `tests/chapter_context_test.py`:
- Hy-MT2's background holds the earlier pages' source and English, the last 3 pages, at most 40 balloons and
  3,000 characters (newest kept);
- a refused page request: its blocks go without the history;
- `HY` earlier 0 gives the previous page's English, as before;
- requests are greedy, and the model card's sampling when `greedy` is off.

Scripts and data, git-ignored: `app/out/offline/` (the runs' scripts and logs, `prompt_regress.py`, `timing.py`),
`app/out/eval/` (the sets, runs, judge files and verdicts).

## Other languages than English (2026-12-14)

**The question** (the owner): translate into every language both translators support, DeepSeek and the offline
Hy-MT2, and offer it in the apps. This reverses the settled "Target language: always English".

**Which languages.** Hy-MT2-7B's model card lists 38: 33 languages, plus Tibetan, Kazakh, Mongolian, Uyghur and
Cantonese. DeepSeek writes all of them. Offered: English and 34 others (`languages.py`, `--to CODE`), 32 of them
with either translator and Kazakh and Mongolian with DeepSeek only (below).
- **Not offered:** Thai, Khmer and Burmese. They have no spaces between words, so a line can only break inside a
  word without a word splitter, and there isn't one. Nor Mongolian in its traditional (vertical) script: `mn` is
  Cyrillic.
- **English stays as it was:**
  - Its lettering is byte for byte the same: 33 pages of 5 finished jobs lettered by the old and new `letter.py`
    (images, layouts and console). Checked again on the final code.
  - Its prompts are word for word the same (`tests/languages_test.py`).
  - Its job names and `.en.cbz` are unchanged.

**Lettering.**
- **Latin and Cyrillic** (17 languages): Shantell Sans, already in `app/fonts` (OFL), at Bold with Informality 100,
  its hand-lettered look, in capitals as English is. Turkish keeps its dotted İ.
- **The other scripts:** Noto fonts (OFL), 56 MB, in `models.json` as the group `fonts` (pinned to a google/fonts
  commit, checksummed, downloaded by `setup.sh`):
  - Sans SC, TC, JP and KR;
  - Arabic (also Persian, Urdu and Uyghur) and Hebrew;
  - Devanagari (Hindi, Marathi), Bengali, Gujarati, Telugu and Tamil;
  - Serif Tibetan.
- **Coverage:** every language's font covers its sample line, in capitals and lower case, glyph by glyph.
- **Shaping:** Pillow's raqm (fribidi, harfbuzz) sets right-to-left text and shapes Arabic and the Indic
  scripts.
- **Line breaks:**
  - Chinese and Japanese break between characters. Closing marks and small kana stay with the character before,
    opening marks with the one after.
  - Tibetan breaks after its syllable marks.
  - Spaced languages hyphenate with their own pyphen dictionary.
- **Tamil is condensed.** Its long words had it lettered at 30 px where the others got about 43 px, and 7 balloons
  of 15 were tight. At Noto's width 75 and a leading of 1.35 it gets 35 px and 3 tight balloons, and it doesn't
  look cramped.

**Translation.**
- **DeepSeek:** a brief of its own for the other languages (`DS_OTHER`). English keeps its own (`DS_SYSTEM`).
- **Hy-MT2:** its prompt names the language.
- **Source characters in the output:** asked again only in scripts the target doesn't use. Japanese may keep kana
  and Han, Chinese Han, and Korean Hangul.
- **Names in a chapter:** found by their stem in inflected languages (Перцу for Перец), and inside a word in
  unspaced ones.
- **The names glossary is English only.** For another language it is left out (the run says so) and learns
  nothing.
- **A balloon already in the target language:**
  - Japanese and Korean pass through, as erased English does into English.
  - Chinese doesn't. The OCR reads Traditional as `zh` too, so Chinese into Chinese goes through the translator.
    On episode 34 into Chinese, DeepSeek changed 38 of 86 lines lightly: 么 to 吗, a 的 corrected to 得, a comma.
- **A job holds one language.** Each language is a job of its own (`fast-fr`), so a French translation never
  replaces the English one. A resume with another language starts the job over.

**Measured on pages** (DeepSeek; copies of finished jobs, read and erased once, translated and lettered again):
- **Coverage:** the 4 Korean Pepper&Carrot pages (`samples/color`, 15 balloons) went into all 34 languages.
  Episodes 35 (13 Japanese pages) and 34 (11 Chinese pages) went into 4 and 3 languages.
- **Results:**
  - Every run finished: no page failed and no balloon was left untranslated.
  - No balloon got its original text back: the translation always fitted.
  - 5 to 17 s per 4 pages (5 s: Korean into Korean, which passes through).
- **Sizes** (4 Korean pages): the chapter's text size, the median balloon's, and the balloons lettered smaller
  than the chapter (tight, of 15):

  | Language | size | median | tight | Language | size | median | tight |
  |---|---:|---:|---:|---|---:|---:|---:|
  | English | 46.3 | 43 | 0 | Chinese | 49.5 | 49 | 1 |
  | French | 43.5 | 41 | 0 | Traditional Chinese | 51.0 | 47 | 0 |
  | Spanish | 41.8 | 36 | 1 | Cantonese | 50.5 | 50 | 0 |
  | Portuguese | 43.5 | 40 | 1 | Japanese | 45.5 | 43 | 0 |
  | Italian | 41.8 | 37 | 2 | Korean (as read) | 47.3 | 48 | 1 |
  | German | 44.5 | 37 | 3 | Arabic | 46.3 | 44 | 0 |
  | Dutch | 43.3 | 41 | 1 | Persian | 45.8 | 41 | 2 |
  | Polish | 43.8 | 40 | 0 | Urdu | 44.8 | 42 | 0 |
  | Czech | 45.8 | 44 | 1 | Uyghur | 42.8 | 37 | 1 |
  | Turkish | 42.8 | 38 | 2 | Hebrew | 50.5 | 54 | 1 |
  | Vietnamese | 42.5 | 37 | 3 | Hindi | 47.8 | 47 | 0 |
  | Indonesian | 45.3 | 38 | 3 | Marathi | 45.3 | 43 | 0 |
  | Malay | 41.3 | 35 | 0 | Bengali | 46.5 | 42 | 0 |
  | Filipino | 42.5 | 36 | 2 | Gujarati | 48.8 | 43 | 0 |
  | Russian | 44.0 | 41 | 2 | Telugu | 44.3 | 40 | 0 |
  | Ukrainian | 45.3 | 42 | 2 | Tamil (condensed) | 41.8 | 35 | 3 |
  | Kazakh | 43.3 | 38 | 3 | Tibetan | 45.3 | 40 | 3 |
  | Mongolian | 41.5 | 37 | 2 | | | | |

- **Looked at, zoomed in on the balloons:** French, Russian, Vietnamese, Japanese, Chinese, Arabic, Hebrew, Hindi, Tamil and
  Tibetan.
  - Right to left is right, with the sentence's end mark on the left.
  - Conjuncts are shaped; Vietnamese stacks its marks; Tibetan breaks between syllables.

**Measured on text: chrF against Pepper&Carrot's own editions.**
- **The set:** `benchmarks/eval_bench.py fetch_to CODE`, the dev episodes with the CODE edition as the reference.
  French is the original; the Japanese, Korean and Chinese editions are translations of it.
- **The sample:** 2 chapters × 4 pages from each source edition: 24 pages (16 into Japanese, which has two
  sources).
- **The runs:** with `TO=CODE`, both translators on the same lines.
- **What chrF can tell:** it is a screen, not a verdict. Scores aren't comparable across target languages (their
  references differ, and Japanese counts characters). Within a language, it compares the two translators.

  | Into | DeepSeek | Hy-MT2 (offline) |
  |---|---:|---:|
  | English | 47.0 | 42.3 |
  | French | 48.5 | 41.7 |
  | German | 42.7 | 40.8 |
  | Spanish | 43.2 | 40.3 |
  | Russian | 37.0 | 37.3 |
  | Japanese | 16.5 | 19.3 |

  (Each is the mean of the source editions' scores.)
- **Both write every language cleanly:** no line was empty, and every line over 8 characters is in the target's
  script: Cyrillic in Russian, kana in Japanese (but one, in kanji only).
- **The gap between them is about what it is in English** (4.7 points): 6.8 in French, 1.9 in German and 2.9 in
  Spanish. In Russian there is none, and in Japanese Hy-MT2 scores higher.
- **Speed:** 24 pages in 29 to 51 s on the GPU (DeepSeek: about 9 s).
- **What it can't fix:** a name that a source edition translated. Korean renders Pepper as 후추, "pepper" the spice.
  It comes out Poivre (French), フッチュ (Japanese) and Хучу (Russian), where the editions say Pepper. In English,
  `--names` fixes that; for the other languages there is no glossary yet.

**Hy-MT2 into every language** (`eval_bench.py` with `TO=CODE` and `ANY_REF=1`, 1 chapter × 2 pages of each
source edition, 22 lines per language), checked for the script each language came back in and for every glyph against its font:
- **32 languages** came back in their own script, with every glyph in their font and no empty line. Chinese is
  Simplified (22 characters with a Simplified-only form, none Traditional); Traditional Chinese and Cantonese are
  Traditional (21 and 11, none Simplified).
- **Kazakh:** mostly in the Arabic script (465 letters to 312 Cyrillic), as Kazakh is written in China. Shantell Sans
  has no Arabic, so those letters would be dropped.
- **Mongolian:** in the traditional vertical script (892 letters to 32 Cyrillic), plus a few Kannada letters.
- **Naming the script doesn't fix it.** "Kazakh (Cyrillic script)" and "Kazakh in the Cyrillic alphabet" still came
  back 40% and 35% Arabic; "Mongolian (Cyrillic script)" and "Khalkha Mongolian in Cyrillic" 63% and 37%
  traditional.
- **So Kazakh and Mongolian are DeepSeek's only,** which wrote them in Cyrillic with every glyph drawn. Offline they
  are refused, with the reason, by the command, the pipeline, the runner and both apps (`Lang.offline`).
- **Tibetan:** a few stray Kannada letters (dropped; the letterer never draws a missing glyph) and full-width marks
  (drawn as their plain forms).
- **Through the pipeline** (the 4 Korean pages into French and into Arabic, Hy-MT2 on its own server as in
  production): 25 s each, nothing failed, the shortening step ran, nothing put back as the source.

**A system library: FriBiDi.** The venv's Pillow wheel has raqm and HarfBuzz, but loads FriBiDi from the system
(`/usr/lib/libfribidi.so.0`, the distro's `fribidi` package). Without it Pillow has no raqm.
- **Tested with FriBiDi hidden** (a private mount namespace):
  - Arabic, Persian, Urdu, Uyghur, Hebrew, the 6 Indian languages and Tibetan are refused, with the reason
    (`Lang.problem`): the pipeline exits 2 before any GPU work, and the apps say why.
  - The other 23 letter without raqm's options, and `languages_test` passes, skipping those 12 and saying so.
- **The one distro library this needs;** most desktop distros have it. `./setup.sh --check` says whether it is
  there.

**Checks of the outputs:**
- **Every glyph** of every page's text (all 30 DeepSeek page runs, after capitals) was checked against its font.
  - One Polish line held Hangul: the shortening step's shorter line had copied the source word in (`…LISTY GOŃCZE
    Z 이삼삼고곡!`). The letterer dropped the word, so the balloon read "wanted posters from!".
  - The shortening step now never takes a shorter line with source characters the longer one hadn't. This holds
    for English too, which had the same gap.
- **The fonts:** all twelve Noto fonts carry Latin letters, digits and the usual punctuation, so a Latin word or a
  number in an Arabic, Hebrew, Indian or Tibetan balloon is drawn.
- **English asks what it asked before:** the three OCR'd Pepper&Carrot jobs through `translate_page` (with the
  source-character retry) and `shorten_page`, both backends stubbed. That is 611 requests, and the prompts and
  scripts are identical to the code before this change.
- **Edit text** (`reletter.py`) in an Arabic and a Japanese job: the fix is lettered in the job's font and
  direction, into the page and the CBZ.
- **The fonts download** into an empty folder (13 files, 56 MB, 7 s), checksums verified.

**The code review** (GPT-6.3 Astra, of the PR) found 14 problems. Each was checked and fixed:
- **A translation could write over another chapter's original.** A raw named `ch.ja.cbz` (taken as a chapter: the
  app reads Japanese) is the Japanese translation's name for `ch.cbz` beside it. Translating `ch.cbz` would have
  written over it, and the web app's Remove would have deleted it with the upload.
  - The command, and both apps when adding and before starting, now refuse a translation that is another chapter's
    input, or the reverse (`chapters.file_clash`).
  - The web app never deletes another chapter's file.
- **Offline chosen, DeepSeek used.** Hy-MT2 chosen for Kazakh made the settings unusable, so the chapters not started
  yet kept their last settings, DeepSeek's, and Translate started them. In both apps such a chapter now never starts
  while the settings can't be used.
- **The runner retried settings it can't use forever.** A bad language, or bad JSON (which looped the same way
  before), kept the first file in the inbox and everything behind it. Now:
  - the file goes to `failed/`, with a report in `outbox/`;
  - a `runner.json` that can't be used stops the runner.
- **`translate.py` run on its own** used the glossary for another language and learned the French names into it, and
  took Kazakh offline. It now follows the pipeline's rules.
- **`translate.py --shorten`** asked for English on a French script. The shortening step now follows the page's own
  language.
- **Web Edit text across languages:**
  - A draft typed in one language's job could be lettered into another's.
  - The job and the CBZ were read apart, so a settings change in between could pair them wrongly.
  - Now the balloons carry their job, drafts and Letter again carry it too, and the server refuses another job's.
    The job and the CBZ are taken together.
- **Zero-width joiners** were dropped from Persian (می‌روی) and Indian text, changing the words' shapes. The shaped
  scripts keep them now; English drops them as before.
- **The shortening guard changes English** in the case it guards against (a shorter line that copied the source
  word in). It is kept as a fix, and AGENTS.md says so.
- **The runner's language jobs:** one work folder and one report for every language of a file, so French replaced
  English's report and the languages shared the 5 starts. Each language now has its own, and English's names are
  unchanged.
- **Hy-MT2's earlier pages** were labelled "original → English" when it was asked for French.
- **Names matched too loosely.** "Marie" was found in "marche", so a shorter line that lost her passed. Now:
  - a name counts at the start of a word in spaced languages (an ending allowed: Peppers);
  - anywhere in right-to-left and unspaced ones;
  - in Slavic languages also by a stem of at least 4 letters, in a word at most 2 letters longer (Перцу for Перец,
    not первый).
- **The bench could score French against English references.** It now runs only the sets with references in the
  target language (`ANY_REF=1` for a run that is only looked at), and `fetch_to` makes its folder.
- **`languages_test` failed without the Noto fonts.** It skips them now; tested with the fonts hidden.
- **Tibetan's last syllable,** without its mark, was split into letters, so a line could break inside it.

**A second look** (Astra re-checked the fixes): 6 were complete; 9 problems were left, each fixed:
- **An original could still be written over.**
  - "Translate again" did it on a chapter that showed as translated because a raw `ch.ja.cbz` was there. So did Edit
    text after a change of language. The app can't tell a raw from our translation by its name.
  - Our CBZs in another language than English now carry a ZIP comment, `s-translator CODE`; English's are untouched.
    An unmarked file where a translation into Japanese, Korean or Chinese would go is never written over:
    - the pipeline exits 2 before any GPU work;
    - `reletter.py` refuses, and both apps' Edit text says why;
    - the command skips it, even with `--force`;
    - both apps refuse the chapter when adding it.
  - Tested end to end: a Japanese run's CBZ is marked, Edit text keeps the mark, and an unmarked copy is refused,
    unchanged.
- **Offline chosen, DeepSeek used, another way.** In the desktop app, a chapter whose output would clash under the
  new settings kept all its old ones and started with them. In both apps a chapter not started yet now starts only
  with the current settings.
- **The runner could stop on a settings file:** `null` or `{"to": []}`. The types are checked now, and such a file
  goes to `failed/` like any other unusable one.
- **Drafts from before the fix,** without a job, are dropped. The fix count is kept only if the chapter still has
  the same job.
- **Names, again.** "Marie" is now matched only as a word of its own in French and most languages ("marier" no
  longer counts). Slavic endings are matched by stem: Марию, Анне, Перцу; not первый or Аннушка. The languages that
  join endings to a name (Kazakh, Mongolian, five Indian languages) take any ending.
- **Reports:** the runner picks an output name whose report is free too, so `ch.cbz` into Japanese and `ch.ja.cbz`
  into English no longer share `ch.ja.report.txt`.
- **The bench:**
  - `ANY_REF` counts only as `1`.
  - A run records the reference language of each set, and chrF doesn't score a set whose references are in
    another language than the run's.
- **`translate.py`** reads the glossary only once it knows the target is English.

**A third look** found 8 narrower cases, each fixed:
- **"Use the current settings" and Edit text didn't check for clashes,** so a marked translation that was also
  another chapter's input could be edited. Applying settings, Edit text and Letter again now refuse when
  `out_problem` finds anything.
- **A raw that turned up during a run** (minutes, in quality mode) would have been replaced at the end. The finished
  CBZ is now put in place with a hard link where no file is, which fails if one turned up meanwhile. An existing
  file is replaced only if it is ours. `reletter.py` does the same.
- **Names:**
  - Korean joins particles to a name (페퍼는), so Korean now takes endings.
  - A Slavic stem now has to be a capitalized word ending in a case ending: Вера is found in "Да, Вера, …" and Яна in
    "Яне", but "верно" no longer counts.
  - Tested on 25 cases in 10 languages.
- **A chapter that couldn't take the settings stayed blocked** after the clash was resolved. Translate now gives the
  settings again before starting. Tested in the desktop app: refused while a raw `ch1.ja.cbz` was there, started
  with Japanese once it was gone.
- **The runner:**
  - A resumed job could still take a report's name. A report is now written ("not finished yet") as soon as its
    name is chosen.
  - `"flux_steps": 3.0` passed the type check and then failed every start. Whole numbers only now.
- **The desktop app's fix count** is kept only if the chapter still has the job it was edited in.
- **The bench:** a set whose reference language isn't known (no `refs`, and no set file any more) isn't scored.

**A fourth look:** 3 of those fixes were complete. 7 problems were left, some brought in by the fixes; each is fixed:
- **The hard link could leave a second name on the published CBZ.** If removing the temp name failed (or the run
  crashed in between), the next run's write into that `.part` would have emptied the published file.
  - Publishing is now one step with Linux's `renameat2`: a rename that fails if a file turned up, or, where one is,
    a swap that is swapped back if the file isn't ours.
  - The writers always start a new temp file.
  - Only a file system without these renames (FAT, some network shares) falls back to a check and a rename, with a
    window of microseconds.
  - Tested: a new file, over ours, and refused over a raw (left as it was, our CBZ kept aside); no second name left
    on either.
- **Translate could drop English typed in the desktop viewer,** when retrying settings changed the chapter's job.
  It now keeps such a chapter's settings and says why it doesn't start. Tested offscreen: draft kept, nothing
  started.
- **Names:**
  - Two-word Russian names (Гарри Поттера) and Czech Marií were lost; they are matched word by word now.
  - A bare stem no longer counts (Ян is not Яна).
  - Korean took its particles only (페퍼에게, not 페퍼로니), changed again below.
  - Tested on 32 cases in 10 languages.
- **The runner:**
  - A job resumed from before reports were reserved claims its report's name now. If another file's report has
    taken that name, the job gets a new one. Tested with a stand-in pipeline.
  - A job refused for good (exit 2 or 5) gets its report instead of "not finished yet".
- **The bench** reads a set file only for a run that lacks its reference languages.

**A fifth look:** 2 of those fixes were complete. 7 problems were left, the worst brought in by the swap; each is
fixed:
- **A failed swap back could delete the raw.** The swap left it under the temp name, which the cleanup deletes.
  - Publishing now first renames our file to a staging name of its own (`.NAME.xxxxxxxx.incoming`), which no cleanup
    touches, so a raw swapped out sits there.
  - Our file is put back to its temp name only once the raw is safely back.
  - If swapping back fails, the raw stays under the staging name, and the error says so.
  - A ZIP that can't be read counts as not ours.
- **No unsafe fallback.** A file system without these renames (network shares mostly) now refuses: nothing is
  replaced, and the message asks for another output folder.
- **Desktop:** a chapter kept back by typed English after Translate again goes back to translated, so its page
  viewer can letter or undo the English.
- **The runner:**
  - A reservation now names its job (`job:` in the report), and a resumed job keeps its names only if they are its
    own. Another file of the same name can no longer have its translation written over.
  - A report that can't be read counts as someone else's.
  - A refused job's report says "refused" even when a file sits where its output would go.
- **Korean** goes back to taking any ending after a name (페퍼예요, 페퍼하고, 페퍼한테서 were missed by a list of
  particles). 페퍼로니 counts too: a name found where it isn't keeps a line long, while one missed could be lost.
- **Tested:**
  - publishing: new, over ours, refused over a raw, swap back failing (the raw kept), no such renames (nothing
    replaced);
  - the runner's same-name case and refusal report, with a stand-in pipeline;
  - the Korean forms.

**A sixth look** (before merging): 5 of those fixes were complete, and a last pass over the whole PR found 7
problems, each fixed:
- **The web app could still start a chapter online after offline was chosen.** Settings go to the PC 350 ms after a
  choice, and Translate went at once. Translate, and every action on a chapter, now first sends the settings just
  chosen. This was older than this PR, but it matters more now.
- **`pipeline.py` run by hand put every language in one job folder,** so a French run started over and deleted the
  English job (its CBZ and its fixes). Another language now gets a folder of its own, `out/jobs/NAME-CODE`; English's
  keeps its name.
- **A file that turned up between the two swaps** could have been taken for ours and deleted. What comes back from
  the swap back is now taken only if it is ours; otherwise it stays under the staging name. Tested with a file put
  there between the swaps.
- **Long names:**
  - The staging name is now short (`.s-translator-xxxxxxxx.incoming`).
  - A runner input whose report name wouldn't fit 255 bytes goes to `failed/`, with a report if one fits and a log
    line if not, instead of stalling the queue.
  - So does one whose name is at the limit.
- **Desktop:** a field being typed is captured before a change of settings drops it, so it is reported as dropped,
  never lost silently. A chapter refused for unusable settings with English typed goes back to translated too.
- **The runner:** a chapter settings file that can't be read goes to `failed/` like a bad one.
- **Messages:**
  - Publishing's errors now say where each file is, and are right in every case: the translation in its `.part`
    file, or in place with the other file under the staging name.
  - With `--private` they name no chapter.

**A seventh look** (the owner: one more round, then merge): 3 of those fixes were complete, and 8 problems were
left, each fixed:
- **The web app's settings, again.** A save the PC refused (a glossary that can't be used, sent with "offline") was
  taken as done, so Translate started with the settings before it. Two saves could also overlap.
  - Saves now go one after another.
  - A refused save keeps its choices, to be sent again.
  - Translate, Resume and Translate again start nothing until the settings are saved.
  - Stop no longer waits for them.
- **`pipeline.py`'s job folders:** an English `book-fr.cbz` and a French `book.cbz` shared `out/jobs/book-fr`. Other
  languages now have folders of their own, `out/jobs-fr/book`, which no name can reach.
- **The runner:**
  - Settings that two archives share and that can't be read stopped it, when moving them. Now settings that can't be
    moved stay where they are, and an archive that can't be moved is skipped until the runner starts again.
  - A name whose numbered translation (100 and up) would pass 255 bytes stalled it. Every candidate name is checked
    now, and one that doesn't fit gets a short one, `inbox file (N).CODE.cbz`.
- **A long name in another language:** "Traditional Chinese" made a 244-byte name pass 255 bytes and broke both apps'
  lists. Such a translation is refused, with the reason, when adding, following or applying settings, and by the
  command.
- **`--script` in another language than `--to`** was lettered and marked as the wrong language. It is refused now,
  before any job is touched.
- **`--private`:** a failure at publishing goes to the console, saying where each file is, and the last line names
  no file. Edit text's message no longer points at a temp file it deletes: the fix is saved, and Letter again puts it
  in.
- **Tested:**
  - the runner's long names, and archives sharing settings that can't be read, with `--once`;
  - the long-name refusal, and the `--script` refusal;
  - 95 checks in all.

**FriBiDi stays a distro library** (the owner, 2026-12-15): the one exception to "nothing from the distro" besides
the GPU driver and glibc.

**Not done:**
- The names glossary for other languages. It is English, so it needs a glossary per language.
- English text on the page (skipped as English) stays English.
- Thai, Khmer and Burmese.

**Tests:** `tests/languages_test.py`, no GPU and no network, about 3 s:
- all 35 languages lettered on a test page, in their fonts, with nothing left out;
- the line-breaking units, Tibetan, Turkish and right to left;
- the prompts per target, English word for word;
- the source-character checks per target;
- names by stem and inside words;
- job and file names, and which inputs look like earlier outputs;
- the shortening guard, in Polish and English;
- resume: a job only in its own language (exit 3), a job from before `--to` as English, a language that can't be
  lettered here (exit 2), and Kazakh and Mongolian refused offline;
- a system without FriBiDi (stubbed);
- from the review: stricter name matching, Hy-MT2's labels, shortening in the page's own language, the runner's job
  per language, Tibetan's last syllable, the joiners.

`tests/web_ui_test.py` picks a language in the web app. `tests/web_test.py` refuses a fix sent for another job. The
whole suite passes.

Scripts and data, git-ignored: `app/out/langs/` (the runs, the English lettering comparison, the sheets) and
`app/out/eval/` (the sets and runs).

## Other languages: a follow-up review (2026-12-15)

**What:** a code review of #9 made after it was merged, its fixes made in a cloud session without a venv (PR #10),
then tested here before merging.

**The fixes:**
- **Running the command again:** one of our own marked translations among the inputs (`*.ja.cbz` after a stop, or
  `--force *.cbz`) is skipped as an output (`languages.own_code`), not taken for a raw that would be written over. A
  raw named like the translation is still refused.
- **Lettering:**
  - Chinese and Japanese keep their order around brackets: `彼は「……」と黙った` had been lettered `彼は……」「と黙った`.
  - `々ゝゞヽヾヵヶゎ` and closing brackets never start a line, `——` stays whole, and a closing mark after a space stays
    with its word.
  - French `? ! : ; »` stay with the word before and `«` with the word after.
- **Publishing on exFAT, CIFS and NFS:**
  - A hard link stands in for the no-replace rename.
  - Where no swap is possible, the file there is moved aside, looked at, and put back unless it is ours.
  - `languages.probe` tries the output folder before any GPU work.
- **Refusals are said:** the pipeline prints `REFUSED: why` on the console (also with `--private`), and the command,
  both apps and the runner's report show it. The command and the runner check the language's font and FriBiDi first.
- **Translation:**
  - Chinese and Korean keep `・` and `ー`, and Korean keeps its Hanja.
  - A Han character the target's font lacks counts as left over, so it is asked again rather than dropped by the
    letterer.
  - A Japanese or Korean balloon passes through only when nothing in it is left over.
  - Names are found in more forms: Russian `-й/-ь`, Ukrainian `-єю`, Polish alternations (Agata, Agacie), Tamil and
    Telugu after a virama, Dutch `-s`, Indonesian and Malay `-lah/-nya`, and Arabic and Hebrew with vowel marks.
- **The runner:** reports keep their `job:` line, so a job run again keeps its names. A name that isn't UTF-8, or a
  settings file that can't be used, no longer stops it.
- **The web app** never takes, reads or sends a translation that is a link out of every `--browse` folder.
- **The apps' settings:**
  - The clash check resolves each path once per pass; it took seconds with a few hundred chapters waiting.
  - The desktop's language box ignores the wheel unless it has focus.

**Tested here** (the cloud session had no venv, and its desktop suite stopped at a D-Bus handoff there):
- **The suite:** all 37 test files pass. These include the desktop suite, `edit_test` on the real fixture job, both
  web tests, and the PR's `review_regression_test` and `review_settings_test`. The PR's `web_settings_queue_test.js`
  passes 5 of 5 with `node --test`.
- **English is unchanged:** lettering is byte for byte the same on the 33 pages of 5 jobs, and the prompts are
  identical (611 requests, both backends).
- **The desktop smoke test** ran offscreen: the real desktop app and `cli.py`, with the tests' fake pipeline.
  - A chapter already translated into English was translated again and stopped part-way.
  - Then the settings went to French with a French translation already beside it. The stopped chapter kept its own
    settings.
  - "Use for the selected chapters" showed it Already translated.
  - Translate started nothing.
  - The French CBZ was never written; neither was the English.
- **Edit text on a real Japanese job:** the page was lettered, the CBZ stayed marked and no temp file was left. An
  unmarked raw was refused, unchanged.

## Requirement: user-selectable modes

The app must let the user choose per job:

| Setting | Quality mode | Performance mode |
|---|---|---|
| Text over artwork | FLUX.2-klein on stable-diffusion.cpp, 4 steps, 768 px (~6 s/region) | LaMa (manga), <1 s/region |
| OCR | the same in both modes: CPT-flex for JA, PaddleOCR-VL for ZH/KO, plus Hayai's reading for DeepSeek (the 3-engine vote was dropped, 2026-11-07) | |
| Expected time, 50 B&W pages | ~10–15 min (estimate: FLUX was most of the old ~20–30 min and is now 2.9× faster) | ~3–5 min |

A middle setting (LaMa first, and FLUX only where LaMa's result fails a self-check) was measured and dropped: no
check tells LaMa's good fills from its blurred ones (see "Quality mode: can FLUX cost less?").

**Target language: always English** (decided 2026-11-06). There is no target-language setting; lettering is
always horizontal English in a comic font. The vertical CJK lettering in `letter.py` stayed in the bench only,
unused by the product; it was removed on 2026-11-12 as dead code.

**Source language: auto-detect by default** (decided 2026-11-06), with a manual override per job.
- **Detection:** Hayai, which reads JA/KO/ZH/EN, reads a sample of bubbles and the script decides: kana →
  Japanese, hangul → Korean, Han only → Chinese, Latin → English.
- **Mixed pages:** detection runs per bubble, so a Korean webtoon with Japanese sound effects routes each
  bubble to the right engine.
- **Routing:**
  - JA → CPT-flex, with Hayai's reading as the second reading (no vote: measured, it didn't improve the translations).
  - ZH / KO → PaddleOCR-VL 1.6, with Hayai instead when Paddle hard-fails (see the Korean test above);
    both readings go to the translator.
  - Japanese-only engines must never see Korean (they output garbage). Everything else
(detection, plain/paper/tag fills, translation, lettering) is the same in both modes.

## Fast mode quality and CPU cost (2026-12-15)

Comparison base: `4bb41ce`. These are CPU checks, not new chapter-wide ROCm timing or full-translation scores.
The app still uses the same OCR engines, translation models and normal request count.

- **Reader:** preserve horizontal dialogue and separate balloon lobes; retain the multilingual reading when
  CPT-flex is empty or a Latin-heavy line contains CJK letters. On eight fixed, manually annotated
  Pepper&Carrot balloons, shuffled line boxes with three glyph thresholds grouped 0/8 correctly on the base
  and 8/8 on the new reader at each threshold (22 lines; grouping alone, not OCR recognition).
  Archived OCR routing replay was identical on all 61 existing engine records (46 JA, 13 ZH, 2 KO).
- **Translation:** retain names and figures during shortening and remove only strongly corroborated
  overlapping duplicate reads. Offline Hy-MT2 retries only invalid lines in a structurally valid keyed
  reply. On 32 aligned checked-in source/English lines, stubbed clean inputs used identical requests and
  output. With one deliberate null in each of 32 runs, all repaired text matched while local completion
  calls fell from 584 to 64. No live model or paid request was used for this test.
- **Fast erasing:** pinned anime LaMa on CPU, 16 controlled text overlays on eight Pepper&Carrot pages
  (David Revoy, CC BY 4.0). The Fast v10 rerun reduced RGB MAE on the type and adjacent 16 px from
  27.701 to 13.510; 15 cases improved, one tied, and 5/6 false flat-card fills were fixed.
  Barely changed high-contrast ink pixels fell from 16,407 to 2,044 of 57,103. Overall rim MAE fell
  from 6.650 to 4.867; on the ten cases that used LaMa in both versions, rim MAE fell from 10.598
  to 6.811. No pixels changed outside the evaluation rim in these Latin cases.
  On the thumb crop, area MAE was 24.16 on main, 22.93 before v10 and 2.25 with v10.
  This is known-background reconstruction with fixed glyph cores and supplied punctuation labels,
  not end-to-end OCR or a subjective art score. See the [artwork report and reproduction commands](benchmarks/results/fast_art.md).
  A remaining Korean overlay on a smooth sky was missed when the fitted gradient's residual joined the
  whole local box to the glyph component. Fast mode now recovers that connected residual while a small,
  pre-dilation guard protects only directional residuals with an image-edge signal between non-glyph pixels.
  Multi-sided contours stay recoverable as text, including thick outlined em-dashes. Flat, card and balloon
  paths bypass this guard and keep the established 30% component-share rule, so recognized text remains the
  priority when structures cannot be separated safely. On the fixed
  16-case CJK transfer set, area MAE is 9.218, with 15 outputs matching and one improving by a fraction of a
  point. The exact Korean fixture `37p03-on-37p01-0` scored area MAE 1.523 with no strong overlay pixels stuck.
  CPU regressions cover the connected residual, touching black and coloured one-pixel bars in recovery,
  and ordinary rendered antialiased HELLO/I/counters/punctuation, real multiline text, outlined text and balloons.
- **Lettering quality:** on the previously reported demo, 5/5 translated name labels fit within their cards,
  with outside-face edits falling from 1,682 pixels to none across the five hand-annotated faces.
  Names kept their ink colour rather than taking colour from the frame. The test used the real CPU detection
  and erasing stack, with manually supplied text; it did not test translation accuracy. The nonredistributable
  demo image and its derivatives are not included. The repository test uses synthetic cards.
- **Unpack:** eight bundled 2481×3503 JPEGs went from a 1,260 ms CPU median to 28 ms, with identical
  page records and bytes. This does not accelerate OCR itself: upright, opaque JPEG/WebP pages simply no
  longer decode twice. Orientation, alpha and late PNG EXIF still take the normalization path. Broken JPEG
  data still leaves the original bytes intact in the output on fresh and resumed jobs.
- **Lettering CPU:** the nearest-box ownership map preserves OpenCV's distances and the earlier block's
  priority in exact ties. Ten fixed boxes on a 2481×3503 page: median 675→525 ms (−22%); process peak RSS
  through the kernel 241→142 MiB (−41%, not total chapter memory). Output labels are byte-exact after
  conversion to a common dtype. Two detector-derived public pages also gave identical owner labels.
  Both timing rows use the medians of six fresh subprocesses per arm (ABBA ×3), not a full chapter run.
  From `app/`: `.venv/bin/python -I benchmarks/fast_speed.py /path/to/4bb41ce/app 3`.


### Follow-up verification on recovered sources

- **Four real-page stages:** Fast rejects irrelevant detector masks before expanding them,
  narrows overlap checks for art erasures while keeping the same first matching region and
  inference crop, and shares the decoded glyph and balloon masks with the letterer.
  On two real Koharu outputs from bundled Pepper&Carrot pages, the number of expanded
  masks fell from 160 to 17 and from 160 to 37. The final 16 and 20 detections,
  scores, boxes and mask pixels were exact. Replaying only that postprocessor reduced
  measured CPU process peak RSS from 2,417 to 1,326 MiB. This is not GPU memory or a
  measurement of the detection model itself.
- **Lettering:** after setting the replacement text, restore an unreadable block's original
  pixels only within its own box and its share of the 6 px margin. In 176 paired controlled
  renders this removed 21,504 leftover source pixels across the 80 affected cases, while
  matching replacement layouts and leaving all 88 all-original controls exact. The fixtures
  vary gap, orientation, clipped strokes and drawing order; they do not estimate how often
  this occurs in real chapters. Tight same-text English fits and accent clipping are also covered.
- **Translation reply handling:** reject duplicate top-level keys, keep valid lines from
  intact partial replies, and distinguish typographic fractions and superscripts in numeric
  checks. With 47 normal replies the number of logical calls stayed 47. For 47 deliberate
  single-null replies with intact keys it fell from 1,188 to 94 with the same recovered text.
  For 93 corrupt duplicate-key replies, rejecting ambiguity used a more expensive fallback
  (1,233 to 2,374 logical calls) rather than silently choosing one value. These are mocks, not
  provider latency, fault rates or a measurement of semantic translation quality. No new
  model or production settings. Earlier local CPU attempts timed out; a separate bounded
  CPU smoke with the exact Hy-MT2-7B Q8_0 and llama.cpp b11429 completed two short,
  scripted Chinese/Korean pages in about 13–14 s each. Each used one valid keyed reply.
  Replaying both raw responses through main and this branch produced identical prompts and
  parsed English. See the [smoke inputs and outputs](benchmarks/results/fast_offline_smoke.json).
  This verifies the live local path for these cases, not a speed or translation-quality gain.
- **Undo and resume:** stale read or erase revisions invalidate dependent artifacts before
  a worker starts. Valid complete and partial resumes keep their existing results. Erased
  cache PNGs may use different lossless bytes, not different pixels. The desktop and HTTP
  Edit Text tests passed on a finished four-page Pepper&Carrot job with pinned CPU detection,
  Hayai fallback OCR, LaMa erasure and the bundled translation script. The desktop check
  exercised the edited-page-only write, retaining it on resume, undo and the unchanged
  machine script. This does not test the separate desktop single-instance socket launcher.
  A broader run of seven distinct bundled pages with captured reading and erasure stages
  gave byte-identical JPEGs and layouts at one and three workers. Resuming the three-worker
  job to change only the output format gave the same seven PNGs as a fresh PNG run and
  left all 108 stored input, read and erase files unchanged. No translation endpoint
  was called.
- **Test scope:** 46 standalone Python suites and five web-logic tests passed on Linux CPU.
  All 35 target languages in the lettering language check were exercised. On four newly
  captured public pages, all 24 native group records matched main. Deliberate full and
  partial detector splits in 27 cases recovered the original group/order in all 27
  (0 before); this measures recovery from those perturbations, not general reading accuracy.
  The two [CPU replays](benchmarks/results/fast_cpu_replay.md) hold model outputs fixed,
  and the [artwork report](benchmarks/results/fast_art.md) lists remaining misses.

## Fast mode review (2026-12-15)

On a synthetic page with three rows in one saved line, the new grouping split off the last row.
Edit text lost that row on export when the translation was empty. Moving all the crops with their
script block restores all three rows exactly in the CBZ. Both Edit text commands see the same box
(`tests/keep_source_test.py`).

On white paper a kept label two pixels from a blank box could give the box enough ink to accept
a phantom OCR reading. Erase revision 8 ignores the label as evidence in the padding. The blank
box now has an empty erase mask, and a real letter missed by the segmenter still erases in the
same position (`tests/erase_preserve_test.py`).

Both mocked translators could shorten 3千円 to 3円. The check now keeps tens, hundreds and
thousands in Japanese and Chinese, and in Korean amounts in won (`tests/translation_fidelity_test.py`).

## NVIDIA on Windows: a 6 GB card (2027-01-01)

Asked for by the owner: every model on an NVIDIA card, native Windows (`setup.cmd --backend=cuda`). Measured on a
laptop: RTX 4050 Laptop (6 GB, 55 W), i7-13620H, 15.6 GB RAM, Windows 11, driver 566.07. PyTorch 2.13.0+cu126,
llama.cpp b11429 and stable-diffusion.cpp f5df5f8, the CUDA 12 builds of the releases the CPU install uses. Pages:
`samples/color/pages` (K, Korean) and `samples/zh/pages` (C, Chinese), 2481×3503, one run each, offline (Hy-MT2-7B).

| | CPU | CUDA |
|---|---|---|
| setup's test page, one page of 725×1024, models loading included | 128.4 s | 24.8 s |
| K, 4 pages, fast, the whole run | 330.6 s | 108.7 s |
| ... Koharu, per page | 5.3 s | 1.1 s |
| ... glyph segmenter, per page | 32.0 s | 3.1 s |
| ... PaddleOCR-VL, per crop | 3.1 s | 0.5 s |
| ... translating and shortening | 71.5 s | 33.6 s |
| two pages of 19.5 MP, fast | | 81.8 s |
| 4 pages of text over artwork (K2, C3, and both resized), quality | | 189.8 s |
| ... FLUX, per region, 5 regions | | 17.3 s |

- **Same pictures, other readings.** K, CUDA against CPU: the glyph masks differ in 56 of 310,936 ink pixels, the
  erased pages in 5 pixels (by more than 8 levels). Of the 21 crops both boxed, 7 were read differently (6 by
  PaddleOCR-VL, 1 sound effect by Hayai), with neither clearly better; on the CPU one balloon's text was boxed twice.
- **Windows never says the card is full.** It moves what doesn't fit to system RAM: LaMa on a 2560 px crop reserved
  9.4 GB and took 11.0 to 12.5 s. About 5 of the 6 GB are free to begin with. `GpuLane` now caps PyTorch at the memory
  free when it starts, less 0.2 GB; PyTorch then gives back its spare blocks, and the same crop takes 3.2 s, in 3.9
  GB. Peaks: 4.2 GB on K and C, 4.4 GB at 19.5 MP.
- **TorchScript's out-of-memory error is a plain `RuntimeError`**, not `torch.OutOfMemoryError`. LaMa's fallback (that
  crop on the CPU) checks the message. No page here needed it; forced with a 1.9 GB ceiling, a 1536 px crop took 20 s.
- **Reading and erasing apart.** Under 12 GB, fast mode reads every page first, as quality mode does: PyTorch peaks at
  4 GB, and with PaddleOCR-VL's server beside its idle models the card already holds 3.7.
- **Every process is told the card is free.** sd-server fits FLUX (8.3 GB) to the card by itself, alone on it a region
  in 12 s (19 s for the first). Beside PyTorch it still planned with 5,075 MiB free, ran out encoding the prompt, and
  the region went to LaMa with exit code 0. It now gets `--max-vram`, what PyTorch leaves it less 0.4 GB, and PyTorch
  returns its spare blocks before each region; all 5 regions of the last run were FLUX's.
- **Hy-MT2-7B (8 GB) runs partly on the card** (`-ngl auto`), which it fills to 5.2 GB: 9 tokens/s.
- **Visual C++ runtime 14.30** (2021, what the laptop had) crashes llama-server and PyTorch at once, on the CPU
  backend too. `setup.cmd` now names the installed version. With 14.52 both run.
- Not measured: DeepSeek on this PC (no key), another NVIDIA card, a long chapter.

## Open items
1. Translation step (DeepSeek): per-block text from the automatic grouping, both OCR readings for ZH/KO, and
   a shorter rewrite for blocks flagged `tight`, with the space as a character budget. A one-word block
   ("...HUH?") is accepted as it is.
2. SFX: kept or skipped, not translated (decided).
3. Difficult black-and-white manga (dense pages, small fonts, screentone) not tested yet: no legal source
   found, pages from the user's own library needed.
4. ~~Panel borders erased along with a touching hollow SFX~~ fixed (see "Sound effects on paper").
5. ~~Chapter size across page resolutions~~ fixed (see the pipeline section).
6. ~~Three hard hangs under bursty GPU load; the third shows the GPU falling off the PCIe bus (see "Third
   hard hang").~~ Fixed: Vulkan compute was the trigger, and everything runs on ROCm (see "All on ROCm").
   One more hang since, on ROCm with the PC in use (2026-11-13, "Fifth hard hang"): cause not known.
7. ~~A sound effect the detector doesn't tag as onomatopoeia is erased and translated like dialogue~~ fixed
   for sound effects drawn as repetition (see "Sound effects the detector misses").
8. ~~Text on a card (name tags) is set larger than the card~~ fixed for detected closed card faces (see
   "Fast mode quality and CPU cost"). (Fixed: the balloon with a soft edge, "A balloon with a soft edge"; a name
   spelled two ways within a chapter and shortening that loses a name, "Names within a chapter".)
9. A line that fits nowhere keeps its original text without being offered to the shortening step ("A subtitle
   strip under a dark picture").
