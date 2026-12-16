# What Fast erasing keeps and misses

Fast used to treat some thick outlines as flat signs. It then painted the letters the
colour of the outline, leaving a solid silhouette. Seven such cases now use LaMa.
They account for most of the drop in error; typical improvements are much smaller.

![Four CPU erasing comparisons: v10 preserves the thumb outline; Korean sky text remains](../../../docs/images/fast-art-proof.png)

The image was generated from PR #11's output ([Fast v10 at e5694ae](https://github.com/Niklaus1911/s-translator/commit/e5694ae313d61e34382c33254593924d09f45f00)). All 32 cases were rerun with the original input artwork, glyph cores, LaMa weights and scoring regions. The benchmark supplies the known isolated punctuation labels to both arms; it does not run OCR. The comparison below is the historical v10 result.

The later mask safeguards were verified on the same 32 cases: all routes, printed
scores, and visible tiles in the proof reproduced. Relative to the v10 run, 18 full
outputs matched exactly; the other 14 differed by at most one RGB level at scattered pixels.

Each test starts with a known 384 × 384 background. We score the full overlay including
its outline, plus a 16 px rim of surrounding art. **Area MAE** is the mean absolute
difference from the original in RGB levels (0–255, lower is better). Each case has equal
weight and the scoring region is independent of what the eraser chooses to paint.

| Overlays | Area MAE, base → Fast | Median paired reduction | Better / tied / worse | Rim alone, base → Fast |
|---|---:|---:|---:|---:|
| 16 Latin | 27.701 → 13.510 | 0.551 | 15 / 1 / 0 | 6.650 → 4.867 |
| 8 Chinese + 8 Korean | 17.553 → 11.837 | 0.388 | 15 / 1 / 0 | 6.387 → 6.178 |

- **Same inpainting method:** area MAE for cases using LaMa in both versions was 15.399 → 11.755 (10 cases)
  for Latin and 10.687 → 10.280 (13 cases) for Chinese/Korean.
- **Thumb restored:** on the exact third-row fixture, `06p04-0`, main scored 24.16.
  The earlier Fast result scored 22.93; Fast v10 scored 2.25. The tighter mask
  keeps the outline visible. Relative to the earlier Fast evidence, v10 changed this case and `37p03-0`;
  of the other 30 results, 24 matched exactly, and 6 shifted by one RGB level at one pixel.
- **Two ties, both misses:** `06p04-1` still treats the exclamation mark as a sign.
  In `37p03-on-37p01-0`, the smooth-sky gradient hides the letters from the ink selector.
  Neither version removes the Korean text.

**Follow-up on the connected-gradient miss (2026-12-15):** the Fast eraser now recovers only fitted
residual components that contact the known glyph core. Before the eight-pixel write margin is built,
an explicit residual-component check removes elongated or oversized one- and two-sided artwork. Compact
outlines, counters, punctuation, multi-line contours and shared contours around separated glyphs remain
erasable. Flat and balloon fills keep the original component-share guard. On the same 16-case CJK transfer
set, area MAE is 9.220 and the exact Korean fixture `37p03-on-37p01-0` scores area MAE 1.547 with 7
strong overlay pixels stuck. The other 15 outputs match the preceding implementation. Synthetic CPU
probes cover one-pixel through thick, muted, saturated, soft, two-sided, vertical and corner artwork.

## Reproduce

From `app/`, with the base LaMa checkpoint installed and the base commit available:

```sh
mkdir -p out
git show 4bb41ce:app/erase.py > out/before.py
.venv/bin/python -I benchmarks/fast_art.py --before out/before.py
.venv/bin/python -I benchmarks/fast_art.py --set cjk --before out/before.py
```

The [runner](../fast_art.py) imports both erasers with the same current helpers and
checksum-verified weights. Only pass trusted Python to `--before`. It writes lossless
sheets and `scores.json` under `out/fast_art/{color,zh,cjk}/`. The first two folders
use font-rendered Latin text. The separate transfer set takes eight letter shapes or
lines from white balloons, resizes each onto two different crops and uses alpha > 127
as the glyph core. Outlines are synthetic (0–10 px). These are different crops from
the same eight pages, not new books or detector outputs.

Rerun on CPU with PyTorch 2.13.0+cpu and OpenCV 5.0.0. This measures erasing, not
detection, OCR, translation, chapter throughput or GPU performance. V10 can add
CPU work on eligible marks without a second inference call. The reviewed follow-up
raises the eraser revision to 10: an existing job with up-to-date reader results
keeps them, but resumes by erasing and translating again. Use a fresh job when comparing the
output without changing a cache.

[**Pepper&Carrot**](https://www.peppercarrot.com/) by David Revoy, [episode 6](../../../samples/zh/LICENSE.txt)
and [episodes 31 and 37](../../../samples/color/LICENSE.txt), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Artwork cropped, lettering added or transferred, then erased. The comparison shows
centre crops from episodes 6 and 37. The figure assembles exact centre 236 × 124
pixels of each benchmark panel at 2× nearest-neighbor enlargement, without retouching.
Scores refer to the full overlay and rim, not only the area visible in the figure.
