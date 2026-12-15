# What Fast erasing keeps and misses

Fast used to treat some thick outlines as flat signs. It then painted the letters the
colour of the outline, leaving a solid silhouette. Seven such cases now use LaMa.
They account for most of the drop in error; typical improvements are much smaller.

![Four erasing comparisons, including a missed Korean overlay](../../../docs/images/fast-art-proof.png)

Each test starts with a known 384 × 384 background. We score the full overlay including
its outline, plus a 16 px rim of surrounding art. **Area MAE** is the mean absolute
difference from the original in RGB levels (0–255, lower is better). Each case has equal
weight and the scoring region is independent of what the eraser chooses to paint.

| Overlays | Area MAE, base → Fast | Median paired reduction | Better / tied / worse | Rim alone, base → Fast |
|---|---:|---:|---:|---:|
| 16 Latin | 27.701 → 15.461 | 0.551 | 15 / 1 / 0 | 6.650 → 6.739 |
| 8 Chinese + 8 Korean | 17.553 → 11.837 | 0.388 | 15 / 1 / 0 | 6.387 → 6.178 |

- **Same inpainting method:** for cases using LaMa in both versions, area MAE fell
  from 15.399 to 14.878 (10 Latin) and 10.687 to 10.280 (13 Chinese/Korean).
  The overall Latin rim score rose slightly: a missed outline can leave its rim untouched.
- **Two ties, both misses:** `06p04-1` still treats the exclamation mark as a sign.
  In `37p03-on-37p01-0`, the smooth-sky gradient hides the letters from the ink selector.
  Neither version removes the Korean text. Even lower errors can conceal lost detail,
  like the finger in the third row.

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

Measured on CPU with PyTorch 2.13.0 and OpenCV 5.0.0.93. After the final queue and
contour edits, all 32 cases replayed with identical method choices, model inputs,
masks and deterministic stand-in composites versus the measured candidate.
This isolates erasing, not detection, OCR, translation, throughput or reader preference.

[**Pepper&Carrot**](https://www.peppercarrot.com/) by David Revoy, [episode 6](../../../samples/zh/LICENSE.txt)
and [episodes 31 and 37](../../../samples/color/LICENSE.txt), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Artwork cropped, lettering added or transferred, then erased. The comparison shows
centre crops from episodes 6 and 37 enlarged 2×, not the full scoring regions.
