"""LaMa must not see the text it erases. The eraser pads the crop up to a multiple of 256 by mirroring it; when the
mask was padded with zeros, a mirror image of the masked text stood unmasked in the padding and LaMa drew the
letters back as ghosts. Here: what is under the mask must not change the fill (and with a zero-padded mask it
does, so the check can fail). On the CPU, no GPU job, ~20 s. Run from app/:
  .venv/bin/python -I tests/lama_leak_test.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import erase  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    import torch
    erase.DEV = "cpu"  # (the eraser's device, read at every call)
    lama = erase.Lama(ROOT / "models/lama/anime-manga-big-lama.pt")
    # a 300x380 crop (padded by 212x132: the mirrored strips reach the text), soft colour with a few drawn lines,
    # and "text" in the middle: dark strokes under a mask a little wider than them
    h, w = 380, 300
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([200 + 30 * np.sin(xx / 40), 180 + 40 * np.cos(yy / 55), 150 + 0 * xx], -1).astype(np.uint8)
    rgb[::37, :] = 90
    mask = np.zeros((h, w), bool)
    mask[130:250, 120:180] = True
    text = rgb.copy()
    text[140:240:12, 130:170] = 20
    noise = rgb.copy()
    noise[mask] = np.random.default_rng(0).integers(0, 256, (int(mask.sum()), 3), dtype=np.uint8)
    a, b = lama(text, mask), lama(noise, mask)
    expect("the fill is the same whatever is under the mask", bool((a[mask] == b[mask]).all()))
    expect("outside the mask the picture is returned as it was", bool((a[~mask] == text[~mask]).all()))

    def zero_padded(img):  # as before the fix: the picture mirrored, the mask padded with zeros
        ph, pw = (256 - h % 256) % 256, (256 - w % 256) % 256
        it = torch.from_numpy(np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect").transpose(2, 0, 1)[None]
                              .astype(np.float32) / 255)
        mt = torch.from_numpy(np.pad(mask.astype(np.float32), ((0, ph), (0, pw)))[None, None])
        with torch.no_grad():
            return lama.m(it, mt)[0].permute(1, 2, 0).numpy()[:h, :w]
    leak = float(np.abs(zero_padded(text) - zero_padded(noise))[mask].max())
    expect(f"with a zero-padded mask it isn't (the fill moves by up to {255 * leak:.0f} levels): the check can fail",
           leak > 2 / 255)
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
