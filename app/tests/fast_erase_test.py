"""Fast inpainting: do not flatten a thick text outline to a solid blob, and don't blur clean art
all the way to the edge of LaMa's safety margin. CPU, no weights: a solid fill makes every mask
and blend error visible. For a real model comparison see benchmarks/fast_art.py.
Run from app/: .venv/bin/python -I tests/fast_erase_test.py
"""
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import erase  # noqa: E402

ART = np.random.default_rng(42).integers(65, 195, (182, 232, 3), dtype=np.uint8)


def solid(src, mask):
    return np.full_like(src, 250)


def text_case(text, size, stroke, colour, tag=False):
    """Same letters and detector box, on art with an outline or on a real close-fitting label."""
    opts = dict(xy=(116, 91), text=text, anchor="mm", font=ImageFont.truetype(
        str(ROOT / "fonts/DejaVuSans-Bold.ttf"), size))
    core = Image.new("L", (232, 182))
    ImageDraw.Draw(core).text(**opts, fill=255)
    g = np.asarray(core) > 127
    x, y, w, h = cv2.boundingRect(g.astype(np.uint8))
    page = Image.fromarray(ART)
    if tag:
        ImageDraw.Draw(page).rounded_rectangle(
            (x - stroke, y - stroke, x + w + stroke - 1, y + h + stroke - 1),
            radius=stroke if tag == "round" else 0, fill=colour)
    expected = np.asarray(page).copy()
    ImageDraw.Draw(page).text(**opts, fill=0, stroke_width=0 if tag else stroke, stroke_fill=colour)
    return np.asarray(page), g, [{"box_i": [x, y, x + w, y + h]}], expected


def outlines():
    for text, size, stroke, colour in (("M", 60, 8, "white"), ("88", 62, 10, (90, 150, 240))):
        src, g, boxes, bg = text_case(text, size, stroke, colour)
        out, mask, log = erase.ours(src, boxes, g, [], solid)
        ink = np.any(src != bg, axis=2)
        assert log[0]["method"] == "lama" and mask[ink].all()
        assert (out[ink] == 250).all() and np.array_equal(src[~mask], out[~mask])
        # The new routing belongs to Fast, not a change to the diffusion path.
        _, _, quality = erase.ours(src, boxes, g, [], solid, art_inpaint=solid)
        assert quality[0]["method"] == "card"
    print("  ok   white and coloured outlines removed whole by Fast; other erasers' routing unchanged")
    for tag in ("round", "rect"):
        for text, size in (("!", 58), ("M", 60), ("88", 62)):
            src, g, boxes, expected = text_case(text, size, 10, "white", tag)
            out, mask, log = erase.ours(src, boxes, g, [], solid)
            assert log[0]["method"] == "card" and np.array_equal(out, expected), (tag, text, log)
    print("  ok   actual rectangular and rounded tags stay intact, even around a single exclamation mark")

    # Preserve the old decision for an isolated mark. A wider, softer outline
    # can take several pixels to transition into art; require a genuine notch
    # rather than treating every close-fitting rounded label as a contour.
    for text, size, radius, tag in (("M", 60, 16, False), ("!", 58, 8, False), ("!", 58, 16, True)):
        _, g, boxes, _ = text_case(text, size, radius, "white", "round" if tag else False)
        layer = Image.new("L", (232, 182))
        draw = ImageDraw.Draw(layer)
        font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), size)
        if tag:
            x0, y0, x1, y1 = boxes[0]["box_i"]
            draw.rounded_rectangle((x0 - radius, y0 - radius, x1 + radius - 1, y1 + radius - 1),
                                   radius=radius, fill=255)
        else:
            draw.text((116, 91), text, font=font, anchor="mm", fill=255, stroke_width=radius, stroke_fill=255)
        a = cv2.GaussianBlur(np.asarray(layer), (0, 0), 0.7)[..., None].astype(np.float32) / 255
        plate = np.rint(ART * (1 - a) + 255 * a).astype(np.uint8)
        page = Image.fromarray(plate)
        ImageDraw.Draw(page).text((116, 91), text, font=font, anchor="mm", fill=0)
        src = np.asarray(page)
        out, mask, log = erase.ours(src, boxes, g, [], solid)
        if tag:
            assert log[0]["method"] == "card" and np.abs(out.astype(int) - plate).max() <= 1
        else:
            ink = np.any(src != ART, axis=2)
            strong = np.abs(src.astype(int) - ART).max(2) > 40
            assert log[0]["method"] == "lama" and mask[ink].all() and (out[strong] == 250).all()
    print("  ok   soft, thick outline removed; rounded label around punctuation preserved")


def compositing():
    g = np.zeros(ART.shape[:2], bool)
    g[56:92, 85:92] = True
    box = {"box_i": [85, 56, 92, 92]}
    src = ART.copy()
    src[g] = 0
    calls = []

    def spy(img, m):
        calls.append(m.copy())
        return solid(img, m)

    out, mask, log = erase.ours(src, [box], g, [], spy)
    assert log[0]["method"] == "lama" and len(calls) == 1
    assert np.array_equal(calls[0], erase.dilate(g, 16)) and np.array_equal(calls[0], mask)
    assert (out[erase.dilate(g, 12)] == 250).all() and np.array_equal(src[~mask], out[~mask])
    # On a straight edge the first three pixels ease from the source to the fill.
    ratio = (out[70, 69:73, 0].astype(float) - src[70, 69:73, 0]) / (250 - src[70, 69:73, 0])
    assert 0 < ratio[0] < ratio[1] < ratio[2] < ratio[3] == 1
    print("  ok   16 px inference margin unchanged, soft edge, no leak into glyphs or outside the mask")

    # The balloon's allowed area starts on the first column of the text: not an edge to fade.
    bubble = np.zeros_like(g)
    bubble[12:-12, 81:202] = True
    bubble_outline = np.zeros_like(g)
    bubble_outline[12:-12, 81:84] = True
    src[bubble_outline] = 25
    out, mask, log = erase.ours(src, [box], g, [bubble], solid)
    assert log[0]["in_bubble"] and not mask[~bubble].any() and not mask[bubble_outline].any()
    assert np.array_equal(out[bubble_outline], src[bubble_outline]) and (out[g] == 250).all()
    # Each letter lies in the other's safety margin. The stronger coverage wins in both orders.
    g[56:92, 106:113] = True
    src[g] = 0
    other = {"box_i": [106, 56, 113, 92]}
    for boxes in ([box, other], [other, box]):
        calls.clear()
        out, mask, log = erase.ours(src, boxes, g, [], spy)
        assert len(calls) == 2 and (out[g] == 250).all()
    print("  ok   overlapping masks and clipping to a balloon never soften the type itself")


def connected_gradient():
    # A fit can be good on the sampled ring while drifting across the text box. That makes the
    # residual connect the text to the whole box, so the component-share guard must recover only
    # the pixels close to the known glyph core.
    H, W = 180, 240
    y, x = np.mgrid[:H, :W]
    page = np.stack((60 + .06 * x + .02 * y,
                     120 + .08 * x + .05 * y,
                     160 + .10 * x + .05 * y), 2).clip(0, 255).astype(np.uint8)
    gradient = page.copy()
    glyph = np.zeros((H, W), bool)
    glyph[70:105, 95:102] = True
    page[glyph] = (240, 240, 240)
    artwork = np.zeros_like(glyph)
    artwork[70:105, 84:86] = True
    artwork[70:105, 111:117] = True
    page[artwork] = 0
    box = {"box_i": [84, 64, 130, 111]}
    calls = []

    def drifting_fit(rgb, ring, target):
        calls.append(target is ring)
        # The first call makes the fitted surface drift through the local box. The second call
        # still reports a clean sample, matching the acceptance checks in the real fitter.
        return (rgb[ring].copy() if target is ring else np.zeros((target.sum(), 3), np.uint8)), 0

    with patch.object(erase, "fit_gradient", drifting_fit):
        out, mask, log = erase.ours(page, [box], glyph, [], None)
    assert calls == [False, True]
    assert log[0]["method"] == "gradient" and mask[glyph].all()
    assert np.any(out[glyph] != page[glyph]) and (out[glyph] == 0).all()
    assert not mask[artwork].any() and np.array_equal(out[artwork], page[artwork])
    assert np.array_equal(out[~mask], page[~mask])
    print("  ok   a gradient residual that joins the box still keeps the glyph and its local margin")

    # Exercise the production gradient fitter. The dark bar is close enough to the
    # glyph to join the residual ink component, so protecting only non-ink pixels
    # would still paint it over.
    for name, draw_art in (
            ("touching", lambda p: p.__setitem__((slice(70, 105), slice(102, 104)), (3, 3, 3))),
            ("one-pixel", lambda p: p.__setitem__((slice(70, 105), slice(102, 103)), (3, 3, 3))),
            ("one-pixel-gap", lambda p: p.__setitem__((slice(70, 105), slice(103, 105)), (3, 3, 3))),
            ("diagonal", lambda p: [p.__setitem__((70 + i, 102 + i // 12), (3, 3, 3)) for i in range(24)])):
        candidate = gradient.copy()
        candidate[glyph] = (240, 240, 240)
        draw_art(candidate)
        artwork = np.any(candidate != gradient, 2) & ~glyph
        out, mask, log = erase.ours(candidate, [{"box_i": [90, 64, 115, 111]}], glyph, [], None)
        assert log[0]["method"] == "gradient" and np.any(out[glyph] != candidate[glyph])
        assert not mask[artwork].any() and np.array_equal(out[artwork], candidate[artwork]), name
        assert np.array_equal(out[~mask], candidate[~mask]), name
    print("  ok   production gradient path preserves touching, one-pixel-gap and diagonal artwork")

    # Saturated adjacent artwork can already be part of the fitted-gradient residual. It
    # still needs the same protection as a neutral black bar.
    candidate = gradient.copy()
    candidate[glyph] = (240, 240, 240)
    candidate[70:105, 102:104] = (220, 30, 35)
    artwork = np.any(candidate != gradient, 2) & ~glyph
    out, mask, log = erase.ours(candidate, [{"box_i": [90, 64, 115, 111]}], glyph, [], None)
    assert log[0]["method"] == "gradient" and mask[glyph].all()
    assert not mask[artwork].any() and np.array_equal(out[artwork], candidate[artwork])
    print("  ok   production gradient path preserves a saturated adjacent artwork bar")

    # Long, muted artwork may be close to the fitted surface and continue well beyond the
    # detector box. Its full component must survive, including the far end.
    candidate = gradient.copy()
    candidate[glyph] = (240, 240, 240)
    candidate[83:87, 102:145] = (150, 156, 162)
    artwork = np.any(candidate != gradient, 2) & ~glyph
    out, mask, log = erase.ours(candidate, [{"box_i": [90, 64, 120, 111]}], glyph, [], None)
    assert log[0]["method"] == "gradient" and not mask[artwork].any()
    assert np.array_equal(out[artwork], candidate[artwork])
    print("  ok   gradient path preserves the far end of a muted adjacent bar")

    # A soft drop shadow and a sky-coloured fringe are separate structures, even though
    # neither is dark or strongly saturated.
    candidate = gradient.copy()
    candidate[glyph] = (240, 240, 240)
    candidate[70:105, 103:106] = (198, 202, 208)
    candidate[68:71, 102:118] = (184, 196, 214)
    artwork = np.any(candidate != gradient, 2) & ~glyph
    out, mask, log = erase.ours(candidate, [{"box_i": [90, 64, 120, 111]}], glyph, [], None)
    assert log[0]["method"] == "gradient" and not mask[artwork].any()
    assert np.array_equal(out[artwork], candidate[artwork])
    print("  ok   gradient path preserves muted shadow and sky fringe artwork")

    # Flat paper keeps the established 30% component-share guard. The text contract takes
    # precedence when a touching structure cannot be separated safely.
    paper = np.full((H, W, 3), 245, np.uint8)
    paper[glyph] = (35, 35, 35)
    paper[70:105, 102:106] = (44, 112, 180)
    out, mask, log = erase.ours(paper, [{"box_i": [90, 64, 115, 111]}], glyph, [], None)
    assert log[0]["method"] == "flat" and mask[glyph].all() and np.all(out[glyph] == 245)
    print("  ok   flat-paper path keeps recognized text erasable")

    # A dark outline around a light em-dash is text ink. Its enclosing contour must not
    # trigger the adjacent-artwork guard.
    dash = np.zeros((H, W), bool)
    dash[84:90, 95:135] = True
    outlined = gradient.copy()
    outlined[dash] = (240, 240, 240)
    outline = erase.dilate(dash, 2) & ~dash
    outlined[outline] = (20, 20, 20)
    out, mask, log = erase.ours(outlined, [{"box_i": [90, 78, 140, 96]}], dash, [], None)
    assert log[0]["method"] == "gradient" and mask[outline].all() and mask[dash].all()
    assert (out[outline] != outlined[outline]).any()
    print("  ok   gradient path erases a dark outline around a light em-dash")

    # A shared contour around several separated glyph components is still text. Measuring
    # it against the whole line's bounding box used to preserve its side walls.
    multi = gradient.copy()
    multi_g = np.zeros((H, W), bool)
    multi_g[70:105, 90:97] = True
    multi_g[70:105, 105:112] = True
    multi_outline = erase.dilate(multi_g, 5) & ~multi_g
    multi[multi_g] = (240, 240, 240)
    multi[multi_outline] = (15, 20, 30)
    out, mask, log = erase.ours(multi, [{"box_i": [85, 64, 120, 111]}], multi_g, [], None)
    assert log[0]["method"] == "gradient" and mask[multi_g].all() and mask[multi_outline].all()
    assert np.array_equal(out[~mask], multi[~mask])
    print("  ok   gradient path erases a shared multi-glyph contour")


def merged_regions():
    # The first two overlap by exactly 80%. The third overlaps 9/12 of their union:
    # using the first mask's stale size (10) would incorrectly merge it too. The final
    # crop fits inside both groups; only the first may take it.
    pending = []
    for i, (left, right) in enumerate(((2, 12), (4, 14), (5, 17), (7, 13))):
        window = (slice(0, 3), slice(left - 1, right + 1))
        mask = np.zeros((3, right - left + 2), bool)
        mask[1, 1:-1] = True
        erase.queue_region(pending, (7, 18), window, mask, i)
        mask[:] = False  # the write mask can be clipped after queuing
    assert len(pending) == 2
    for (region, indices, area), left, expected in zip(pending, (2, 5), ([0, 1, 3], [2])):
        assert area == 12 == region.sum() and region[1, left:left + 12].all()
        assert indices == expected
    print("  ok   80% inclusive, union area updated and first matching region wins")


def ordinary_text_and_artwork():
    """Rendered text ink, outlines and counters stay erasable on ordinary fills."""
    H = W = 180
    page = np.full((H, W, 3), 245, np.uint8)
    font = ImageFont.truetype(str(ROOT / "fonts/DejaVuSans-Bold.ttf"), 38)
    for text in ("HELLO", "I", "OAB8", "!?", "HELLO\nWORLD"):
        layer = Image.new("L", (W, H))
        ImageDraw.Draw(layer).multiline_text((90, 90), text, font=font, anchor="mm",
                                             fill=255, spacing=2, align="center")
        alpha = np.asarray(layer)
        g = alpha > 127
        x, y, w, h = cv2.boundingRect(g.astype(np.uint8))
        src = page.copy()
        src = np.rint(page.astype(np.float32) * (1 - alpha[..., None] / 255)
                      + np.array((30, 30, 30), np.float32) * (alpha[..., None] / 255)).astype(np.uint8)
        out, mask, log = erase.ours(src, [{"box_i": [x, y, x + w, y + h]}], g, [], None)
        assert log[0]["method"] == "flat" and mask[g].all() and np.all(out[g] == 245), text
        assert np.array_equal(out[~mask], src[~mask]), text

    # A detected balloon uses the same text contract and may contain antialiased punctuation.
    bubble = np.zeros((H, W), bool)
    bubble[35:145, 25:155] = True
    layer = Image.new("L", (W, H))
    ImageDraw.Draw(layer).text((90, 90), "I?!", font=font, anchor="mm", fill=255, stroke_width=2,
                               stroke_fill=255)
    alpha = np.asarray(layer)
    g = alpha > 127
    src = page.copy()
    src = np.rint(src.astype(np.float32) * (1 - alpha[..., None] / 255)
                  + np.array((30, 30, 30), np.float32) * (alpha[..., None] / 255)).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(g.astype(np.uint8))
    out, mask, log = erase.ours(src, [{"box_i": [x, y, x + w, y + h]}], g, [bubble], None)
    assert log[0]["method"] == "flat" and mask[g].all() and np.all(out[g] == 245)
    print("  ok   antialiased HELLO, I, counters, punctuation, multiline outlines and balloon text erase")


def panels():
    # A straight black rule seven pixels past the type. The inference mask still
    # spans the rule, but the result must not alter it or anything on its far side.
    g = np.zeros(ART.shape[:2], bool)
    g[56:92, 85:92] = True
    src = ART.copy()
    src[g] = 0
    src[:, 99:102] = 0
    stop = np.zeros_like(g)
    stop[:, 99:] = True
    for i in range(4):
        pic, glyph, far = (np.rot90(a, i).copy() for a in (src, g, stop))
        x, y, w, h = cv2.boundingRect(glyph.astype(np.uint8))
        boxes = [{"box_i": [x, y, x + w, y + h]}]
        calls = []

        def spy(rgb, mask):
            calls.append(mask.copy())
            return solid(rgb, mask)

        out, mask, log = erase.ours(pic, boxes, glyph, [], spy)
        assert len(calls) == 1 and log[0]["method"] == "lama"
        assert np.array_equal(calls[0], erase.dilate(glyph, 16)) and calls[0][far].any()
        assert np.array_equal(mask, calls[0] & ~far) and np.array_equal(out[far], pic[far])
        assert (out[glyph] == 250).all() and np.array_equal(out[~mask], pic[~mask])
    print("  ok   panel rule protected on all four sides; inference mask still includes its full margin")

    # A thin mark that ends within the window, a wide shaded band, or a rule
    # passing through type is not a separator we can rely on.
    for kind in ("short", "wide", "inside", "touch", "overhang"):
        pic = src.copy()
        glyph = g.copy()
        box = [85, 56, 92, 92]
        if kind == "short":
            pic[:32, 99:102] = ART[:32, 99:102]
        elif kind == "wide":
            pic[:, 99:116] = 0
        elif kind == "inside":
            box[2] = 104
        elif kind == "touch":
            pic[:, 94:99] = 0
        else:
            glyph[86:90, 99:100] = True
        out, mask, _ = erase.ours(pic, [{"box_i": box}], glyph, [], solid)
        assert np.array_equal(mask, erase.dilate(glyph, 16)), kind
        assert (out[glyph] == 250).all()
    print("  ok   no cropping for partial, broad, overlapping or close marks")


if __name__ == "__main__":
    outlines()
    compositing()
    connected_gradient()
    merged_regions()
    ordinary_text_and_artwork()
    panels()
    print("all passed")
