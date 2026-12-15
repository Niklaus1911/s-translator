"""Run the text/bubble detectors and the glyph segmenter on full pages; save overlays + JSON.

Usage: .venv/bin/python -I detect.py [page ...]   (default: every page in samples/demo/full)
Outputs: out/detect/<page>.jpg (overlay), out/detect/<page>.json, out/detect/<page>.glyphs.png
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no version check on the network when importing RF-DETR

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # standalone python -I detect.py on Windows
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
MODELS = ROOT / "models"
PAGES = Path(os.environ.get("PAGES_DIR") or ROOT.parent / "samples" / "demo" / "full")
OUT = OUT_ROOT / "detect"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

KOHARU_THR = {"text": 0.25, "onomatopoeia": 0.2, "bubble": 0.5, "panel": 0.5}


def lean_mask_postprocess():
    """RF-DETR's post-processing upsamples the masks of all num_select candidates to the full page as 32-bit
    floats before thresholding them: 5.6 GB on a 2481x3503 page, 11.7 GB on a 19.5 MP page (out of memory).
    Patched to upsample a few masks at a time and keep only the thresholded result (1 byte per pixel). Each mask
    is upsampled on its own either way, so the masks are identical. For Koharu, also do predict's
    score cut before resizing. A page with 20 hits needs 20 full-page masks, not all 160."""
    import torch.nn.functional as F
    from rfdetr.models import postprocess as pp
    from rfdetr.utilities import box_ops
    if getattr(pp.PostProcess, "_lean", False):
        return

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]
        out_masks = outputs.get("pred_masks", None)
        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2
        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), self.num_select, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]
        if out_masks is None:
            return [{"scores": s_, "labels": l_, "boxes": b_} for s_, l_, b_ in zip(scores, labels, boxes)]
        results = []
        for i in range(out_masks.shape[0]):
            k_idx, s, lab, box = topk_boxes[i], scores[i], labels[i], boxes[i]
            threshold = getattr(self, "_koharu_threshold", None)
            if threshold is not None:
                # RF-DETR.predict uses strict > after topk. Index once, preserving order and repeated
                # queries with distinct classes. Other PostProcess users still get all their masks.
                idx = torch.nonzero(s > threshold).flatten()
                k_idx, s, lab, box = (v.index_select(0, idx) for v in (k_idx, s, lab, box))
            masks_i = torch.gather(out_masks[i], 0, k_idx.unsqueeze(-1).unsqueeze(-1).repeat(
                1, out_masks.shape[-2], out_masks.shape[-1]))  # [K, Hm, Wm]
            h, w = (int(v) for v in target_sizes[i].tolist())
            up = torch.empty((masks_i.shape[0], 1, h, w), dtype=torch.bool, device=masks_i.device)
            step = 16
            for a in range(0, masks_i.shape[0], step):
                up[a:a + step] = F.interpolate(masks_i[a:a + step].unsqueeze(1), size=(h, w), mode="bilinear",
                                               align_corners=False) > 0.0
            results.append({"scores": s, "labels": lab, "boxes": box, "masks": up})
        return results
    pp.PostProcess.forward = forward
    pp.PostProcess._lean = True


def load_koharu():
    import warnings
    from rfdetr import RFDETRSeg2XLarge
    lean_mask_postprocess()
    from safetensors.torch import load_file
    names = ["text", "onomatopoeia", "bubble", "panel"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = RFDETRSeg2XLarge(pretrain_weights=None, resolution=1152, num_select=160, num_classes=4, device=DEV)
    m.model.model.load_state_dict(load_file(str(MODELS / "mayocream__koharu-layout-rfdetr-seg-2xl-1152/model.safetensors"),
                                            device="cpu"), strict=True)
    m.model.class_names = names
    threshold = min(KOHARU_THR.values())
    m.model.postprocess._koharu_threshold = threshold

    def run(im):
        det = m.predict(im, threshold=threshold)
        out = []
        for i in range(len(det)):
            cls = names[int(det.class_id[i])]
            if det.confidence[i] < KOHARU_THR[cls]:
                continue
            out.append({"cls": cls, "score": float(det.confidence[i]), "box": [float(v) for v in det.xyxy[i]],
                        "mask": det.mask[i] if det.mask is not None else None})
        return out
    return run


def load_ogkalu():
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    d = MODELS / "ogkalu__comic-text-and-bubble-detector"
    proc = RTDetrImageProcessor.from_pretrained(d, local_files_only=True)
    model = RTDetrV2ForObjectDetection.from_pretrained(d, local_files_only=True).to(DEV).eval()

    def run(im):
        x = proc(images=im, return_tensors="pt").to(DEV)
        with torch.no_grad():
            o = model(**x)
        r = proc.post_process_object_detection(o, target_sizes=torch.tensor([[im.height, im.width]]), threshold=0.3)[0]
        return [{"cls": model.config.id2label[int(l)], "score": float(s), "box": [float(v) for v in b]}
                for s, l, b in zip(r["scores"].cpu(), r["labels"].cpu(), r["boxes"].cpu())]
    return run


GLYPH_WEIGHTS = MODELS / "a-b-c-x-y-z__Manga-Text-Segmentation-2025/model.pth"


def glyph_net():
    """The same CPU network is the source of the PyTorch reader and the local DirectML export."""
    import segmentation_models_pytorch as smp
    import torch.nn as nn

    def bn_to_gn(module):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                c = child.num_features
                g = 8 if c >= 8 and c % 8 == 0 else next((i for i in range(min(c, 8), 1, -1) if c % i == 0), 1)
                setattr(module, name, nn.GroupNorm(g, c))
            else:
                bn_to_gn(child)

    net = smp.UnetPlusPlus(encoder_name="tu-efficientnetv2_rw_m", encoder_weights=None, in_channels=3, classes=1,
                           activation=None, decoder_attention_type="scse")
    bn_to_gn(net.decoder)
    sd = torch.load(GLYPH_WEIGHTS, map_location="cpu", weights_only=True)
    net.load_state_dict(sd)
    return net.eval()


def glyph_pytorch(device):
    net = glyph_net().to(device)

    def predict(tile):
        with torch.no_grad():
            return torch.sigmoid(net(torch.from_numpy(tile).to(device))).float().cpu().numpy()
    return predict


def glyph_pixels(im):
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    return (np.asarray(im.convert("RGB"), np.float32) / 255.0 - mean) / std


def load_glyphseg():
    if os.name == "nt":
        import dml_runtime
        if dml_runtime.requested():
            from export_glyph import ensure_model
            try:
                path = ensure_model(check=True)
            except (OSError, RuntimeError, ValueError) as e:
                raise dml_runtime.DirectMLError(f"Glyph model: {e}") from e
            return glyph_reader(dml_runtime.open_model("glyph", path, required_ops={"Conv"}))
    return glyph_reader(glyph_pytorch(DEV))


def glyph_reader(predict):
    """Both runtimes use the same reflection, overlap/averaging and final mask threshold. Never stretch a tile."""
    TILE, OV = 1024, 128

    def run(im):
        a = glyph_pixels(im)
        h, w = a.shape[:2]
        prob = np.zeros((h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        step = TILE - OV
        for y0 in range(0, max(h - OV, 1), step):
            for x0 in range(0, max(w - OV, 1), step):
                y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
                y0_, x0_ = max(0, y1 - TILE), max(0, x1 - TILE)
                tile = a[y0_:y1, x0_:x1]
                th, tw = tile.shape[:2]
                ph, pw = (32 - th % 32) % 32, (32 - tw % 32) % 32
                tile = np.pad(tile, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                p = predict(np.ascontiguousarray(tile.transpose(2, 0, 1))[None])[0, 0, :th, :tw]
                prob[y0_:y1, x0_:x1] += p
                weight[y0_:y1, x0_:x1] += 1
        return ((prob / np.maximum(weight, 1)) > 0.5).astype(np.uint8) * 255
    return run


COLORS = {"bubble": (0, 160, 255), "text": (255, 0, 0), "onomatopoeia": (255, 0, 255), "panel": (0, 200, 0),
          "text_bubble": (255, 120, 0), "text_free": (160, 0, 255)}


def overlay(im, kd, od, glyph):
    base = np.asarray(im.convert("RGB")).copy()
    tint = base.copy()
    tint[glyph > 0] = (255, 40, 40)
    base = cv2.addWeighted(base, 0.45, tint, 0.55, 0)
    left = Image.fromarray(base)
    right = left.copy()
    for img, dets, title in ((left, kd, "koharu rf-detr-seg"), (right, od, "ogkalu rt-detr-v2")):
        d = ImageDraw.Draw(img)
        lw = max(2, img.width // 400)
        for x in dets:
            if x["cls"] == "panel":
                continue
            d.rectangle(x["box"], outline=COLORS.get(x["cls"], (0, 0, 0)), width=lw)
            d.text((x["box"][0] + 3, x["box"][1] + 2), f"{x['cls'][:6]} {x['score']:.2f}", fill=COLORS.get(x["cls"]))
        d.text((10, 10), title, fill=(0, 0, 0))
    sheet = Image.new("RGB", (left.width * 2 + 10, left.height), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width + 10, 0))
    return sheet


def load_models():
    return load_koharu(), load_ogkalu(), load_glyphseg()


def detect_page(models, p, preview=True):
    """Detect one page (a path) and write out/detect/<stem>.{json,glyphs.png,masks.npz}; preview: also the
    overlay .jpg for looking at. Returns a one-line summary."""
    kor, ogk, seg = models
    OUT.mkdir(parents=True, exist_ok=True)
    with Image.open(p) as original:
        im = original.convert("RGB")
    t = time.time(); kd = kor(im); tk = time.time() - t
    t = time.time(); od = ogk(im); to = time.time() - t
    t = time.time(); gl = seg(im); tg = time.time() - t
    if preview:
        overlay(im, kd, od, gl).save(OUT / f"{p.stem}.jpg", quality=88)
    Image.fromarray(gl).save(OUT / f"{p.stem}.glyphs.png")
    masks = {}
    for i, x in enumerate(kd):
        if x.get("mask") is not None:
            masks[f"k{i}"] = x["mask"].astype(np.uint8)
            x["mask_id"] = f"k{i}"
        x.pop("mask", None)
    np.savez_compressed(OUT / f"{p.stem}.masks.npz", **masks)
    (OUT / f"{p.stem}.json").write_text(json.dumps({"page": p.name, "size": [im.width, im.height],
                                                    "koharu": kd, "ogkalu": od}, indent=1), encoding="utf-8")
    cnt = lambda ds: {c: sum(x["cls"] == c for x in ds) for c in sorted({x["cls"] for x in ds})}
    return f"{p.name:<26} koharu {cnt(kd)} ({tk:.1f}s) | ogkalu {cnt(od)} ({to:.1f}s) | glyphseg {tg:.1f}s"


def main(pages):
    t = time.time()
    models = load_models()
    print(f"models loaded in {time.time() - t:.1f}s")
    for p in pages:
        print(detect_page(models, p))


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(PAGES.iterdir())
    main(args)
