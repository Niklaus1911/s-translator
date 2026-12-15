"""The OCR engines, by name: ENGINES[name]() loads one and returns a callable on a PIL image that gives its reading.

The pipeline reads with hayai, cpt-flex and paddle-vl-1.6 (ocr_route.py); the others are for benchmarks/ocr_bench.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def eng_manga_ocr():
    from manga_ocr import MangaOcr
    m = MangaOcr(pretrained_model_name_or_path=str(MODELS / "kha-white__manga-ocr-base"))
    return lambda im: m(im)


def eng_cpt_flex():
    from manga_ocr_cpt import MangaOcrCPT
    m = MangaOcrCPT(str(MODELS / "muscgab__manga-ocr-base-CPT-flex"), backend="plain")

    def f(im):
        return m(im)

    # CPT-flex already accepts a list of images and runs its encoder/decoder in
    # one batch.  Expose that API to ocr_route.reader, which otherwise falls
    # back to one model call per crop.  Keep the single-image callable for the
    # benchmark and the rest of the OCR engine interface.
    f.batch = m
    return f


def eng_nar_small():
    from manga_ocr_nar_small import MangaOcrNarSmall
    m = MangaOcrNarSmall("onnx", model_dir=str(MODELS / "muscgab__manga-ocr-nar-small"))
    return lambda im: m(im)


def eng_charspot():
    from manga_ocr_charspot_small import MangaOcrCharspotSmall
    m = MangaOcrCharspotSmall(model_dir=str(MODELS / "muscgab__manga-ocr-charspot-small"), backend="onnx")
    return lambda im: m(im)


def eng_hayai(patches=512, half=False):
    """The reading of one crop; .batch(crops) reads several in one call, about 4x faster per crop.
    In float32: the model's own choice on the GPU, fp16 (half=True), made a reading depend on the crops that shared
    its call (2 of 165 changed). In float32 the readings are the same alone or together, the same as fp16's alone,
    and it is about as fast (FINDINGS, "Speed: Hayai reads a page's crops together")."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = None if half and device == "cuda" else torch.float32
    from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast, Siglip2ImageProcessor, Siglip2VisionConfig
    d = str(MODELS / "JustANormalTinkerer__hayai-ocr-v2.5-nova")
    config = AutoConfig.from_pretrained(d, trust_remote_code=True, local_files_only=True)
    processor = MODELS / "google__siglip2-base-patch16-naflex"
    if processor.is_dir() or sys.platform == "win32":
        # Hayai otherwise makes its own Hub call for the vision config, even with local_files_only=True.
        config.vision_config = Siglip2VisionConfig.from_pretrained(str(processor), local_files_only=True)
        proc = Siglip2ImageProcessor.from_pretrained(str(processor), local_files_only=True)
    else:  # pre-existing Linux installs may have only the Hugging Face cache
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained("google/siglip2-base-patch16-naflex")
    model = AutoModel.from_pretrained(d, config=config, trust_remote_code=True, local_files_only=True).to(device).eval()
    tok = PreTrainedTokenizerFast.from_pretrained(d, local_files_only=True)

    def batch(ims):
        """The readings of several crops from one call (the model packs a ragged batch itself)."""
        x = proc(images=list(ims), max_num_patches=patches, return_tensors="pt").to(device)
        with torch.no_grad():
            return model.generate(pixel_values=x["pixel_values"], pixel_attention_mask=x["pixel_attention_mask"],
                                  spatial_shapes=x["spatial_shapes"], tokenizer=tok, max_new_tokens=128,
                                  repetition_penalty=1.0, dtype=dtype,
                                  use_cuda_graph=False)  # graph replay segfaults on ROCm

    def f(im):
        return batch([im])[0]
    f.batch = batch
    return f


def eng_baberu():
    import importlib.util
    d = MODELS / "genshiai-daichi__baberu-ocr"
    sys.path.insert(0, str(d))  # its inference.py imports sibling modules (reviewed: no network/exec)
    spec = importlib.util.spec_from_file_location("baberu_inference", d / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.BaberuOCR(str(d))
    return lambda im: m(im)


def eng_llama(port):
    """PaddleOCR-VL GGUF served by llama-server on localhost:<port>."""
    import base64
    import io
    import time
    import urllib.error
    import urllib.request
    from model_runtime import open_model_url

    def f(im):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        body = {"temperature": 0, "max_tokens": 256, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "OCR:"}]}]}
        for k in range(3):  # a dropped connection or a timeout is retried (the server may be busy or restarting)
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                with open_model_url(req, timeout=300 if sys.platform == "win32" else 120) as r:
                    return json.load(r)["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500 or k == 2:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if k == 2:
                    raise
            time.sleep(2 * (k + 1))
    return f


ENGINES = {
    "manga-ocr": eng_manga_ocr,
    "cpt-flex": eng_cpt_flex,
    "nar-small": eng_nar_small,
    "charspot": eng_charspot,
    "hayai": eng_hayai,
    "baberu": eng_baberu,
    "paddle-vl-1.6": lambda: eng_llama(8081),
    "paddle-vl-manga": lambda: eng_llama(8082),
}
