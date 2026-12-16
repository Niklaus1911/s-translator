"""Erase the source text of each page, region by region: LaMa, and over artwork the ERASE_ART eraser (lama | osor |
flux, FLUX.2-klein on stable-diffusion.cpp's sd-server; FLUX_STEPS=3 for its quicker setting).

Usage: .venv/bin/python -I erase.py [stem ...]
Needs out/detect/<stem>.{json,masks.npz,glyphs.png} from detect.py.
Writes out/erase/<stem>.ours.png and <stem>.regions.json (and .orig.png, .ours_<art>.png, .ours_mask.png to look at).
"""
import io
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")  # skip MIOpen's exhaustive per-shape kernel search on AMD
os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")  # PyTorch + HIP sd-server must not fill ROCm's 8 queues (pipeline.py)

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
# stable-diffusion.cpp built with HIP (ROCm) by build_servers.sh, installed by setup.sh: the Vulkan
# build hard-hung the PC (FINDINGS, "Later the same day"). SD_SERVER points at another binary (an A/B test).
sys.path.insert(0, str(ROOT))
import runtime_os  # noqa: E402
from model_runtime import executable, open_model_url, stop_server  # noqa: E402
from make_crops import merged_boxes  # noqa: E402

SD_SERVER = executable(ROOT, "sd-server", "SD_SERVER")
PAGES = Path(os.environ.get("PAGES_DIR") or ROOT.parent / "samples" / "demo" / "full")
DET = OUT_ROOT / "detect"
OUT = Path(os.environ.get("ERASE_OUT") or OUT_ROOT / "erase")  # ERASE_OUT: write a check run elsewhere
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def vram_free_gb():
    """Free VRAM on the card in GB (amdgpu sysfs), or None when it can't be read."""
    if os.name == "nt":
        return None  # the bundled Windows server runs on CPU
    for f in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
        try:
            total, used = int(f.read_text()), int((f.parent / "mem_info_vram_used").read_text())
            return (total - used) / 2**30
        except (OSError, ValueError):
            pass
    return None


def die_with_parent():
    """preexec_fn for a server this run starts: the kernel stops it when this process dies, even by SIGKILL or a
    crash, so it can't stay behind holding VRAM (PR_SET_PDEATHSIG). SIGKILL: a server still loading its model
    may ignore SIGTERM (llama-server did), and it keeps nothing."""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)


# ------------------------------------------------------------------ LaMa (TorchScript)
class Lama:
    def __init__(self, path):
        # TorchScript's default (profiling) executor re-optimizes the model for every new input shape: up to 13 s
        # per new crop size on the RX 6800 XT, and crop sizes vary per region. The legacy executor takes ~3 s
        # for a new size and ~0.04 s for a repeated one. Output: deterministic, and at most 1 level off the
        # profiling executor's on a handful of pixels (float rounding; 23 px over 7 pages). The setting is per
        # process and only affects TorchScript models; LaMa is the only one in the pipeline.
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
        self.m = torch.jit.load(str(path), map_location=DEV).eval()

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """rgb HxWx3 uint8, mask HxW bool -> inpainted HxWx3 uint8 (same size). fp32 only (fp16 darkens)."""
        h, w = mask.shape
        q = 256 if max(h, w) <= 2048 else 8  # bucket shapes so AMD's kernel cache gets reused
        ph, pw = (q - h % q) % q, (q - w % q) % q
        img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        # the mask is mirrored like the picture. Padded with zeros it left a mirror image of the text in plain view
        # beside the hole, and LaMa drew the letters back from it (ghosts; 14 of 18 fills on a test page changed
        # with the pixels they were to replace: FINDINGS, "LaMa saw the text it was erasing")
        msk = np.pad(mask.astype(np.float32), ((0, ph), (0, pw)), mode="reflect")
        it = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32) / 255).to(DEV)
        mt = torch.from_numpy(msk[None, None]).to(DEV)
        with torch.no_grad():
            out = self.m(it, mt)[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip(out[:h, :w] * 255 + 0.5, 0, 255).astype(np.uint8)


class FluxSdcpp:
    """FLUX.2-klein-4B on stable-diffusion.cpp's server (HIP build, SD_SERVER; Q8 GGUF): the default FLUX runtime.
    Same output as the benchmarked sd-cli run (bit-identical on a test case; LPIPS 0.182 vs 0.180 for PyTorch
    on the 27-case benchmark). 4 steps at 768 px, ~6 s per region warm. 3 steps are the quicker setting the owner
    can choose (--flux-steps 3): 20% less time and the same scores, but a small mark beside the text smeared on a
    real page. Measured and not offered: 2 steps (fine texture lost) and a smaller picture (lower scores).
    FINDINGS, "Quality mode: can FLUX cost less?".
    The server keeps the models loaded (8.3 GB VRAM).
    By default each run starts its own server on a free port when the first region over artwork needs it, and
    stops it at exit, so no other run can take it away mid-job; if it cannot start, LaMa takes over. SDCPP_URL points at a server managed elsewhere (shared, never stopped here); it must have
    been started with the same three model files. (PyTorch FLUX in diffusers hard-hung this PC once: removed.)"""
    PROMPT = "remove all text"  # longer "reconstruct the background" prompts make FLUX invent scenery
    NEEDS_GB = 11.0  # sd-server's peak while generating: 8.3 GB of models plus its working buffers (measured)

    def __init__(self, steps=4, side=768, timeout=None):
        # nothing starts here: the server (8.3 GB VRAM, ~15-20 s) starts on the first region over artwork, so a run
        # whose pages have none (flat balloons only, most B&W pages) never pays for it
        self.steps, self.side = steps, side
        self.timeout = timeout if timeout is not None else (1800 if os.name == "nt" else 180)
        self.proc, self.log, self.url, self.broken = None, None, None, None

    def _ensure(self):
        """Start (or reach) the server for the first region that needs it. A server that cannot start (no VRAM
        left because another run holds one, a missing model) is remembered as broken: every later region then
        falls back to LaMa at once instead of waiting for a start that would fail again."""
        if self.broken:
            raise RuntimeError(self.broken)
        if self.url is not None:
            return
        try:
            self._start()
        except Exception as e:
            started = self.proc is not None  # only a server this run started has a log worth showing
            self.close()
            self.url, self.broken = None, f"FLUX unavailable ({e})"
            tail = ""
            if started and (OUT / "sdcpp_server.log").exists():
                tail = " | ".join((OUT / "sdcpp_server.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:])
            print(f"  ! {self.broken}; LaMa erases text over art for the rest of this run. {tail[:400]}")
            raise RuntimeError(self.broken)

    def _start(self):
        import atexit
        import socket
        import subprocess
        if os.environ.get("SDCPP_URL"):  # a server managed elsewhere: use it, never start or stop it
            self.url = os.environ["SDCPP_URL"].rstrip("/")
            if not self._ready():
                raise RuntimeError(f"no sd-server ready at {self.url}")
            return
        free = vram_free_gb()
        if free is not None and free < self.NEEDS_GB:  # FLUX beside a full card is how VRAM ran out before
            raise RuntimeError(f"only {free:.1f} GB of VRAM free, FLUX needs ~{self.NEEDS_GB:.0f}")
        with socket.socket() as sk:  # a free port of our own: a server on a shared port could be another run's
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        m = ROOT / "models/sdcpp"
        cmd = [SD_SERVER, "--listen-ip", "127.0.0.1", "--listen-port", str(port),
               "--diffusion-model", str(m / "flux-2-klein-4b-Q8_0.gguf"), "--llm", str(m / "Qwen3-4B-Q8_0.gguf"),
               "--vae", str(m / "full_encoder_small_decoder.safetensors")]
        OUT.mkdir(parents=True, exist_ok=True)
        self.log = open(OUT / "sdcpp_server.log", "wb")
        from rocm_env import server_env  # PyTorch's ROCm from the venv, not the distro's
        self.proc = runtime_os.popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, preexec_fn=die_with_parent,
                                     env=server_env(SD_SERVER))
        atexit.register(self.close)
        t = time.monotonic()
        while not self._ready():
            if self.proc.poll() is not None:
                raise RuntimeError(f"sd-server exited with code {self.proc.returncode}")
            if time.monotonic() - t > 300:
                raise RuntimeError("sd-server did not become ready within 300 s")
            time.sleep(1)

    def _call(self, method, path, data=None):
        import urllib.request
        req = urllib.request.Request(self.url + path, data=json.dumps(data).encode() if data is not None else None,
                                     method=method, headers={"Content-Type": "application/json"})
        with open_model_url(req, timeout=60) as r:
            return json.load(r)

    def _ready(self):
        try:
            return self._call("GET", "/sdcpp/v1/models/status").get("state") == "ready"
        except Exception:
            return False

    def close(self):
        import atexit
        atexit.unregister(self.close)
        try:
            stop_server(self.proc)
        finally:
            if self.log is not None:
                self.log.close()
            self.proc = self.log = self.url = None

    def __call__(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import base64
        import io
        self._ensure()

        def b64(im):
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()
        h, w = mask.shape
        s = self.side / max(h, w)
        W, H = max(16, int(round(w * s / 16)) * 16), max(16, int(round(h * s / 16)) * 16)
        im = Image.fromarray(rgb).resize((W, H), Image.LANCZOS)
        mk = Image.fromarray(mask.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
        body = {"prompt": self.PROMPT, "width": W, "height": H, "strength": 1.0, "seed": 0, "batch_count": 1,
                "init_image": b64(im), "mask_image": b64(mk), "ref_images": [b64(im)], "output_format": "png",
                "sample_params": {"sample_method": "euler", "sample_steps": self.steps, "guidance": {"txt_cfg": 1.0}}}
        job = self._call("POST", "/sdcpp/v1/img_gen", body)
        t = time.monotonic()
        while True:
            j = self._call("GET", f"/sdcpp/v1/jobs/{job['id']}")
            if j["status"] == "completed":
                break
            if j["status"] in ("failed", "cancelled"):
                raise RuntimeError(f"sd.cpp job {j['status']}: {j.get('error')}")
            if time.monotonic() - t > self.timeout:
                try:
                    self._call("POST", f"/sdcpp/v1/jobs/{job['id']}/cancel", {})
                except Exception:
                    pass
                raise TimeoutError(f"sd.cpp job took over {self.timeout} s")
            time.sleep(0.2)
        res = Image.open(io.BytesIO(base64.b64decode(j["result"]["images"][0]["b64_json"]))).convert("RGB")
        return np.asarray(res.resize((w, h), Image.LANCZOS))


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.copy()


# ------------------------------------------------------------------ erasing, region by region
def ring_stats(rgb, m, allowed, width=4):
    ring = dilate(m, width) & ~m & allowed
    px = rgb[ring].astype(np.float32)
    if len(px) < 30:
        return ring, None, 1e9
    return ring, np.median(px, 0), float(px.std(0).max())


def fit_gradient(rgb, ring, target):
    """Quadratic per-channel surface fitted on ring pixels; returns (fill for target pixels, residual rms)."""
    ys, xs = np.nonzero(ring)
    if len(xs) < 60:
        return None, 1e9
    def design(x, y):
        x = x.astype(np.float64); y = y.astype(np.float64)
        cx, cy, sc = xs.mean(), ys.mean(), max(np.ptp(xs), np.ptp(ys), 1)
        x, y = (x - cx) / sc, (y - cy) / sc
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    A = design(xs, ys)
    vals = rgb[ys, xs].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
    rms = float(np.sqrt(((A @ coef - vals) ** 2).mean(0)).max())
    ty, tx = np.nonzero(target)
    return np.clip(np.rint(design(tx, ty) @ coef), 0, 255).astype(np.uint8), rms


def repair_bubble(bub, g, img, grow=12):
    """The detector's balloon mask can stop short of the balloon's own text: a balloon that opens into the white
    page margin gets an edge guessed through the last line, and an "!" can be left out as a hole. The balloon
    is grown back over its text, but only through balloon-coloured pixels and the text's own strokes, starting
    from the detected shape: an outline, a neighbouring balloon or the art beyond it is never crossed."""
    from scipy.ndimage import binary_fill_holes
    inner = bub & ~dilate(g, 3)
    if inner.sum() < 50 or not g.any():
        return bub
    col = np.median(img[inner], 0).astype(np.float32)
    like = np.abs(img.astype(np.float32) - col).max(2) < 40
    # off-colour marks that are mostly glyph are the text's strokes; the rest (outline, art) are walls
    n, lab = cv2.connectedComponents((~like).astype(np.uint8), connectivity=8)
    cnt = np.bincount(lab.ravel(), minlength=n)
    hit = np.bincount(lab[dilate(g, 1)].ravel(), minlength=n)
    strokes = np.isin(lab, np.nonzero((hit >= 0.5 * cnt) & (np.arange(n) > 0))[0])
    cand = bub | (dilate(g, grow) & (like | strokes))
    n2, lab2 = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    keep = np.unique(lab2[bub])
    return binary_fill_holes(np.isin(lab2, keep[keep > 0]))


def card_outline(delta, holes):
    """A thick outline clipped to the detector box can look like a solid label. Look
    outside too: its colour follows the letters for a few pixels, then falls off on
    all sides. Only extend the sharp-edge rule when the silhouette has a real notch."""
    if not holes.any():
        return None
    d = cv2.distanceTransform((~holes).astype(np.uint8), cv2.DIST_L2, 5)
    rings = np.rint(d).astype(np.int32)
    counts = np.bincount(rings.ravel(), minlength=21)
    share = np.bincount(rings[delta < 10], minlength=len(counts)) / np.maximum(counts, 1)
    # Distance 1 can be antialiased. A contiguous run from 2 through at least 4
    # must be near-solid, followed by a sharp drop within a few pixels.
    radius = next((i - 1 for i in range(2, 17) if share[i] < 0.9), 16)
    edge = next((i for i in range(6, radius + 5) if counts[i] and share[i] <= 0.1), None)
    if radius < 4 or edge is None:
        return None
    x, y, w, h = cv2.boundingRect(holes.astype(np.uint8))
    if min(x, y, holes.shape[1] - x - w, holes.shape[0] - y - h) <= edge:
        return None  # can't see the whole contour
    # Keep the original test for outlines up to 12 px with a drop within 2 px.
    # For thicker or softer edges, don't let disconnected matching specks inflate
    # the convex hull of a rounded tag, or a few missing pixels count as a notch.
    extended = edge > min(radius, 12) + 2
    obj = (delta < 28) | holes
    local = obj & (d <= edge)
    if extended:
        _, lab = cv2.connectedComponents(local.astype(np.uint8))
        local = np.isin(lab, np.unique(lab[holes]))
    hull = cv2.convexHull(cv2.findNonZero(local.astype(np.uint8)))
    inside = cv2.fillConvexPoly(np.zeros_like(rings, np.uint8), hull, 1) > 0
    if obj[inside].mean() >= 0.98:
        return None
    if extended and not cv2.erode((inside & ~obj).astype(np.uint8), disk(1)).any():
        return None
    return d <= edge


def respect_panels(mask, gray, glyph, box):
    """Don't publish LaMa's safety margin across a straight black panel rule. Only
    trust an uninterrupted thin dark stripe across the entire local window, with
    lighter art on both sides, clear of the detector box and all selected ink.
    This clips the *write* mask, never the inference mask or its colour context."""
    x0, y0, x1, y1 = box
    for view, pixels, ink, lo, hi in ((mask, gray, glyph, x0, x1), (mask.T, gray.T, glyph.T, y0, y1)):
        if pixels.shape[0] < 64:
            continue
        # At least 16 px of clear run at each end of the text. This rules out
        # long strokes and the clipped corner of a close-fitting outlined tag.
        occupied = np.flatnonzero(ink.any(1))
        if not len(occupied) or occupied[0] < 16 or occupied[-1] + 16 >= pixels.shape[0]:
            continue
        dark = pixels.max(0) < 32
        if not dark.any():
            continue
        for left, right in np.flatnonzero(np.diff(np.r_[False, dark, False])).reshape(-1, 2):
            if right - left > 8 or left < 2 or right + 2 > len(dark):
                continue
            if min(np.median(pixels[:, left - 2]), np.median(pixels[:, right + 1])) < 64:
                continue
            if right <= lo - 3 and not ink[:, :right + 3].any():
                view[:, :right] = False
            if left >= hi + 3 and not ink[:, left - 3:].any():
                view[:, left:] = False


def punctuation_pair(glyph):
    """One compact body with a plausible detached dot directly below it."""
    x, y, w, h = cv2.boundingRect(glyph.astype(np.uint8))
    if not (24 <= h <= 104 and 6 <= w <= 0.85 * h):
        return False
    n, _, stats, centres = cv2.connectedComponentsWithStats(
        glyph[y:y + h, x:x + w].astype(np.uint8), connectivity=8)
    if n != 3:
        return False
    top, dot = sorted((1, 2), key=lambda i: stats[i, cv2.CC_STAT_TOP])
    _, ay, aw, ah, area = stats[top]
    _, dy, dw, dh, da = stats[dot]
    return (ay + ah < dy and 0.08 <= da / area <= 0.38
            and 0.65 <= dw / dh <= 1.5 and abs(centres[dot, 0] - centres[top, 0]) <= 0.32 * aw)


def offset_contour(img, glyph, tight):
    """Match the direction of visible colour edges against translated ink contours.

    The copied contour can be faint, blurred, and a different colour on each
    side of the mark. Ignore the actual ink when smoothing the artwork, and
    cap gradients so a few strong drawn edges cannot win the correlation.
    """
    radius, margin = 16, 5
    x, y, w, h = cv2.boundingRect(glyph.astype(np.uint8))
    pad = radius + margin
    if min(x, y, img.shape[1] - x - w, img.shape[0] - y - h) < pad:
        return True
    crop = np.s_[y - pad:y + h + pad, x - pad:x + w + pad]
    visible = (~tight[crop]).astype(np.float32)
    red, green, blue = cv2.split(img[crop].astype(np.float32))
    channels = cv2.merge(((red + green + blue) / 3, red - green, blue - green, red - blue))

    sigma = 0.8
    support = cv2.GaussianBlur(visible, (0, 0), sigma)
    art = cv2.GaussianBlur(channels * visible[..., None], (0, 0), sigma)
    art /= np.maximum(support[..., None], 0.01)
    visible[support < 0.45] = 0
    template = glyph[crop][radius:-radius, radius:-radius].astype(np.float32)
    template = cv2.dilate(template, np.ones((3, 3), np.uint8))
    template = cv2.GaussianBlur(template, (0, 0), 1.0)

    def gradient(a):
        return (cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=1/8),
                cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=1/8))

    def corr(a, b):
        return cv2.matchTemplate(a, b, cv2.TM_CCORR)

    gx, gy = gradient(template)
    weight = np.hypot(gx, gy)
    # Require support from a sizable arc, not a few isolated pixels.
    denom = np.maximum(corr(visible, weight), 0.30 * weight.sum())
    dx, dy = gradient(art)
    scale = visible[..., None] / np.maximum(np.hypot(dx, dy), 4.)
    for ax, ay in zip(cv2.split(dx * scale), cv2.split(dy * scale)):
        if (np.abs(corr(ax, gx) + corr(ay, gy)) >= 0.44 * denom).any():
            return True
    return False


def punctuation_shadow(img, glyph, tight):
    """Look for the same offset contour on both the hook and its detached dot.

    A shadow may cover just one side of the glyph, too little to dominate a
    full ring. Reject a tight mask if its exposed crescents share a colour
    and a clear outer edge, or show consistent brightening/darkening.
    """
    x, y, w, h = cv2.boundingRect(glyph.astype(np.uint8))
    # With a clipped search, absence of evidence isn't a safe negative.
    # Match the wide LaMa mask's safety margin. An offset beyond it is
    # not a feature this narrow-mask shortcut can promise to handle.
    radius, edge = 16, 3
    soft_edge = 7
    pad = radius + 2 * soft_edge + 1
    if min(x, y, img.shape[1] - x - w, img.shape[0] - y - h) < pad:
        return True
    crop = np.s_[y - pad:y + h + pad, x - pad:x + w + pad]
    patch, g, t = img[crop].astype(np.int16), glyph[crop], tight[crop]
    count, labels = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
    if count != 3:
        return True
    parts = [np.nonzero(labels == i) for i in (1, 2)]
    # Smooth only chroma for the last, weak-evidence check: printed
    # halftone dots are smaller than a diffused shadow.
    r, green, b = patch.transpose(2, 0, 1)
    chroma = cv2.GaussianBlur(np.stack((r - green, b - green, r - b), axis=2).astype(np.float32),
                              (0, 0), 1.1)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = max(abs(dx), abs(dy))
            if distance == 0:
                continue
            # Even a short shadow can exceed the tight mask where the glyph was undersized.
            # Compare the exposed translated shape with pixels three pixels
            # farther in the same direction, not with the original ink.
            jx, jy = round(edge * dx / distance), round(edge * dy / distance)
            # For a diffuse shadow the short edge can be too weak. Compare
            # two longer steps and subtract the surrounding colour slope:
            # gradients in the artwork alone should not support a shadow.
            kx, ky = round(soft_edge * dx / distance), round(soft_edge * dy / distance)
            pixels, delta, soft, tint = [], [], [], []
            for sy, sx in parts:
                yy, xx = sy + dy, sx + dx
                exposed = ~(t[yy, xx] | g[sy + jy, sx + jx])
                yy, xx = yy[exposed], xx[exposed]
                if len(yy) < max(8, len(sy) // 12):
                    break
                rgb = patch[yy, xx]
                pixels.append(rgb)
                delta.append(patch[yy + jy, xx + jx] - rgb)
                outer = patch[yy + ky, xx + kx]
                soft.append((outer - rgb, 2 * outer - rgb - patch[yy + 2 * ky, xx + 2 * kx]))
                py, px = sy + dy, sx + dx
                long_exposed = ~(t[py, px] | g[sy + ky, sx + kx])
                py, px = py[long_exposed], px[long_exposed]
                inside_tint = chroma[py, px]
                outer_tint = chroma[py + ky, px + kx]
                tint.append((outer_tint - inside_tint,
                             2 * outer_tint - inside_tint - chroma[py + 2 * ky, px + 2 * kx]))
            if len(delta) != 2:
                continue
            # A translucent tint may change colour much more than luminance
            # and can inherit different base colours from behind each piece.
            # Look for the same signed transition on both displaced shapes.
            def evidence(d):
                r, g, b = d.T
                return np.column_stack((d.sum(1), r - g, b - g, r - b))
            one, two = map(evidence, delta)
            thresholds = np.array([45, 14, 14, 14])
            fractions = np.array([0.60, 0.68, 0.68, 0.68])
            for sign in (-1, 1):
                if np.any(np.minimum((sign * one >= thresholds).mean(0),
                                     (sign * two >= thresholds).mean(0)) >= fractions):
                    return True
            # Accept weaker tinted transitions only when the change and its
            # falloff agree on almost the whole exposed hook and dot.
            for sign in (-1, 1):
                weak = [np.minimum((sign * evidence(d) >= (27, 9, 9, 9)).mean(0),
                                   (sign * evidence(dd) >= (18, 6, 6, 6)).mean(0))
                        for d, dd in soft]
                if np.any(np.minimum(*weak) >= 0.83):
                    return True
            # A pale tint may be nearly invisible over one of the two
            # pieces. On its own, a single piece must show a broad and
            # coherent departure from the surrounding chroma slope.
            change, falloff = tint[0 if len(parts[0][0]) >= len(parts[1][0]) else 1]
            if len(change) >= 48:
                for sign in (-1, 1):
                    if np.any(np.minimum((sign * change >= 7).mean(0),
                                         (sign * falloff >= 5).mean(0)) >= 0.79):
                        return True
            if all((np.abs(d).max(1) >= 24).mean() >= 0.35 for d in delta):
                colour = np.median(np.concatenate(pixels), axis=0)
                if all((np.abs(rgb - colour).max(1) <= 16).mean() >= 0.68 for rgb in pixels):
                    return True
    return False


def punctuation_spill(img, glyph, tight, colour):
    """Reject a narrow mask if a connected stroke or almost ink-coloured shadow extends past it.

    A few pixels on one side of the hook can be obvious yet too sparse for the whole-ring
    test. Restrict connectivity to the immediate vicinity so unrelated dark art is not a veto.
    """
    x, y, w, h = cv2.boundingRect(glyph.astype(np.uint8))
    pad = 8
    win = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    g = glyph[win]
    near_ink = np.abs(img[win].astype(np.int16) - colour).max(2) <= 28
    spill = near_ink & ~tight[win]
    if not spill.any():
        return False
    _, labels = cv2.connectedComponents((near_ink | g).astype(np.uint8), connectivity=8)
    return np.isin(labels[spill], np.unique(labels[g])).any()


def compact_punctuation_mask(img, glyph, outline, ocr, box):
    """Use a tight LaMa mask only for a clean, dark, isolated ?/! over art.

    Losing known pixels is particularly destructive where a thin drawing edge
    crosses punctuation. Other marks retain the wider anti-halo margin.
    """
    if not ocr or ocr.strip() not in ("?", "!", "？", "！"):
        return None
    x0, y0, x1, y1 = box
    if not (12 <= y1 - y0 <= 112 and 6 <= x1 - x0 <= 94):
        return None
    core = img[glyph].astype(np.float32)
    colour = np.median(core, axis=0)
    if colour.max() > 84 or (np.abs(core - colour).max(1) <= 18).mean() < 0.92:
        return None
    seed = glyph
    if not punctuation_pair(glyph):
        # The segmenter can see the hook but miss its dot. Only recover two
        # solid components matching the seed ink within the OCR box (+4 px).
        y = slice(max(0, y0 - 4), y1 + 4)
        x = slice(max(0, x0 - 4), x1 + 4)
        similar = np.abs(img[y, x].astype(np.float32) - colour).max(2) <= 18
        n, labels, stats, _ = cv2.connectedComponentsWithStats(similar.astype(np.uint8), connectivity=8)
        solid = (stats[:, cv2.CC_STAT_AREA] >= max(6, int(glyph.sum()) // 40))
        solid[0] = False
        if n < 3 or solid.sum() != 2:
            return None
        pair = solid[labels]
        if pair[0].any() or pair[-1].any() or pair[:, 0].any() or pair[:, -1].any():
            return None
        clean = np.zeros_like(glyph)
        clean[y, x] = pair
        if (clean & glyph).sum() < 0.9 * glyph.sum() or not punctuation_pair(clean):
            return None
        # A colour-recovered mark includes edges the segmenter skipped.
        # Test for shadows on the original seed and the recovered interior;
        # erase the full recovered pair only after these checks pass.
        seed = glyph | (cv2.erode(clean.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if not punctuation_pair(seed):
            return None
        glyph = clean

    tight = dilate(glyph, 3)
    if (outline & ~tight).any() or punctuation_spill(img, glyph, tight, colour):
        return None
    # Reject diffuse same-colour spill, coloured outlines and uniform surroundings.
    # An outline forms a uniform ring even when its colour is neither black nor white.
    distance = cv2.distanceTransform((~glyph).astype(np.uint8), cv2.DIST_L2, 5)
    for lower, upper in ((2.4, 3.2), (3, 4.6), (4.6, 6.1), (6.1, 8)):
        ring = img[(distance > lower) & (distance <= upper)].astype(np.int32)
        if len(ring) < 30 or (lower >= 3 and (np.abs(ring - colour).max(1) <= 24).mean() > 0.04):
            return None
        bins = (ring // 16) @ np.array([256, 16, 1])
        mode = np.median(ring[bins == np.bincount(bins).argmax()], axis=0)
        if (np.abs(ring - mode).max(1) <= 24).mean() > 0.72:
            return None
    probe = tight if seed is glyph else dilate(seed, 3)
    if offset_contour(img, seed, probe) or punctuation_shadow(img, seed, probe):
        return None
    return tight


def lama_opacity(mask):
    """Keep LaMa blind to the whole safety margin, but mix back artwork at its very edge. The mask
    extends at least 16 px past the glyphs and 6 past the contrasting outline. Only the outer 4 px
    fade, so neither the outline nor its antialiasing can be mixed back in. Measure before clipping
    to the balloon: the new cut edge could pass through a letter."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    a = np.clip((d - 0.5) / 3.5, 0, 1)
    return np.rint(255 * a * a * (3 - 2 * a)).astype(np.uint8)


def restore_kept(rgb, out, mask, log, skipped, protected):
    """The safety margin around a letter (and the search for stray punctuation) can swallow a
    neighbouring logo or sound effect. Prefer a confirmed text box over an automatic rejection,
    but always honour a crop the reader explicitly protected. Inpainting still sees the wide mask."""
    kept, erased = list(skipped), []
    for e in log:
        boxes = kept if e["method"] in ("skip-english", "keep-sfx", "keep-no-ink") else erased
        boxes.append(e["box"])
    if not erased:
        return
    for box in protected:
        x0, y0, x1, y1 = [max(0, round(v)) for v in box]
        win = (slice(y0, y1), slice(x0, x1))
        out[win] = rgb[win]
        mask[win] = False
    for box in kept:
        x0, y0, x1, y1 = [max(0, round(v)) for v in box]
        win = (slice(y0, y1), slice(x0, x1))
        keep = np.ones(mask[win].shape, bool)
        for left, top, right, bottom in erased:
            if left < x1 and right > x0 and top < y1 and bottom > y0:
                keep[max(0, top - y0):bottom - y0, max(0, left - x0):right - x0] = False
        np.copyto(out[win], rgb[win], where=keep[..., None])
        mask[win][keep] = False


def punctuation(ink, zone, max_area, img, colour, tolerance):
    """Find small marks wholly in the search zone. Cutting the ink at its boundary *first* made
    the tip of a long line or drawing look like a dot, and the fill bit a chunk out of it."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    area = st[:, cv2.CC_STAT_AREA]
    take = (area <= max_area) & (np.bincount(lab[zone], minlength=n) == area)
    take[0] = False
    if colour is not None:
        for i in np.flatnonzero(take):
            x, y, w, h, _ = st[i]
            win = (slice(y, y + h), slice(x, x + w))
            mean = img[win][lab[win] == i].astype(np.float32).mean(0)
            if np.abs(mean - colour).max() > tolerance:
                take[i] = False
    return take[lab]


def queue_region(pending, shape, win, mask, index):
    """Near-duplicate detections get one inpainting call, in detection order. The new region
    is empty outside win, so only the intersection there can change a queued mask's area."""
    area = np.count_nonzero(mask)
    for i, (other, indices, size) in enumerate(pending):
        overlap = np.count_nonzero(other[win] & mask)
        if overlap >= 0.8 * min(area, size):
            other[win] |= mask
            indices.append(index)
            pending[i] = (other, indices, size + area - overlap)
            return
    region = np.zeros(shape, bool)
    region[win] = mask
    pending.append((region, [index], area))


def protect_adjacent_art(mask, glyph, image, box_area, allowed, bubble_mask=None):
    """Remove nearby artwork from a fast fill mask.

    A residual component can contain both a known glyph and a drawing that touches it.
    Classifying individual colours is unreliable for muted shadows and sky edges, while
    keeping every component would leave outlines around multi-glyph words.  Components are
    therefore protected only when their extent runs well beyond the glyph envelope, or when
    a bubble-boundary component is clearly separate from the glyph.
    """
    if not glyph.any() or not mask.any():
        return mask
    # Work from the pixels that are already going to be written. A blurred image creates a
    # halo around every antialiased glyph and makes a multi-line outline look like artwork.
    # The residual mask is the reliable evidence we have that a pixel needs attention.
    candidate = mask & ~glyph & allowed & dilate(box_area, 12)
    if not candidate.any():
        return mask
    # Text is made of several glyphs. Measuring an outline against one bounding box makes the
    # outline of a word or a two-line caption look like a one-sided bar. Keep each connected
    # glyph as its own reference envelope.
    ng, glabels, gst, _ = cv2.connectedComponentsWithStats(glyph.astype(np.uint8), connectivity=8)
    glyph_parts = []
    for i in range(1, ng):
        part = glabels == i
        if gst[i, cv2.CC_STAT_AREA] >= 3:
            glyph_parts.append((part, tuple(int(v) for v in gst[i, :4])))
    if not glyph_parts:
        return mask
    # Remove the immediate text edge before measuring the artwork. This leaves a one-pixel
    # touching line connected to its tail while allowing a normal outline to remain text.
    outside = candidate
    n, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=8)
    protected = np.zeros_like(mask)
    # Use nearest-pixel differences as an independent edge signal. This catches a one-pixel
    # line and a soft shadow without inventing an outlier colour or spreading a Gaussian halo
    # through otherwise smooth text outlines.
    pix = image.astype(np.int16)
    edge_strength = np.zeros(glyph.shape, np.int16)
    edge_strength[:, 1:] = np.maximum(edge_strength[:, 1:], np.abs(pix[:, 1:] - pix[:, :-1]).max(2))
    edge_strength[:, :-1] = np.maximum(edge_strength[:, :-1], np.abs(pix[:, 1:] - pix[:, :-1]).max(2))
    edge_strength[1:] = np.maximum(edge_strength[1:], np.abs(pix[1:] - pix[:-1]).max(2))
    edge_strength[:-1] = np.maximum(edge_strength[:-1], np.abs(pix[1:] - pix[:-1]).max(2))
    edge_evidence = edge_strength >= 4
    boundary = None
    if bubble_mask is not None:
        boundary = bubble_mask & ~cv2.erode(bubble_mask.astype(np.uint8), disk(2)).astype(bool)

    def side_pixels(component, x, y, w, h):
        """Return the four overhangs and their pixels relative to one glyph."""
        yy, xx = np.indices(component.shape)
        return (component & (xx < x), component & (xx >= x + w),
                component & (yy < y), component & (yy >= y + h))

    distance_cache = {}

    def glyph_distance(part):
        key = id(part)
        if key not in distance_cache:
            distance_cache[key] = cv2.distanceTransform((~part).astype(np.uint8), cv2.DIST_L2, 3)
        return distance_cache[key]

    def compact_outline(component, part, x, y, w, h):
        """Recognise a contour around one glyph before looking for artwork arms."""
        local = component & dilate(part, 12)
        if int(local.sum()) < 3:
            return False
        sides = side_pixels(local, x, y, w, h)
        support = []
        for i, side in enumerate(sides):
            yy, xx = np.nonzero(side)
            if len(xx) == 0:
                support.append(False)
                continue
            span = (np.ptp(yy) + 1) if i < 2 else (np.ptp(xx) + 1)
            length = h if i < 2 else w
            support.append(span >= max(2, 0.30 * length))
        if sum(support) < 3:
            return False
        ys, xs = np.nonzero(component)
        ext = (max(0, x - xs.min()), max(0, xs.max() + 1 - (x + w)),
               max(0, y - ys.min()), max(0, ys.max() + 1 - (y + h)))
        # A fitted gradient can make a whole local box one residual component. Its four
        # envelope sides look deceptively outline-like, so also cap the true distance to
        # the glyph. A normal contour remains within this radius.
        distance = glyph_distance(part)
        compact = (max(ext) <= max(12, 0.35 * max(w, h))
                   and float(distance[component].max()) <= max(8, 0.30 * min(w, h)))
        local_share = local.sum() / max(1, component.sum())
        return compact and local_share >= 0.55

    for label in range(1, n):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 2 or not (component & mask).any():
            continue
        cx = int(stats[label, cv2.CC_STAT_LEFT])
        cy = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        # Associate a residual with every glyph whose immediate edge it reaches. A line can
        # touch two glyphs, while an outline around either glyph still has to be judged locally.
        refs = []
        for part, (x, y, w, h) in glyph_parts:
            # The fitted surface can leave a gap between the glyph and a dark or muted
            # drawing. Keep the association wide enough to recover that drawing, while the
            # per-side geometry below still rejects a normal compact outline.
            if (component & dilate(part, 12)).any():
                refs.append((part, x, y, w, h))
        if not refs:
            continue
        # A residual spanning multiple glyphs is often a shared contour plus a fitted
        # surface. Judge each glyph in its own neighbourhood before considering its outer
        # component bbox. This keeps the contour between genuinely separated glyphs.
        if len(refs) >= 2:
            local_outlines = 0
            for part, x, y, w, h in refs:
                # Use only the immediate six-pixel neighbourhood here. The full residual may
                # include a distant fitted surface, which must not hide a real shared contour.
                distance = glyph_distance(part)
                local = component & (distance <= 6)
                lsides = side_pixels(local, x, y, w, h)
                support = 0
                for si, side in enumerate(lsides):
                    yy, xx = np.nonzero(side)
                    if len(xx):
                        span = (np.ptp(yy) + 1) if si < 2 else (np.ptp(xx) + 1)
                        support += span >= max(2, 0.30 * (h if si < 2 else w))
                if support >= 3:
                    local_outlines += 1
            if local_outlines >= 2:
                continue
        for part, x, y, w, h in refs:
            sides = side_pixels(component, x, y, w, h)
            ext = (max(0, x - cx), max(0, cx + cw - (x + w)),
                   max(0, y - cy), max(0, cy + ch - (y + h)))
            # The first few pixels can be the normal outline. A tail is evidence only when it
            # has a measurable run beyond that edge. The threshold scales down for small CJK
            # glyphs, which is important for a one-pixel line touching a narrow mark.
            elongated_candidate = max(cw / max(1, ch), ch / max(1, cw)) >= 2.4
            tail = 1 if elongated_candidate and area <= 0.55 * cw * ch else max(4, min(10, int(round(0.16 * min(w, h)))))
            long_sides = [i for i, e in enumerate(ext) if e >= tail]
            # A component can contain a broad fitted-gradient residual. In that case its
            # bounding box hides a narrow line beside the glyph. Measure each side's actual
            # edge run as well, using the unblurred image evidence above.
            side_runs = []
            for i, side in enumerate(sides):
                sy, sx = np.nonzero(side & edge_evidence)
                if len(sx) < 2:
                    side_runs.append(False)
                    continue
                span = (np.ptp(sy) + 1) if i < 2 else (np.ptp(sx) + 1)
                width = (np.ptp(sx) + 1) if i < 2 else (np.ptp(sy) + 1)
                orth = h if i < 2 else w
                # A real strip has two edges and an interior. A single transition is the
                # glyph's own antialiased outline, which must remain erasable.
                if i < 2:
                    lo, hi = max(0, sx.min() - 1), min(image.shape[1], sx.max() + 2)
                    sample = image[y:min(image.shape[0], y + h), lo:hi]
                else:
                    lo, hi = max(0, sy.min() - 1), min(image.shape[0], sy.max() + 2)
                    sample = image[lo:hi, x:min(image.shape[1], x + w)]
                profiles = (np.min(sample, axis=1 if i >= 2 else 0),
                            np.max(sample, axis=1 if i >= 2 else 0))
                transitions = max(int((np.abs(np.diff(profile.astype(np.int16), axis=0)).max(1) >= 4).sum())
                                  for profile in profiles)
                profile_band = False
                for profile in profiles:
                    jumps = np.flatnonzero(np.abs(np.diff(profile.astype(np.int16), axis=0)).max(1) >= 4)
                    if len(jumps) >= 2 and np.any(np.diff(jumps) <= max(3, 0.45 * orth)):
                        profile_band = True
                # Artwork can run along the glyph instead of beyond it, as with a muted
                # horizontal shadow. Its two cross-axis edges remain visible in a profile
                # across the overhang even when a min/max colour profile hides the interior.
                if i == 0:
                    xlo, xhi = max(0, cx), min(image.shape[1], x)
                    # Left/right profiles run across x. Sampling rows here made vertical
                    # artwork bars look like a single transition.
                    cross_sample = image[y:min(image.shape[0], y + h), xlo:xhi]
                    crosses = (np.median(cross_sample, axis=0), np.median(cross_sample, axis=1))
                elif i == 1:
                    xlo, xhi = max(0, x + w), min(image.shape[1], cx + cw)
                    cross_sample = image[y:min(image.shape[0], y + h), xlo:xhi]
                    crosses = (np.median(cross_sample, axis=0), np.median(cross_sample, axis=1))
                elif i == 2:
                    ylo, yhi = max(0, cy), min(image.shape[0], y)
                    cross_sample = image[ylo:yhi, x:min(image.shape[1], x + w)]
                    crosses = (np.median(cross_sample, axis=1), np.median(cross_sample, axis=0))
                else:
                    ylo, yhi = max(0, y + h), min(image.shape[0], cy + ch)
                    cross_sample = image[ylo:yhi, x:min(image.shape[1], x + w)]
                    crosses = (np.median(cross_sample, axis=1), np.median(cross_sample, axis=0))
                transitions = max(transitions,
                                  max(int((np.abs(np.diff(cross.astype(np.int16), axis=0)).max(1) >= 4).sum())
                                      for cross in crosses if len(cross) > 1))
                cross_band = False
                for cross in crosses:
                    if len(cross) < 2:
                        continue
                    cross_jumps = np.flatnonzero(np.abs(np.diff(cross.astype(np.int16), axis=0)).max(1) >= 4)
                    if (len(cross_jumps) >= 2
                            and np.ptp(cross_jumps) + 1 <= max(3, 0.45 * orth)):
                        cross_band = True
                side_runs.append(profile_band or cross_band
                                 or (span >= 0.55 * orth and width <= max(3, 0.18 * orth)
                                     and (transitions >= 2
                                          or len(sx) / max(1, int(side.sum())) >= 0.12)))
            runs = {i for i, run in enumerate(side_runs) if run}
            # Judge the outline against this glyph's own envelope after edge evidence is
            # available. A CJK contour can be one connected component, while an attached bar
            # usually has only one or two directional edge runs.
            local = component & dilate(part, 12)
            if compact_outline(component, part, x, y, w, h):
                # Normal outlines, antialiased fringes and shared contours stay in the erase
                # mask. Artwork arms are judged below from their directional extent.
                continue
            local_sides = side_pixels(local, x, y, w, h)
            local_area = max(1, int(local.sum()))
            local_supported = [int(s.sum()) >= max(2, int(0.04 * local_area)) for s in local_sides]
            if sum(local_supported) >= 3 and len(runs) >= 3 and max(ext) < max(12, 0.35 * max(w, h)):
                continue
            # A fitted residual often fills the whole local box. Its bounding-box overhangs
            # are meaningless, while a thin edge run remains meaningful. For sparse
            # components the geometric overhang is useful and catches muted interiors.
            long_sides = sorted(runs if runs else set(long_sides))
            if not long_sides:
                continue
            side_area = np.array([int(s.sum()) for s in sides])
            # An outline has meaningful support on three or four sides of its own glyph. An
            # adjacent drawing has one or two directional overhangs, including two-sided bars.
            supported = side_area >= max(2, int(round(0.08 * area)))
            if supported.sum() >= 3 and max(ext) < max(12, 0.35 * max(w, h)) and len(runs) >= 3:
                continue
            # Long, thin runs are reliable even when their colour is muted or their first
            # pixel touches the glyph. Solid artwork blocks use area and an outside share.
            elongated = max(cw / max(1, ch), ch / max(1, cw)) >= 2.4
            density = area / max(1, cw * ch)
            block = area >= max(20, int(0.18 * part.sum())) and density >= 0.18
            line = elongated or density < 0.55
            if not ((line and len(long_sides) <= 2) or (block and len(long_sides) <= 2)):
                continue
            # Preserve the tail and its one-pixel transition. Keeping the complete residual
            # component would preserve a legitimate text outline joined to the artwork.
            ys, xs = np.indices(component.shape)
            tail_mask = np.zeros_like(component)
            for i in long_sides:
                side = sides[i]
                sy, sx = np.nonzero(side & edge_evidence)
                if len(sx) >= 2 and side_runs[i]:
                    # Extend the observed edge by one pixel along its thin axis, recovering
                    # the solid interior of a thick bar while leaving a joined text outline.
                    if i < 2:
                        lo, hi = sx.min() - 1, sx.max() + 1
                        tail_mask |= component & side & (xs >= lo) & (xs <= hi)
                    else:
                        lo, hi = sy.min() - 1, sy.max() + 1
                        tail_mask |= component & side & (ys >= lo) & (ys <= hi)
                else:
                    if i == 0:
                        tail_mask |= component & (xs < x)
                    if i == 1:
                        tail_mask |= component & (xs >= x + w)
                    if i == 2:
                        tail_mask |= component & (ys < y)
                    if i == 3:
                        tail_mask |= component & (ys >= y + h)
            # A thick interior can have no pixels past the one-pixel transition in a narrow
            # box. Its component is still safe to keep when it is clearly an artwork block.
            if block and not tail_mask.any():
                tail_mask = component
            protected |= tail_mask

    # Bubble edges are protected only when they are separate from the text envelope. This
    # avoids treating a punctuation outline or a balloon's text border as a bubble boundary.
    if boundary is not None:
        # The residual is already restricted to the current box. Excluding only the immediate
        # text fringe keeps this branch reachable for a boundary a few pixels away.
        edge = candidate & boundary & ~dilate(glyph, 3)
        if edge.any():
            n, labels, stats, _ = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
            for label in range(1, n):
                if stats[label, cv2.CC_STAT_AREA] >= 18:
                    protected |= labels == label
    if protected.any():
        # One pixel of the transition belongs to the artwork. The mask itself is retained
        # around the glyph so LaMa still receives its full safety context on art pages.
        mask = mask & ~dilate(protected, 1)
        mask |= glyph
    return mask


def ours(rgb, regions, glyph, bubbles, lama, art_inpaint=None, glyph_check=None, *,
         skipped=(), protected=()):
    glyph_full, fallbacks, failed = glyph, [], []
    H, W = glyph.shape
    out = rgb.copy()
    full_mask = np.zeros((H, W), bool)
    all_text = np.zeros_like(full_mask)  # includes the inference margins outside the final write mask
    opacity = np.zeros((H, W), np.uint8) if art_inpaint is None else None
    log = []
    pending = []  # (full-page mask, log indices, area) of regions over art (LaMa / FLUX / OSOR)
    gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    neighbours = [*skipped, *protected, *(r["box_i"] for r in regions if r.get("latin") or r.get("sfx"))]
    for r in regions:
        x0, y0, x1, y1 = r["box_i"]
        if r.get("latin"):  # already in the target script (e.g. "HAPPY", a logo, a copyright line): keep it
            log.append({"box": r["box_i"], "method": "skip-english", "grow_px": 0, "ring_std": 0,
                        "in_bubble": False, "ocr": r.get("ocr")})
            continue
        pad, M = 8, 64  # box padding; working-window margin (all morphology stays local)
        WX0, WY0, WX1, WY1 = max(0, x0 - M), max(0, y0 - M), min(W, x1 + M), min(H, y1 + M)
        win = (slice(WY0, WY1), slice(WX0, WX1))
        img, gray = rgb[win], gray_full[win]
        bx = np.zeros(img.shape[:2], bool)
        bx[max(0, y0 - pad - WY0):y1 + pad - WY0, max(0, x0 - pad - WX0):x1 + pad - WX0] = True
        g = glyph[win] & bx
        # Padding can pick up a label even when the box itself is blank. Ignore the neighbour's
        # glyphs as evidence for this reading, but keep any overlap inside the actual text box.
        adjacent = False
        inside = np.s_[y0 - WY0:y1 - WY0, x0 - WX0:x1 - WX0]
        if neighbours and np.count_nonzero(g[inside]) < 15:
            for box in neighbours:
                left, top, right, bottom = map(round, box)
                if (left < x1 + pad and right > x0 - pad and top < y1 + pad and bottom > y0 - pad
                        and not (x0 <= left and right <= x1 and y0 <= top and bottom <= y1)):
                    adjacent = True
                    g[max(0, top - WY0):bottom - WY0, max(0, left - WX0):right - WX0] = False
            if adjacent:
                g[inside] = glyph[y0:y1, x0:x1]
        has_glyph = g.sum() >= 15
        if not has_glyph:  # segmenter missed it: Otsu inside the box, minority class = text
            sub = gray_full[y0:y1, x0:x1]
            _, th = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t = th == 0 if (th == 0).mean() < 0.5 else th > 0
            if adjacent and not t.any():  # don't rediscover the same label as stray punctuation
                log.append({"box": r["box_i"], "method": "keep-no-ink", "grow_px": 0, "ring_std": 0,
                            "in_bubble": False, "ocr": r.get("ocr")})
                continue
            g = np.zeros_like(bx)
            g[inside] = t
        # bubble that owns this text
        bub = None
        for bm in bubbles:
            if (bm[win] & g).sum() >= 0.6 * max(1, g.sum()):
                bub = repair_bubble(bm[win], g, img)
                break
        allowed = (cv2.erode(bub.astype(np.uint8), disk(4)) > 0) if bub is not None else dilate(bx, 24)
        if bub is not None:
            g &= allowed
        o = out[win]
        # background model sampled around the glyphs (not a fixed ring, which hits panel borders / bubble edges).
        # Exclude ALL text on the page (neighbouring lines in a dense column are not background) and the
        # JPEG-ringing zone around it.
        box_area = dilate(bx, 6) & allowed
        sample = allowed & dilate(bx, 24) & ~dilate(glyph[win] | g, 10)
        px = img[sample].astype(np.float32)
        k = 0
        method = None
        surface = None
        contour = None
        sd = 1e9
        paper = False
        # flat/gradient fills are only safe on truly plain backgrounds: inside a bubble a few stray pixels are
        # tolerated; outside one, faint art (blossoms, soft shading) must send the region to LaMa instead
        tol, need = (8, 0.93) if bub is not None else (5, 0.85)
        if len(px) >= 40:
            med = np.median(px, 0)
            dev = np.abs(px - med).max(1)
            frac = float((dev < tol).mean())                  # share of background pixels near the median
            soft = float(((dev >= tol) & (dev < 40)).mean())  # faint art (blossoms, shading); sharp lines excluded
            sd = round(100 * soft, 1)                         # logged as "% soft off-colour"
            plain = frac > need and (bub is not None or soft < 0.03)
            # black-and-white paper (scans): mostly bright, colourless paper around the text. Neighbouring
            # handwriting, drawings and furigana make it "not plain", but erasing only the letter strokes and
            # filling with paper is still exact, and drawings survive (they are separate marks).
            chroma = px.max(1) - px.min(1)
            # ...but not when the text sits on dark artwork (e.g. letters over black hair next to white paper)
            dark_art = ((gray < 100) & box_area & ~dilate(glyph[win] | g, 2)).sum() / max(1, box_area.sum())
            paper = (bub is None and med.mean() > 225 and frac > 0.6 and np.percentile(chroma, 90) < 12
                     and dark_art < 0.08)
            plain = plain or paper
            if plain:
                surface = np.broadcast_to(med, img.shape).astype(np.float32)
                method = "flat"
            else:
                # the surface must cover every pixel the erase mask can reach (ink grown by 8 px), not just the
                # text area: outside it the "surface" would be the original pixels and the letters' JPEG
                # ringing in that margin would be written back unchanged
                reach = dilate(box_area, 8) & allowed
                fill, rms = fit_gradient(img, sample, reach)
                if fill is not None:
                    surf = img.astype(np.float32).copy()
                    ys, xs = np.nonzero(reach)
                    surf[ys, xs] = fill
                    fit_s, _ = fit_gradient(img, sample, sample)
                    gdev = np.abs(px - fit_s.astype(np.float32)).max(1)
                    gsoft = float(((gdev >= tol) & (gdev < 40)).mean())
                    if (gdev < tol).mean() > need and (bub is not None or gsoft < 0.03):
                        surface, method = surf, "gradient"
        if method is None and g.any():
            # text printed on a small flat object (name tag, armband, sign, card): the pixels hugging the
            # glyphs are one uniform colour even though the wider area is not plain -> fill with that colour
            # The object's colour is the most common colour inside the tight text box; the object itself is the
            # largest connected area of that colour; the text is whatever that area encloses (holes). Anything
            # connected to the box edge (tag border, paper clip, surrounding art) is not a hole and survives.
            # This does not rely on the glyph mask, which only partly covers coloured lettering.
            done_card = False
            for tpad in (2, 5, 8):  # retry with a looser box when letters touch the box edge
                tight = np.zeros_like(bx)
                tight[max(0, y0 - WY0 - tpad):y1 - WY0 + tpad, max(0, x0 - WX0 - tpad):x1 - WX0 + tpad] = True
                tp = img[tight].astype(np.int32)
                q = (tp // 16) @ np.array([256, 16, 1])
                mode = np.bincount(q).argmax()
                bgc = np.median(tp[q == mode], 0).astype(np.float32)
                delta = np.abs(img.astype(np.float32) - bgc).max(2)
                near = (delta < 28) & tight
                n, lab, st, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8), connectivity=4)
                if n <= 1:
                    continue
                card = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
                nonc = tight & ~card
                n2, lab2 = cv2.connectedComponents(nonc.astype(np.uint8), connectivity=8)
                ys, xs = np.nonzero(tight)
                edge = np.zeros_like(tight)
                edge[ys.min(), :] = edge[ys.max(), :] = True
                edge[:, xs.min()] = edge[:, xs.max()] = True
                edge &= tight
                holes = nonc & ~np.isin(lab2, np.unique(lab2[edge & nonc]))
                gl = g & tight
                share = card.sum() / tight.sum()
                filled = (card | holes).astype(np.uint8)
                cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull = cv2.convexHull(np.concatenate(cs)) if cs else None
                solid = filled.sum() / max(1.0, cv2.contourArea(hull)) if hull is not None else 0
                # a sound effect over art often has its own white outline, which looks like a "card": only
                # accept SFX when the flat area is clearly a large object (e.g. a sheet of paper)
                min_share = 0.75 if (r.get("sfx") and bub is None) else 0.3
                # real tags, signs and bubbles are compact convex shapes (solidity 0.95-1.04 measured); outlined
                # text over art makes a jagged letter-shaped "card" (0.66-0.84) and must not be flat-filled
                if (share > min_share and solid >= 0.93 and holes.any()
                        and (holes & gl).sum() >= 0.45 * max(1, gl.sum())):
                    m_card = dilate(holes, 1) & (card | holes)
                    # the object's colour may be a soft gradient (glow, shaded bubble): fit a smooth surface to
                    # it and accept only if that surface explains the object closely; texture (blossoms, a
                    # see-through bubble showing art) fails here and falls through to inpainting
                    body = card & ~dilate(holes, 2)  # judge the object away from the letters' fuzzy edges
                    fit_c, _ = fit_gradient(img, body, body)
                    if fit_c is None:
                        continue
                    res = img[body].astype(np.float32) - fit_c.astype(np.float32)
                    if (np.abs(res).max(1) < 8).mean() < 0.9:
                        continue
                    # measured: on small objects (tags, armbands, a line of handwriting) this fill is clean and
                    # LaMa smears; on large soft areas (glow bubbles) LaMa is clean and this fill ghosts. Large
                    # areas therefore qualify only when truly flat.
                    if tight.sum() > 9000 and (np.abs(res).max(1) < 3).mean() < 0.9:
                        continue
                    # outlined lettering (a lighter contour around the letters, e.g. white text border on a pale
                    # glow) is not "text printed on an object": a flat fill leaves letter-shaped ghosts -> LaMa
                    ring_l = dilate(holes, 4) & card & ~holes
                    fit_r, _ = fit_gradient(img, body, ring_l)
                    if fit_r is not None and ring_l.any():
                        dl = (img[ring_l].astype(np.float32) - fit_r.astype(np.float32))
                        lighter = dl.min(1) > 4
                        if lighter.mean() > 0.25:
                            continue
                    # The object's own noise level is measured away from the letters: next to them, JPEG ringing
                    # and the letters' soft edge add a letter-shaped halo that is not part of the object. On a
                    # clean flat object (a solid black balloon) even a 2-3 level halo shows, so the threshold
                    # follows the noise level.
                    far_body = body & ~dilate(holes, 8)
                    src = far_body if far_body.sum() >= max(200, 0.2 * body.sum()) else body
                    fit_s, _ = fit_gradient(img, src, src)
                    res_s = (img[src].astype(np.float32) - fit_s.astype(np.float32)) if fit_s is not None else res
                    noise = float(np.percentile(np.abs(res_s).max(1), 90))
                    thr = float(np.clip(2 * noise + 1, 2.0, 4.0))
                    # also take the letters' light outline / fringe: object pixels near the letters that
                    # stand off the fitted surface (otherwise they remain as faint letter-shaped ghosts)
                    near_l = dilate(holes, 6) & card
                    fit_n, _ = fit_gradient(img, body, near_l)
                    if fit_n is not None:
                        off = np.zeros_like(near_l)
                        off[near_l] = np.abs(img[near_l].astype(np.float32) - fit_n.astype(np.float32)).max(1) > thr
                        m_card |= dilate(off, 1) & (card | holes)
                    # fill by smooth interpolation from the surrounding object pixels (continues local glow /
                    # shading exactly, unlike one global quadratic surface), then re-apply the object's grain
                    ys_, xs_ = np.nonzero(dilate(m_card, 8))
                    cy0, cy1, cx0, cx1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
                    sub_img = np.ascontiguousarray(img[cy0:cy1, cx0:cx1])
                    # interpolate only from clean object pixels (body): the letters' coloured fringe and anything
                    # off the object must not bleed into the fill
                    clean = body & ~dilate(m_card, 1)
                    sub_m = (~clean[cy0:cy1, cx0:cx1]).astype(np.uint8) * 255
                    interp = cv2.inpaint(sub_img, sub_m, 6, cv2.INPAINT_TELEA)
                    fill_c = interp[m_card[cy0:cy1, cx0:cx1]]
                    if noise <= 1.0 and fit_s is not None:
                        # a clean, flat object (digital fill): the surface fitted away from the letters is exact,
                        # while interpolation would pick up the faint halo the letters leave around them
                        fill_c, _ = fit_gradient(img, src, m_card)
                    grain = res_s[np.abs(res_s).max(1) < 6]  # the object's own fine grain (away from letters)
                    grain = grain if len(grain) >= 20 else np.zeros((1, 3), np.float32)
                    rng = np.random.default_rng(0)
                    trial = o.copy()
                    trial[m_card] = np.clip(fill_c.astype(np.float32)
                                            + grain[rng.integers(0, len(grain), int(m_card.sum()))], 0, 255).astype(np.uint8)
                    # self-check: the fill must be indistinguishable from the untouched object right around it.
                    # A soft glow or airbrushed area makes the fill a shade off -> faint letter-shaped ghost ->
                    # reject and let LaMa handle it.
                    ring = dilate(m_card, 4) & ~m_card & card
                    edge_in = m_card & ~cv2.erode(m_card.astype(np.uint8), disk(3)).astype(bool)
                    if ring.sum() < 20 or edge_in.sum() < 20:
                        continue
                    step = np.abs(trial[edge_in].astype(np.float32).mean(0) - o[ring].astype(np.float32).mean(0)).max()
                    if step > 2.5:
                        continue
                    if (art_inpaint is None and bub is None and not r.get("hint") and not r.get("sfx")
                            and (holes & gl).sum() >= 0.9 * gl.sum()
                            and (holes & dilate(gl, 4)).sum() >= 0.95 * holes.sum()):
                        contour = card_outline(delta, holes)
                        if contour is not None:
                            break  # erase the outline too, with LaMa instead of a card-coloured patch
                    if bub is not None:
                        # The card route can otherwise mistake a bubble's dark edge for a
                        # text hole when the edge lies inside the fitted object.
                        bubble_edge = bub & ~cv2.erode(bub.astype(np.uint8), disk(2)).astype(bool)
                        m_card &= ~dilate(bubble_edge, 1)
                    o[m_card] = trial[m_card]
                    full_mask[win] |= m_card
                    log.append({"box": r["box_i"], "method": "card", "grow_px": tpad, "ring_std": round(share, 2),
                                "in_bubble": bub is not None, "ocr": r.get("ocr")})
                    done_card = True
                    break
            if done_card:
                continue
        if r.get("sfx") and bub is None:
            # Sound effects stay as drawn, whether over flat paper, a gradient or artwork.
            # The card path above still erases printed words like 合格 mislabelled as onomatopoeia.
            log.append({"box": r["box_i"], "method": "keep-sfx", "grow_px": 0, "ring_std": round(sd, 1),
                        "in_bubble": False, "ocr": r.get("ocr")})
            continue
        if method is not None:
            # "ink" = anything in the text area that differs from the background model: glyphs, their
            # anti-aliased fringe, dots, circles. Outside bubbles keep only ink components that are mostly
            # text (>=30% covered by the glyph mask), so drawings, logos, card borders and panel lines that
            # merely touch the text are left alone.
            dev_img = np.abs(img.astype(np.float32) - surface).max(2)
            diff = dev_img > 28
            ink = (diff | g) & box_area
            if bub is None:
                n, lab = cv2.connectedComponents(ink.astype(np.uint8))
                cnt = np.bincount(lab.ravel(), minlength=n)
                hit = np.bincount(lab[dilate(g, 1)].ravel(), minlength=n)
                # A shared contour around separated glyphs can be one connected component,
                # so its total component share is small even though each glyph has a real
                # outline.  Keep components supported by any individual glyph.  The later
                # geometry guard still removes a directional artwork arm from such a component.
                per_glyph = np.zeros(n, np.float32)
                ng_local, local_labels, local_stats, _ = cv2.connectedComponentsWithStats(
                    g.astype(np.uint8), connectivity=8)
                for gi in range(1, ng_local):
                    part = local_labels == gi
                    if local_stats[gi, cv2.CC_STAT_AREA] < 3:
                        continue
                    part_hit = np.bincount(lab[dilate(part, 1)].ravel(), minlength=n)
                    per_glyph = np.maximum(per_glyph, part_hit / np.maximum(1, cnt))
                # small marks the glyph segmenter missed (furigana dots, commas, a "…"): on plain paper, and inside
                # a balloon the second detector found, they belong to the text if punctuation-sized
                cc = min(54, max(12, 0.6 * min(x1 - x0, y1 - y0)))
                lim = 40 if paper else 0.12 * cc * cc
                small = (cnt < lim) if (method in ("flat", "gradient") and (paper or r.get("hint"))) else np.zeros(n, bool)
                edge = box_area & ~(cv2.erode(box_area.astype(np.uint8), disk(1)) > 0)
                small[np.unique(lab[edge & ink])] = False  # touches the erase-area edge: a clipped line, not a dot
                keep = np.nonzero(((hit >= 0.3 * cnt) | (per_glyph >= 0.06) | small)
                                  & (np.arange(n) > 0))[0]
                ink = np.isin(lab, keep)
                # A broad, slowly varying gradient can connect the whole box to the text in the
                # residual image. Recover the residual components that touch known glyph pixels
                # in a small neighbourhood. Artwork that shares that contact is filtered by
                # protect_adjacent_art below, so this recovery does not need a guessed fringe
                # colour or an outlier from the fitted surface.
                # Only a fitted gradient can drift far enough across the box to hide the
                # glyph component. On a flat fill or inside a balloon, this recovery absorbs
                # adjacent artwork and punctuation that the normal component test rejected.
                if method == "gradient" and bub is None and g.any() and (ink & g).sum() < g.sum():
                    # A transferred glyph can have a thick dark contour separated from its
                    # core by several pixels. Recover the whole nearby residual component,
                    # then let the geometry guard remove independent artwork arms.
                    local = diff & dilate(g, 12) & ~g
                    if local.any():
                        _, local_labels = cv2.connectedComponents(local.astype(np.uint8), 8)
                        touching = np.unique(local_labels[dilate(g, 1)])
                        ink |= np.isin(local_labels, touching[touching > 0])
                    ink |= g
            # punctuation the detector's box missed (a leading "…", a trailing "!"): inside a balloon that the
            # second detector found, small marks of the text's colour within about one character of the box
            # belong to the text. Large marks (drawings, the balloon outline) are left alone.
            extra = np.zeros_like(ink)
            hint = r.get("hint")
            if hint is not None and bub is None and method in ("flat", "gradient"):
                c = int(min(54, max(12, 0.6 * min(x1 - x0, y1 - y0))))
                hz = np.zeros_like(bx)
                qx0, qy0, qx1, qy1 = hint
                hz[max(0, qy0 - WY0):max(0, qy1 - WY0), max(0, qx0 - WX0):max(0, qx1 - WX0)] = True
                near = dilate(bx, c) & (cv2.erode(hz.astype(np.uint8), disk(max(3, c // 6))) > 0) & ~box_area
                tcol = np.median(img[g], 0).astype(np.float32) if g.any() else None
                extra = punctuation(diff, near, 0.35 * c * c, img, tcol, 60)
                ink |= extra
            # generous margin: swallows JPEG ringing around glyphs (it would otherwise ghost the old text);
            # on a card the margin must stay on the card colour so its border survives
            m = dilate(ink, 8 if method != "card" else 3) & allowed
            if bub is None:
                m &= dilate(box_area, 8)
            if method == "card":
                m &= (np.abs(img.astype(np.float32) - surface).max(2) < 40) | dilate(ink, 1)
            m |= dilate(extra, 6) & (cv2.erode(hz.astype(np.uint8), disk(3)) > 0) if extra.any() else False
            # Protect sharp structure even in the margin added around recovered punctuation.
            m &= ~(dilate(dev_img > 40, 1) & ~dilate(ink, 1))
            # A connected residual can contain a glyph and adjacent artwork. Protect the
            # artwork by its full geometry, including muted bars and shadows, while compact
            # outlines around several glyphs remain part of the text mask.
            m = protect_adjacent_art(m, g, img, box_area, allowed, bub)
            if method in ("flat", "card"):
                # grain-preserving fill: copy random real background pixels instead of one flat colour
                rng = np.random.default_rng(0)
                inl = px[np.abs(px - med).max(1) < 5]  # only true paper pixels, no stray line/ink specks
                inl = inl if len(inl) >= 20 else np.broadcast_to(med, (1, 3))
                o[m] = inl[rng.integers(0, len(inl), int(m.sum()))].astype(np.uint8)
            else:
                o[m] = surface[m].astype(np.uint8)
        elif not g.any():
            # A uniform box can defeat both segmenters, or a very thin bubble can
            # erode away. There's no inpainting crop in either case.
            m = g
        else:
            # over art: mask = glyphs grown by a stroke-relative margin, then further until the contrasting
            # outline (white around dark text, dark around light text) is inside the mask
            # Measured: a mask that leaves any of the white outline outside makes LaMa smear it back in
            # (halos); covering it fully gives a clean fill. So take the whole contrasting outline that is
            # connected to the glyphs (white around dark text, black around light text), then add margin.
            dist = cv2.distanceTransform(g.astype(np.uint8), cv2.DIST_L2, 3)
            sw = 2 * float(np.percentile(dist[g], 90)) if g.any() else 4
            gmed = float(np.median(gray[g])) if g.any() else 0
            contrast = (img.min(2) > 200) if gmed < 128 else (img.max(2) < 60)
            cand = (dilate(g, 18) & contrast) | g
            n, lab = cv2.connectedComponents(cand.astype(np.uint8))
            keep = np.unique(lab[g])
            outline = np.isin(lab, keep[keep > 0])
            if contour is not None:
                outline |= contour  # includes coloured outlines the black/white test can miss
            k = max(16, int(round(sw)) + 4)  # measured: 16 px of margin was spotless where 8 px left halos
            m = dilate(outline, 6) | dilate(g, k)
            tight = None
            if (opacity is not None and has_glyph and bub is None and not r.get("sfx")
                    and not r.get("hint") and contour is None):
                tight = compact_punctuation_mask(img, g, outline, r.get("ocr"),
                                                 (x0 - WX0, y0 - WY0, x1 - WX0, y1 - WY0))
            if tight is not None:
                m, k = tight, 3
                alpha = m.astype(np.uint8) * 255  # do not feather old ink back into the tight edge
            elif opacity is not None:
                alpha = lama_opacity(m)
            if bub is not None:
                m &= allowed
            # Capture the full inference mask before respect_panels narrows the write margin.
            queue_region(pending, (H, W), win, m, len(log))
            all_text[win] |= m  # keep LaMa blind to the whole outline, even in neighbouring crops
            if opacity is not None:
                if bub is None:
                    respect_panels(m, gray, g, (x0 - WX0, y0 - WY0, x1 - WX0, y1 - WY0))
                # Where masks overlap, a letter in one can be in another's feathered margin.
                np.maximum(opacity[win], alpha, out=opacity[win], where=m)
            method = "lama"
        if not m.any():  # including flat fills with no ink: don't letter a phantom OCR reading
            method = "keep-no-ink"
        full_mask[win] |= m
        log.append({"box": r["box_i"], "method": method, "grow_px": int(k), "ring_std": round(sd, 1),
                    "in_bubble": bub is not None, "ocr": r.get("ocr")})
    sweep_punctuation(rgb, out, regions, log, glyph, bubbles, full_mask)
    # LaMa at native resolution, one region at a time: crop = that region + 128 px of context; every other
    # text mask inside the crop is masked too (so LaMa cannot copy neighbouring letters), but only this
    # region's pixels are written back. Regions run in order, so later ones see earlier clean fills.
    all_text |= full_mask
    done = np.zeros((H, W), bool)
    for reg, lis, _ in pending:
        ys, xs = np.flatnonzero(reg.any(1)), np.flatnonzero(reg.any(0))
        X0, Y0 = max(0, xs.min() - 128), max(0, ys.min() - 128)
        X1, Y1 = min(W, xs.max() + 129), min(H, ys.max() + 129)
        crop = (slice(Y0, Y1), slice(X0, X1))
        cm = (all_text[crop] & ~done[crop]) | reg[crop]
        sub = out[crop]
        before = sub.copy()
        res = None
        if art_inpaint is not None:
            try:
                res = art_inpaint(out[crop], cm).astype(np.float32)
            except Exception as e:  # a failed or hung diffusion job must not lose the page: LaMa takes over
                print(f"  ! art eraser failed ({e}); LaMa used for region at {X0},{Y0}")
                failed.extend(lis)
        if res is not None:
            # colour correction: FLUX re-renders the whole crop, so the drift of its colours can be measured
            # where the original is kept (outside the mask) and removed inside it. Smooth, spatially varying
            # offset (normalised Gaussian convolution) so gradients across a bubble are respected.
            from scipy.ndimage import gaussian_filter
            known = (~cm & dilate(cm, 24)).astype(np.float32)
            diff = (out[crop].astype(np.float32) - res) * known[..., None]
            num = np.stack([gaussian_filter(diff[..., c], 12) for c in range(3)], -1)
            den = gaussian_filter(known, 12)[..., None]
            res = np.clip(res + np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0), 0, 255)
            # on smooth surroundings (a flat or gradient bubble) the inside must continue the surrounding colour:
            # keep FLUX's fine detail but take the low-frequency colour from a smooth fill of the surroundings.
            # On busy surroundings (hair, line art) FLUX's own large shapes are real content and stay untouched.
            ring = dilate(cm, 10) & ~cm
            base = gaussian_filter(out[crop].astype(np.float32), (4, 4, 0))
            if ring.sum() > 50 and base[ring].std(0).max() < 12:
                src = np.ascontiguousarray(out[crop])
                smooth = cv2.inpaint(src, cm.astype(np.uint8) * 255, 12, cv2.INPAINT_TELEA).astype(np.float32)
                smooth = gaussian_filter(smooth, (10, 10, 0))
                low = gaussian_filter(res, (10, 10, 0))
                res = np.where(cm[..., None], np.clip(res - low + smooth, 0, 255), res)
            # soft 1-2 px blend at the mask edge hides the slight colour shift of the diffusion VAE round trip
            from scipy.ndimage import gaussian_filter
            a = np.clip(gaussian_filter(reg[crop].astype(np.float32), 1.0) * 1.6, 0, 1)[..., None]
            wr = dilate(reg[crop], 2)
            sub[wr] = (res[wr] * a[wr] + sub[wr] * (1 - a[wr])).astype(np.uint8)
            # verify: diffusion erasers sometimes REDRAW a small isolated character as if it were artwork
            # (measured: FLUX restored 委 on an armband and a ワ). Re-segment text on the result; if letters
            # remain inside this region, redo it with LaMa, which never re-draws text.
            if glyph_check is not None:
                left = glyph_check(sub) & reg[crop]
                orig_g = glyph_full[crop] & reg[crop]
                if left.sum() > max(25, 0.15 * orig_g.sum()):
                    sub[...] = before
                    res = lama(before, cm)
                    sub[reg[crop]] = res[reg[crop]]
                    fallbacks.extend(lis)
        else:
            res = lama(out[crop], cm)
            target = reg[crop]
            if opacity is not None:
                a = opacity[crop]
                target = target & (a > 0)
                edge = target & (a < 255)
                w = a[edge, None].astype(np.float32) / 255
                sub[edge] = np.rint(w * res[edge] + (1 - w) * sub[edge]).astype(np.uint8)
                target = target & ~edge
            sub[target] = res[target]
        done[crop] |= reg[crop]
    # the region that fell back, not every region inside its crop (an overlapping region whose own diffusion
    # result was kept used to be labelled LaMa as well)
    for li in fallbacks:
        log[li]["verify"] = "redrawn-text->lama"
    for li in failed:
        log[li]["verify"] = "art-eraser-failed->lama"
    restore_kept(rgb, out, full_mask, log, skipped, protected)
    return out, full_mask, log


def sweep_punctuation(rgb, out, regions, log, glyph, bubbles, full_mask):
    """After erasing: punctuation the detector's box missed (a leading "…", a trailing "!") can still be on the
    page. Only marks that are holes fully enclosed by the balloon's own interior colour are removed: the
    balloon outline, panel borders and drawings are the edge of that interior (or outside it), never a hole,
    so they cannot be touched. Restricted to balloons (a detected bubble, or the second detector's box)."""
    from scipy.ndimage import binary_fill_holes
    H, W = glyph.shape
    erased = {tuple(e["box"]) for e in log if e["method"] in ("flat", "gradient", "card")}
    rng = np.random.default_rng(0)
    for r in regions:
        if tuple(r["box_i"]) not in erased:
            continue
        x0, y0, x1, y1 = r["box_i"]
        cxr, cyr = (x0 + x1) // 2, (y0 + y1) // 2
        rect = None
        for bm in bubbles:
            if bm[cyr, cxr]:
                ys, xs = np.nonzero(bm)
                rect = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                break
        if rect is None and r.get("hint"):
            rect = list(r["hint"])
        if rect is None:
            continue
        pad = 12
        X0, Y0 = max(0, min(rect[0], x0) - pad), max(0, min(rect[1], y0) - pad)
        X1, Y1 = min(W, max(rect[2], x1) + pad), min(H, max(rect[3], y1) + pad)
        win = (slice(Y0, Y1), slice(X0, X1))
        o = out[win]
        g = glyph[y0:y1, x0:x1]
        if g.sum() < 10:
            continue
        bx = np.zeros(o.shape[:2], bool)
        bx[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
        bg = np.median(o[bx], 0).astype(np.float32)  # the balloon colour (text already erased)
        tcol = np.median(rgb[y0:y1, x0:x1][g], 0).astype(np.float32)
        if np.abs(tcol - bg).max() < 60:
            continue
        flat = np.abs(o.astype(np.float32) - bg).max(2) < 28
        # the balloon's box is a wall: balloons that open into the white page gutter (Pepper&Carrot) would
        # otherwise leak into the margin and never form a closed interior
        inrect = np.zeros_like(bx)
        inrect[max(0, rect[1] - Y0):rect[3] - Y0, max(0, rect[0] - X0):rect[2] - X0] = True
        flat &= inrect | bx
        n, lab = cv2.connectedComponents(flat.astype(np.uint8), connectivity=4)
        ids, cnt = np.unique(lab[bx & flat], return_counts=True)
        if not len(ids):
            continue
        interior = lab == ids[np.argmax(cnt)]
        if interior[0, :].any() or interior[-1, :].any() or interior[:, 0].any() or interior[:, -1].any():
            continue  # interior reaches the page edge: no closed balloon here, leave it alone
        holes = binary_fill_holes(interior) & ~interior
        c = int(min(54, max(12, 0.6 * min(x1 - x0, y1 - y0))))
        hit = punctuation(holes, dilate(bx, c), 0.35 * c * c, o, tcol, 70)
        if not hit.any():
            continue
        m = dilate(hit, 3) & (interior | hit)  # don't spread the margin over another drawing
        paper = o[interior & ~dilate(hit, 4)]
        paper = paper if len(paper) >= 20 else bg[None].astype(np.uint8)
        o[m] = paper[rng.integers(0, len(paper), int(m.sum()))]
        full_mask[win] |= m


def is_latin(text: str) -> bool:
    """True when OCR says the region is already Latin script (nothing to translate into English)."""
    t = "".join(text.split())
    if len(t) < 2 or any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" or "가" <= c <= "힯"
                         or "ｦ" <= c <= "ﾟ" for c in t):
        return False
    letters = sum(c.isascii() and c.isalpha() for c in t)  # dots/"!?" alone are not English text
    return letters >= 2 and sum(c.isascii() and (c.isalnum() or c in ".,!?'\"-:;()©&") for c in t) >= 0.8 * len(t)


# a detector this sure that a region is text overrules an onomatopoeia box around it. Measured on every region kept
# as a sound effect on the test pages (2026-11-07): Koharu "text" at most 0.33, ogkalu text at most 0.39;
# narration inside a weak, oversized onomatopoeia box: 0.97 and 0.94
SURE_TEXT = {"koharu": 0.6, "ogkalu": 0.8}


SPEAKER = re.compile(r"\s*[^\s：:]{1,8}\s*[：:]")  # a speaker's name and a colon at the start of a line


def repeated_sound(text: str) -> bool:
    """True when the text reads like a sound effect drawn as repetition: short, and one character or a unit of
    up to 3 characters repeated at least 3 times in a row (뚜슈유유유윽, 스수수수수수수, 啪啦啪啦啪啦, ドドドド),
    with few distinct characters. Koharu's onomatopoeia class misses many of these over colour art (pc_e31p02:
    'text' at 0.26-0.35 and no onomatopoeia box), and they were then erased and translated like dialogue.
    Only letters count: punctuation doesn't, and neither do digits (1000000 on a sign is not a sound). Dialogue,
    signs and captions over art on the test pages never match. A line that starts with its speaker's name and a
    colon (明：啊啊啊啊, in a subtitle strip) is speech, whatever it repeats: two such lines stayed in the source
    language beside the English of the rest of their strip."""
    if SPEAKER.match(text):
        return False
    t = "".join(c for c in text if c.isalpha())
    if not 3 <= len(t) <= 16 or len(set(t)) > 0.67 * len(t):
        return False
    return any(t[i:i + u] * 3 == t[i:i + 3 * u] for u in (1, 2, 3) for i in range(len(t) - 3 * u + 1))


# Chinese characters that are sound effects when drawn big (onomatopoeia; most carry the 口 radical)
SFX_HANZI = set("砰轰隆咚啪嘭哗嗖咔嚓嘎哐噗呼吱嘶咻嗡唰咣铛叮当嘀嗒哒噼喀吼咕嘟噔蹬嗵扑通咯吧叭")
BIG_SOUND = 3.0  # character size against the page's dialogue (median, regions inside balloons)
BIG_SOUND_PAGE = 0.06  # with no dialogue to compare: character size against the page height


def is_kana(c):
    return "぀" <= c <= "ヿ"  # hiragana, katakana, ー and the small kana


def is_hangul(c):
    return "가" <= c <= "힣" or "㄰" <= c <= "㆏"


def char_size(box, letters):
    """A region's character size in px: the side of the square each letter gets in its box."""
    x0, y0, x1, y1 = box
    return ((x1 - x0) * (y1 - y0) / max(1, letters)) ** 0.5


def big_sound(text, size, ref, page_h):
    """True when a region reads like a sound effect drawn big and not repeated (ゴドンッ, 쾅, 砰): 1-8 letters,
    kana only, hangul only (up to 6) or sound-effect hanzi only (up to 4), with characters at least BIG_SOUND
    times the page's dialogue size (BIG_SOUND_PAGE of the page height when the page has no dialogue). Found on a
    page where a huge ゴドンッ (290 px characters, dialogue 45 px) was half erased and lettered "THUD". Kanji
    titles (第3話) and dialogue don't qualify; big kana shouted outside a balloon would (rare)."""
    t = "".join(c for c in text if c.isalpha())
    if not 1 <= len(t) <= 8:
        return False
    if not (all(map(is_kana, t)) or (len(t) <= 6 and all(map(is_hangul, t)))
            or (len(t) <= 4 and all(c in SFX_HANZI for c in t))):
        return False
    return size >= (BIG_SOUND * ref if ref else BIG_SOUND_PAGE * page_h)


def region_flags(stem, page, regions, det, ocr_fn, *, skip=()):
    """Mark latin text (already English: kept) and SFX (mostly inside a Koharu onomatopoeia box, or reading like
    one: repeated_sound) per region.
    Latin comes from the OCR routing when the page has one: a region is English when every routed crop inside
    it was routed as English. That reuses OCR's reading instead of reading every region with Hayai again
    (101 s of 457 s of GPU work on the 50-page test). Measured against the second reading on 2996 regions:
    99.3% the same; the 21 others were a sound effect, a background with no text and a copyright line, all
    better kept. A region no routed crop covers is read with Hayai as before (cached)."""
    from make_crops import area, inter
    from ocr_route import load_json, write_json
    cache_f = DET / f"{stem}.regocr.json"
    cache = load_json(cache_f)
    routed = load_json(OUT_ROOT / "crops" / stem / "ocr_routed.json")
    crops = load_json(OUT_ROOT / "crops" / stem / "boxes.json", default=[]) if routed else []
    ono = [x["box"] for x in det["koharu"] if x["cls"] == "onomatopoeia"]
    sure = ([x["box"] for x in det["koharu"] if x["cls"] == "text" and x.get("score", 0) >= SURE_TEXT["koharu"]]
            + [x["box"] for x in det["ogkalu"]
               if x["cls"] in ("text_free", "text_bubble") and x.get("score", 0) >= SURE_TEXT["ogkalu"]])
    read = False
    for r in regions:
        inside = [b["file"] for b in crops if b["file"] not in skip and b["file"] in routed
                  and inter(b["box"], r["box"]) >= 0.5 * max(1, area(b["box"]))]
        if inside:
            r["ocr"] = " ".join(routed[f].get("text", "") for f in inside)
            r["latin"] = all(routed[f]["lang"] == "en" for f in inside)
        else:
            key = ",".join(map(str, r["box_i"]))
            if key not in cache:
                x0, y0, x1, y1 = r["box_i"]
                cache[key] = ocr_fn()(page.crop((x0, y0, x1, y1)))
                read = True
            r["ocr"] = cache[key]
            r["latin"] = is_latin(r["ocr"])
        # a region inside an onomatopoeia box is a sound effect, unless a detector is sure it is text: Koharu's
        # weak onomatopoeia boxes can cover half a panel and the narration in it (0.21 over text at 0.97)
        sure_text = any(inter(r["box"], b) >= 0.5 * area(r["box"]) for b in sure)
        r["sfx"] = ((max([inter(r["box"], b) / max(1, area(r["box"])) for b in ono] or [0]) >= 0.7 and not sure_text)
                    or (not r["latin"] and repeated_sound(r["ocr"])))
    # sound effects drawn big and not repeated (ゴドンッ): characters far bigger than the page's dialogue. A
    # detector's "sure text" doesn't overrule this: the detectors call such big letters text.
    bubbles = [x["box"] for x in det["koharu"] if x["cls"] == "bubble"]
    letters = {id(r): sum(c.isalpha() for c in r["ocr"]) for r in regions}
    dialogue = sorted(char_size(r["box"], letters[id(r)]) for r in regions
                      if not r["latin"] and letters[id(r)] >= 4
                      and any(inter(r["box"], b) >= 0.7 * max(1, area(r["box"])) for b in bubbles))
    ref = dialogue[len(dialogue) // 2] if dialogue else None
    for r in regions:
        if not r["sfx"] and not r["latin"] and big_sound(r["ocr"], char_size(r["box"], letters[id(r)]), ref,
                                                         page.height):
            r["sfx"] = True
    if read:
        write_json(cache_f, cache)


def art_eraser(art, flux_steps=4):
    """The eraser for text over artwork: lama (None: LaMa does it) | osor | flux (stable-diffusion.cpp, in
    flux_steps steps: 4, or 3 for the quicker setting)."""
    if art == "flux":
        return FluxSdcpp(steps=flux_steps)
    if art == "osor":
        from osor import Osor, cache_prompt  # OSOR-SDXL one-step removal (small crops upscaled to 512)
        cache_prompt()
        return Osor(upscale=True)
    return None


def skipped_region(box, skipped, read):
    """A tiny rejected crop inside a whole line mustn't suppress the line. A skipped crop still
    vetoes its own enlarged erase box unless a readable crop is a closer match covering more
    than half of both boxes. A tie stays skipped."""
    from make_crops import area, inter
    size = area(box)

    def match(other):
        a = area(other)
        overlap = inter(box, other)
        return overlap / max(size, a) if overlap > 0.5 * min(size, a) else 0

    best = max(map(match, skipped), default=0)
    return best > 0 and not any(match(b) > max(0.5, best) for b in read)


def cache_png_options(rgb):
    """Choose lossless compression for the Fast eraser's internal RGB PNG, never the delivered page.
    Prefer Pillow's default on small pages, long strips, very large frames or limited palettes.
    On colourful pages compare eight spaced strips: Z_RLE can be much quicker to write, but
    avoid it when the sample grows by over 2%. This is a heuristic, not a file size guarantee."""
    h, w = rgb.shape[:2]
    if min(h, w) < 256 or rgb.nbytes > 192 * 2**20:
        return {}
    if Image.fromarray(rgb[::16, ::16] >> 3).getcolors(512) is not None:
        return {}
    rows = [h * i // 16 for i in range(1, 16, 2)]
    sample = Image.fromarray(np.concatenate([rgb[y - 4:y + 4] for y in rows]))

    def size(**options):
        buf = io.BytesIO()
        sample.save(buf, format="PNG", **options)
        return buf.tell()

    rle = {"compress_type": zlib.Z_RLE}
    return rle if size(**rle) <= size() * 1.02 else {}


def erase_page(stem, lama, art, flux, glyph_check, ocr_fn, extras=True):
    """Erase one page: out/erase/<stem>.ours.png and .regions.json (what the letterer and translator read);
    extras: also .orig.png, .ours_<art>.png and .ours_mask.png for looking at. Returns a one-line summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    det = json.loads((DET / f"{stem}.json").read_text(encoding="utf-8"))
    page = Image.open(PAGES / det["page"]).convert("RGB")
    rgb = np.asarray(page).copy()
    glyph = np.asarray(Image.open(DET / f"{stem}.glyphs.png")) > 0
    with np.load(DET / f"{stem}.masks.npz") as npz:  # (closed at once: Windows can't delete an open file)
        bubbles = [npz[x["mask_id"]].astype(bool) for x in det["koharu"] if x["cls"] == "bubble" and "mask_id" in x]
    regions = merged_boxes(det, union=True, glyph=glyph)
    from ocr_route import load_json, not_text_crops
    crops = OUT_ROOT / "crops" / stem
    skip = not_text_crops(crops)  # manually protected, or nothing the OCR could read
    skipped, protected = [], []
    if skip:
        manual = set(load_json(crops / "skip.json", default=[]))
        cb = {b["file"]: b["box"] for b in json.loads((crops / "boxes.json").read_text(encoding="utf-8"))}
        skipped = [b for f, b in cb.items() if f in skip and f not in manual]
        protected = [b for f, b in cb.items() if f in manual]
        read = [b for f, b in cb.items() if f not in skip]
        rejected = skipped + protected
        regions = [r for r in regions if not skipped_region(r["box"], rejected, read)]
    for r in regions:
        x0, y0, x1, y1 = [int(round(v)) for v in r["box"]]
        # Keep the centre on-page too: sweep_punctuation indexes balloon masks with it.
        r["box_i"] = [max(0, x0), max(0, y0), min(page.width, x1), min(page.height, y1)]
    regions = [r for r in regions if r["box_i"][2] > r["box_i"][0] and r["box_i"][3] > r["box_i"][1]]
    region_flags(stem, page, regions, det, ocr_fn, skip=skip)
    ogk_b = [x["box"] for x in det["ogkalu"] if x["cls"] == "bubble"]
    for r in regions:  # the second detector's balloon (if any) that contains this text
        x0, y0, x1, y1 = r["box_i"]
        cxr, cyr = (x0 + x1) / 2, (y0 + y1) / 2
        hs = [q for q in ogk_b if q[0] <= cxr <= q[2] and q[1] <= cyr <= q[3]]
        r["hint"] = [int(v) for v in min(hs, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))] if hs else None
    t = time.time()
    o, om, log = ours(rgb, regions, glyph, bubbles, lama, flux, glyph_check,
                      skipped=skipped, protected=protected)
    to = time.time() - t
    if extras:
        Image.fromarray(rgb).save(OUT / f"{stem}.orig.png")
    options = cache_png_options(o) if art == "lama" and not extras else {}
    Image.fromarray(o).save(OUT / f"{stem}.ours.png", **options)
    if extras:
        Image.fromarray(o).save(OUT / f"{stem}.ours_{art}.png")  # kept per eraser for side-by-side comparison
        Image.fromarray((om * 255).astype(np.uint8)).save(OUT / f"{stem}.ours_mask.png")
    (OUT / f"{stem}.regions.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    for x in log:
        if x["method"] == "lama" and flux is not None and not x.get("verify"):
            x["method"] = art
    cnt = {m: n for m in sorted({x["method"] for x in log}) if (n := sum(x["method"] == m for x in log))}
    return f"{stem:<24} regions {len(log):>2} {cnt}  {to:.1f}s"


def main(stems):
    lama = Lama(ROOT / "models/lama/anime-manga-big-lama.pt")
    art = os.environ.get("ERASE_ART", "flux")
    flux = art_eraser(art, int(os.environ.get("FLUX_STEPS") or 4))
    glyph_check = None
    if flux is not None:
        seg = {}

        def glyph_check(img):  # the same glyph segmenter that built the masks; loaded on the first art region
            if "f" not in seg:
                from detect import load_glyphseg
                seg["f"] = load_glyphseg()
            return seg["f"](Image.fromarray(img)) > 0
    holder = {}

    def ocr_fn():  # Hayai v2.5 Nova reads JA/KO/ZH/EN; loaded only if a region is not cached yet
        if "f" not in holder:
            from ocr_engines import eng_hayai
            holder["f"] = eng_hayai()
        return holder["f"]
    for stem in stems:
        print(erase_page(stem, lama, art, flux, glyph_check, ocr_fn))

if __name__ == "__main__":
    main(sys.argv[1:] or [p.stem for p in sorted(PAGES.iterdir())])
