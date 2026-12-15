"""OSOR-SDXL (ECCV 2026, one-step object removal): the eraser for text over artwork with ERASE_ART=osor.

Needs models/sdxl-inpaint (fp16 variant) and models/osor/osor-sdxlinpainting/weights/sdxlinpainting_phase2.pth.
Rebuilds OSOR's generator here (same steps as its scripts/inference_enhance.py) so the checkpoint can be loaded
with torch.load(weights_only=True) and the fp16 weight variant. benchmarks/osor_test.py compares it with LaMa and FLUX.
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models/sdxl-inpaint"
WEIGHTS = ROOT / "models/osor/osor-sdxlinpainting/weights/sdxlinpainting_phase2.pth"
PROMPT = ROOT / "models/osor/fixed_prompt_embeds.safetensors"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEV == "cuda" else torch.float32
LORA_MODULES = ["to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut", "proj_in",
                "proj_out", "ff.net.2", "ff.net.0.proj"]


def cache_prompt():
    """Encode OSOR's fixed prompt once with the two SDXL CLIP encoders (same as its cache_prompts.py)."""
    if PROMPT.exists():
        return
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    text = "Remove the instance of object"
    t1 = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    dtype = torch.float16 if DEV == "cuda" else torch.float32
    e1 = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder", variant="fp16", torch_dtype=dtype).to(DEV)
    t2 = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer_2")
    e2 = CLIPTextModelWithProjection.from_pretrained(BASE, subfolder="text_encoder_2", variant="fp16",
                                                     torch_dtype=dtype).to(DEV)
    with torch.no_grad():
        i1 = t1(text, padding="max_length", max_length=t1.model_max_length, truncation=True, return_tensors="pt").input_ids.to(DEV)
        h1 = e1(i1, output_hidden_states=True).hidden_states[-2]
        i2 = t2(text, padding="max_length", max_length=t2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(DEV)
        o2 = e2(i2, output_hidden_states=True)
        emb = torch.cat([h1, o2.hidden_states[-2]], -1)
    save_file({"prompt_embeds": emb.cpu().contiguous(), "pooled_prompt_embeds": o2.text_embeds.cpu().contiguous()}, str(PROMPT))
    del e1, e2
    if DEV == "cuda":
        torch.cuda.empty_cache()


class Osor:
    """upscale: crops with a short side under 512 px are upscaled to 512 (what the pipeline uses), else only rounded
    up to multiples of 16 (OSOR's own rule); None: the OSOR_UPSCALE environment variable decides
    (benchmarks/osor_test.py)."""

    def __init__(self, t=400, upscale=None):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        self.upscale = os.environ.get("OSOR_UPSCALE", "0") == "1" if upscale is None else upscale
        self.vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", variant="fp16", torch_dtype=DT).to(DEV).eval()
        self.sched = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
        unet = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet", variant="fp16", torch_dtype=DT)
        unet.add_adapter(LoraConfig(r=256, lora_alpha=256, init_lora_weights="gaussian", target_modules=LORA_MODULES))
        old = unet.conv_out  # 4 denoising channels + 1 alpha-logit channel
        new = nn.Conv2d(old.in_channels, 5, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            new.weight[:4] = old.weight
            new.bias[:4] = old.bias
        unet.conv_out = new

        class G(nn.Module):  # same attribute layout as OSOR's DiffGANGenerator, so checkpoint keys match
            def __init__(self, u):
                super().__init__()
                self.unet = u
        self.G = G(unet)
        sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)  # safe: tensors only, no pickled code
        sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
        res = self.G.load_state_dict(sd, strict=False)
        print(f"OSOR weights: {len(sd)} tensors, unexpected {len(res.unexpected_keys)}", flush=True)
        if res.unexpected_keys:
            print("  e.g.", res.unexpected_keys[:3])
        self.G.to(DEV, DT).eval()
        p = load_file(str(PROMPT))
        self.emb = p["prompt_embeds"].to(DEV, DT)
        self.pooled = p["pooled_prompt_embeds"].to(DEV, DT)
        self.t = t

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, mask: np.ndarray):
        h, w = mask.shape
        if min(h, w) < 512 and not self.upscale:
            W, H = (w + 15) // 16 * 16, (h + 15) // 16 * 16
        else:
            s = 512 / min(h, w)
            W, H = (int(w * s) + 15) // 16 * 16, (int(h * s) + 15) // 16 * 16
        im = torch.from_numpy(np.asarray(Image.fromarray(rgb).resize((W, H), Image.LANCZOS))).permute(2, 0, 1)[None]
        mk = torch.from_numpy(np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)))[None, None]
        lq = (im.float() / 255 * 2 - 1).to(DEV, DT)
        z = self.vae.encode(lq).latent_dist.sample() * self.vae.config.scaling_factor
        ml = F.max_pool2d((mk.float() / 255).to(DEV), 8, 8).to(DT)
        ts = torch.full((1,), self.t, dtype=torch.long, device=DEV)
        zt = self.sched.add_noise(z, torch.randn_like(z), ts).to(DT)
        out = self.G.unet(torch.cat([zt, ml, z], 1), ts, encoder_hidden_states=self.emb,
                          added_cond_kwargs={"text_embeds": self.pooled,
                                             "time_ids": torch.tensor([[H, W, 0, 0, H, W]], dtype=DT, device=DEV)},
                          return_dict=False)[0]
        eps, alpha = out[:, :4], torch.sigmoid(out[:, 4:])
        z0 = self.sched.step(eps.float(), ts, zt.float()).pred_original_sample.to(DT)
        z0 = z0 * alpha + z * (1 - alpha)
        x = self.vae.decode(z0 / self.vae.config.scaling_factor).sample.float()
        x = ((x + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return np.asarray(Image.fromarray((x * 255 + 0.5).astype(np.uint8)).resize((w, h), Image.LANCZOS))
